"""Run the benchmark: for each model, for each runtime, start a fresh server and measure.

Per (runtime, model) pair:

1. start the server in its own process group and wait until it answers;
2. run ``warmup`` short-prompt requests (they page the weights in and start the thread pool;
   recorded with ``warmup: true`` and excluded from statistics);
3. collect versions, digests and the effective server command line;
4. run ``reps`` rounds of every prompt, interleaved (short, long, short, long, ...), each request
   wrapped in an RSS sampling window;
5. stop the server (and anything it spawned).

Runtime order alternates between models so slow drift on a shared runner (noisy neighbours,
thermal state) does not systematically favour the runtime that always goes first.

With ``prompt_cache_test`` step 4 changes. Each repetition sends, once per prompt-cache mode the
runtime has (llama-server: off and on, in alternating order; Ollama: on only), a group of two
requests: ``prefix-first`` (a prefix no earlier request used: the long prompt plus a short
ending) and ``prefix-repeat`` (the same prefix, a new ending). Every row records its mode in
``prompt_cache``; rows of a normal run record ``"default"``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import httpx
import psutil

from llmbench import __version__
from llmbench.config import ModelSpec
from llmbench.prompts import PREFIX_PROMPT_NAMES, Prompt, with_nonce, with_shared_prefix
from llmbench.rss import RssSampler, tree_breakdown
from llmbench.runtimes.base import (
    ManagedServer,
    ModelMissing,
    Runtime,
    RuntimeUnavailable,
    ServerError,
    StreamError,
)
from llmbench.settings import BenchSettings
from llmbench.sysinfo import collect_system_info

RAW_SCHEMA = 1
RUN_SCHEMA = 1


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-.")
    return slug or "run"


def make_run_dir(out_root: Path, label: str, now: datetime | None = None) -> Path:
    now = now or utc_now()
    return Path(out_root) / slugify(label) / now.strftime("%Y%m%dT%H%M%SZ")


def runtime_order(runtimes: list[Runtime], index: int, order: str) -> list[Runtime]:
    if order == "alternate" and index % 2 == 1:
        return list(reversed(runtimes))
    return list(runtimes)


@dataclass(frozen=True)
class Planned:
    """One measured request: repetition, prompt name and prompt-cache mode."""

    rep: int
    prompt: str
    prompt_cache: str = "default"


def measured_plan(
    settings: BenchSettings, prompt_names: list[str], cache_modes: tuple[str, ...]
) -> list[Planned]:
    """The measured requests for one (runtime, model) pair, in the order they are sent.

    Normally every prompt once per repetition (short, long, short, long, ...). In the
    prompt-cache test, one ``prefix-first`` + ``prefix-repeat`` group per mode per repetition;
    the mode that goes first alternates between repetitions, like runtimes between models.
    """
    if not settings.prompt_cache_test:
        return [Planned(rep, name) for rep in range(settings.reps) for name in prompt_names]
    plan: list[Planned] = []
    for rep in range(settings.reps):
        modes = cache_modes if rep % 2 == 0 else tuple(reversed(cache_modes))
        for mode in modes:
            plan.extend(Planned(rep, name, mode) for name in PREFIX_PROMPT_NAMES)
    return plan


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _fmt(value: float | None, unit: str, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


@dataclass
class Progress:
    total: int
    log: Callable[[str], None]
    done: int = 0
    t0: float = field(default_factory=time.monotonic)

    def tick(self, text: str) -> None:
        self.done += 1
        elapsed = time.monotonic() - self.t0
        eta = elapsed / self.done * (self.total - self.done) if self.done else 0.0
        self.log(
            f"[{self.done:>3}/{self.total}] {text}  (elapsed {elapsed / 60:.1f} min, "
            f"eta {eta / 60:.1f} min)"
        )


@dataclass
class BenchRun:
    out_dir: Path
    label: str
    settings: BenchSettings
    prompts: list[Prompt]
    models: list[ModelSpec]
    runtimes: list[Runtime]
    models_path: Path | None = None
    argv: list[str] = field(default_factory=list)
    log: Callable[[str], None] = print
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_path(self) -> Path:
        return self.out_dir / "raw.jsonl"

    @property
    def run_json(self) -> Path:
        return self.out_dir / "run.json"

    # ----------------------------------------------------------------------------------------
    def _init_meta(self, available: dict[str, dict[str, Any]]) -> None:
        models_sha = None
        if self.models_path is not None and self.models_path.is_file():
            models_sha = hashlib.sha256(self.models_path.read_bytes()).hexdigest()
        self.meta = {
            "schema": RUN_SCHEMA,
            "tool": "local-llm-bench",
            "tool_version": __version__,
            "label": self.label,
            "status": "running",
            "started_at": iso(utc_now()),
            "finished_at": None,
            "argv": self.argv,
            "settings": self.settings.to_dict(),
            "system": collect_system_info(),
            "prompts": {
                p.name: {"sha256": p.sha256, "words": p.approx_words} for p in self.prompts
            },
            "models_file": {
                "path": self.models_path.name if self.models_path else None,
                "sha256": models_sha,
            },
            "models": [m.to_dict() for m in self.models],
            "runtimes": available,
            "pairs": [],
        }

    def _save(self) -> None:
        write_json_atomic(self.run_json, self.meta)

    def _prompt(self, name: str) -> Prompt:
        for p in self.prompts:
            if p.name == name:
                return p
        raise ValueError(f"prompt {name!r} is not loaded")

    def _plan(self, rt: Runtime) -> list[Planned]:
        names = [p.name for p in self.prompts]
        return measured_plan(self.settings, names, rt.prompt_cache_modes)

    def _skip_reason(self, rt: Runtime, model: ModelSpec) -> str | None:
        reason = rt.unsupported_reason(model)
        if reason is None and self.settings.prompt_cache_test and not rt.prompt_cache_modes:
            reason = "prompt-cache test: no known prompt-cache switch"
        return reason

    def _prompt_text(self, name: str, seq: int, group: int, first_seq: int) -> tuple[str, str]:
        if name in PREFIX_PROMPT_NAMES:
            long, short = self._prompt("long").text, self._prompt("short").text
            return with_shared_prefix(long, short, group, first_seq, seq)
        return with_nonce(self._prompt(name).text, seq)

    # ----------------------------------------------------------------------------------------
    def execute(self) -> int:
        self.settings.validate()
        if self.settings.prompt_cache_test:
            for name in ("long", "short"):
                self._prompt(name)  # the shared prefix needs both; fail before any server starts
        self.out_dir.mkdir(parents=True, exist_ok=True)
        available: dict[str, dict[str, Any]] = {}
        usable: list[Runtime] = []
        for rt in self.runtimes:
            try:
                available[rt.name] = {"available": True, **rt.preflight()}
                usable.append(rt)
            except RuntimeUnavailable as exc:
                available[rt.name] = {"available": False, "reason": str(exc)}
                self.log(f"! {rt.display} unavailable: {exc}")
        self._init_meta(available)
        self._save()

        per_pair = [
            self.settings.warmup + len(self._plan(rt))
            for m in self.models
            for rt in usable
            if not self._skip_reason(rt, m)
        ]
        n_pairs = len(per_pair)
        progress = Progress(total=max(sum(per_pair), 1), log=self.log)
        each = (
            f"{per_pair[0]} requests each"
            if len(set(per_pair)) == 1
            else f"{sum(per_pair)} requests"
        )
        test = ", prompt-cache test" if self.settings.prompt_cache_test else ""
        self.log(
            f"Writing to {self.out_dir} ({n_pairs} runtime x model pairs, "
            f"{each}, threads={self.settings.threads}{test})"
        )

        for rt in self.runtimes:
            if rt not in usable:
                for m in self.models:
                    self.meta["pairs"].append(
                        {
                            "runtime": rt.name,
                            "model": m.id,
                            "status": "skipped",
                            "reason": available[rt.name]["reason"],
                        }
                    )

        timeout = httpx.Timeout(30.0, read=self.settings.request_timeout_s)
        with (
            httpx.Client(timeout=timeout) as client,
            self.raw_path.open("a", encoding="utf-8") as raw,
        ):
            for i, model in enumerate(self.models):
                for rt in runtime_order(usable, i, self.settings.order):
                    pair = self._run_pair(rt, model, client, raw, progress)
                    self.meta["pairs"].append(pair)
                    self._save()

        failed = [p for p in self.meta["pairs"] if p["status"] == "failed"]
        measured = [p for p in self.meta["pairs"] if p["status"] == "ok"]
        # A runtime that was asked for but could not start is a failure too: a CI run that
        # silently benchmarked only one side would look complete but answer nothing.
        unavailable = [name for name, info in available.items() if not info.get("available")]
        ok = bool(measured) and not failed and not unavailable
        self.meta["status"] = "complete" if ok else ("partial" if measured else "failed")
        self.meta["finished_at"] = iso(utc_now())
        self._save()
        for p in failed:
            self.log(f"! {p['runtime']} / {p['model']} failed: {p.get('error')}")
        for name in unavailable:
            self.log(f"! {name} was requested but unavailable: {available[name].get('reason')}")
        return 0 if ok else 1

    # ----------------------------------------------------------------------------------------
    def _run_pair(
        self,
        rt: Runtime,
        model: ModelSpec,
        client: httpx.Client,
        raw: IO[str],
        progress: Progress,
    ) -> dict[str, Any]:
        pair: dict[str, Any] = {
            "runtime": rt.name,
            "model": model.id,
            "status": "ok",
            "started_at": iso(utc_now()),
        }
        reason = self._skip_reason(rt, model)
        if reason:
            pair.update(status="skipped", reason=reason)
            self.log(f"- {rt.display} / {model.id}: skipped ({reason})")
            return pair

        log_path = self.out_dir / "logs" / f"{rt.name}__{model.id}.log"
        server: ManagedServer | None = None
        sampler: RssSampler | None = None
        try:
            server = rt.make_server(model, self.settings, log_path)
            server.start()
            server.wait_ready(client)
            pair["ready_s"] = server.ready_s
            rt.after_ready(server, model, client)
            sampler = RssSampler(server.process, interval=self.settings.rss_interval_s).start()

            seq = 0
            for w in range(self.settings.warmup):
                text, nonce = with_nonce(self.prompts[0].text, seq)
                self._request(
                    rt,
                    model,
                    server,
                    client,
                    sampler,
                    raw,
                    progress,
                    self.prompts[0].name,
                    text,
                    nonce,
                    rep=w,
                    warmup=True,
                    seq=seq,
                )
                seq += 1
            pair["describe"] = rt.describe(server, model, client)
            pair["idle_rss_bytes"] = sampler.sample_once()
            pair["idle_rss_breakdown"] = tree_breakdown(server.process)

            group, first_seq = -1, seq
            for item in self._plan(rt):
                if item.prompt == PREFIX_PROMPT_NAMES[0]:
                    group, first_seq = group + 1, seq
                text, nonce = self._prompt_text(item.prompt, seq, group, first_seq)
                rec = self._request(
                    rt,
                    model,
                    server,
                    client,
                    sampler,
                    raw,
                    progress,
                    item.prompt,
                    text,
                    nonce,
                    rep=item.rep,
                    warmup=False,
                    seq=seq,
                    prompt_cache=item.prompt_cache,
                )
                seq += 1
                if rec["error"] and not server.alive():
                    raise ServerError(f"server exited during a request: {rec['error']}")
            pair["overall_peak_rss_bytes"] = sampler.overall_peak_bytes
        except (
            ServerError,
            ModelMissing,
            StreamError,
            httpx.HTTPError,
            OSError,
            psutil.Error,
        ) as exc:
            pair.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if server is not None:
                pair["log_tail"] = server.log_tail(15)
        finally:
            if sampler is not None:
                sampler.stop()
            if server is not None:
                pair["argv"] = server.argv
                server.stop()
            pair["finished_at"] = iso(utc_now())
        return pair

    def _request(
        self,
        rt: Runtime,
        model: ModelSpec,
        server: ManagedServer,
        client: httpx.Client,
        sampler: RssSampler,
        raw: IO[str],
        progress: Progress,
        prompt_name: str,
        text: str,
        nonce: str,
        *,
        rep: int,
        warmup: bool,
        seq: int,
        prompt_cache: str = "default",
    ) -> dict[str, Any]:
        path, body = rt.request(model, text, self.settings, prompt_cache)
        parser = rt.parser()
        record: dict[str, Any] = {
            "schema": RAW_SCHEMA,
            "runtime": rt.name,
            "model": model.id,
            "prompt": prompt_name,
            "prompt_cache": prompt_cache,
            "rep": rep,
            "warmup": warmup,
            "seq": seq,
            "nonce": nonce,
            "started_at": iso(utc_now()),
        }
        error = None
        measurement = None
        with sampler.window() as win:
            t0 = time.perf_counter()
            try:
                with client.stream("POST", server.base_url + path, json=body) as r:
                    if r.status_code != 200:
                        r.read()
                        raise StreamError(f"HTTP {r.status_code}: {r.text[:300]}")
                    for line in r.iter_lines():
                        parser.feed(line, time.perf_counter() - t0)
                measurement = parser.finish(time.perf_counter() - t0)
            except (httpx.HTTPError, StreamError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            t_total = time.perf_counter() - t0
        if measurement is not None:
            record.update(measurement.to_dict())
        else:
            record["e2e_s"] = t_total
        record["peak_rss_bytes"] = win.peak_bytes or None
        record["error"] = error
        raw.write(json.dumps(record, ensure_ascii=False) + "\n")
        raw.flush()

        tag = "warm-up" if warmup else f"rep {rep}"
        if error:
            summary = f"ERROR {error}"
        else:
            rss = record["peak_rss_bytes"]
            summary = (
                f"ttft {_fmt(record.get('ttft_s'), 's', 2)}  "
                f"prompt {_fmt(record.get('prompt_tps'), ' tok/s')}  "
                f"decode {_fmt(record.get('decode_tps'), ' tok/s')}  "
                f"gen {record.get('gen_tokens')}  "
                f"rss {_fmt(rss / 2**20 if rss else None, ' MiB', 0)}"
            )
            if prompt_cache != "default":
                summary += f"  cached {record.get('prompt_tokens_cached')}"
        name = prompt_name if prompt_cache == "default" else f"{prompt_name} cache {prompt_cache}"
        progress.tick(f"{rt.name:<8} {model.id:<14} {name:<5} {tag:<7} {summary}")
        return record


def stderr_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
