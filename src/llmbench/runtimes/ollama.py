"""Ollama: ``ollama serve`` + ``POST /api/generate`` (raw, streaming NDJSON).

Field names verified against ollama/ollama at tag v0.40.19 (commit 8ae8acb):

* ``docs/api.md`` ("Generate a completion"): the final streamed object (``done: true``) carries
  ``total_duration``, ``load_duration``, ``prompt_eval_count``, ``prompt_eval_cached_count``,
  ``prompt_eval_duration``, ``eval_count``, ``eval_duration``; durations are nanoseconds
  ("Conventions > Durations"). ``docs/api/usage.mdx`` defines ``prompt_eval_duration`` as the
  time spent on the *uncached* prompt tokens.
* ``api/types.go`` (``type Metrics``): the JSON tags above; all are ``omitempty``.
* ``llm/llama_server.go``: Ollama now runs llama.cpp's ``llama-server`` as a child process.
  ``prompt_eval_count = timings.cache_n + timings.prompt_n`` and
  ``prompt_eval_cached_count = timings.cache_n``; ``eval_*`` come from ``predicted_n`` /
  ``predicted_ms``. It always sends ``cache_prompt: true`` and has no ``ignore_eos`` option, so
  the output length is capped by ``num_predict`` but not forced (``done_reason`` is ``length``
  when the cap was reached, ``stop`` on EOS).
* Same file: ``num_thread`` -> ``-t``, ``num_batch`` -> ``-b``/``-ub``, ``num_ctx`` x
  ``OLLAMA_NUM_PARALLEL`` -> ``-c``, ``OLLAMA_FLASH_ATTENTION`` -> ``--flash-attn on|off``.

Ollama has no prompt-cache switch: it sends ``cache_prompt: true`` unconditionally (above), and
``/api/generate`` has no option that reaches it. The prompt-cache test therefore measures Ollama
"on" only and records its rows as ``prompt_cache: "on"``; there is no "off" to compare with.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import psutil

from llmbench.runtimes.base import (
    ManagedServer,
    Measurement,
    ModelMissing,
    Runtime,
    RuntimeUnavailable,
    StreamError,
    StreamParser,
    free_port,
    parse_json_line,
    redact_home,
    run_capture,
)
from llmbench.runtimes.llamacpp import version_lines

if TYPE_CHECKING:
    from collections.abc import Callable

    from llmbench.config import ModelSpec
    from llmbench.settings import BenchSettings

NS = 1e-9
METRIC_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_cached_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "done_reason",
)
_BLOB_RE = re.compile(r"sha256[-:]([0-9a-f]{64})")
_VERSION_RE = re.compile(r"version (?:is )?([0-9][\w.\-+]*)")
KEEP_ALIVE = "30m"


def _ns(value: Any) -> float | None:
    return None if value is None else float(value) * NS


class OllamaParser(StreamParser):
    """NDJSON: ``{"response": "...", "done": false}`` lines, then one ``done: true`` object."""

    metrics_source = "server"

    def feed(self, line: str, t: float) -> None:
        line = line.strip()
        if not line:
            return
        obj = parse_json_line(line, "ollama")
        if "error" in obj:
            raise StreamError(f"ollama: {obj['error']}")
        self._content(obj.get("response"), t)
        if obj.get("done") is True:
            self.final = obj

    def finish(self, t_end: float) -> Measurement:
        if self.final is None:
            raise StreamError("ollama: stream ended without a done=true object")
        f = self.final
        m = self._base(t_end)
        m.prompt_tokens = f.get("prompt_eval_count")
        m.prompt_tokens_cached = f.get("prompt_eval_cached_count")
        m.prompt_eval_s = _ns(f.get("prompt_eval_duration"))
        m.gen_tokens = f.get("eval_count")
        m.decode_tokens = m.gen_tokens
        m.decode_s = _ns(f.get("eval_duration"))
        m.stop_reason = f.get("done_reason")
        m.load_s = _ns(f.get("load_duration"))
        m.server_metrics = {k: f[k] for k in METRIC_KEYS if k in f}
        return m


def bench_env(port: int, settings: BenchSettings) -> dict[str, str]:
    """Environment overrides for ``ollama serve`` (also recorded in run.json)."""
    return {
        "OLLAMA_HOST": f"127.0.0.1:{port}",
        "OLLAMA_NUM_PARALLEL": str(settings.parallel),
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": KEEP_ALIVE,
        "OLLAMA_CONTEXT_LENGTH": str(settings.ctx),
        "OLLAMA_FLASH_ATTENTION": "1" if settings.flash_attn == "on" else "0",
        "OLLAMA_NOPRUNE": "1",
    }


def parse_version(text: str) -> str | None:
    m = _VERSION_RE.search(text)
    return m.group(1) if m else None


def blob_digest_from_modelfile(modelfile: str) -> str | None:
    """``/api/show`` returns a Modelfile whose ``FROM`` line points at ``.../sha256-<hex>``."""
    for line in modelfile.splitlines():
        if line.startswith("FROM "):
            m = _BLOB_RE.search(line)
            if m:
                return f"sha256:{m.group(1)}"
    return None


class OllamaRuntime(Runtime):
    name = "ollama"
    display = "Ollama"
    prompt_cache_modes = ("on",)  # always on, no switch (module docstring)

    def __init__(self, binary: str = "ollama") -> None:
        self.binary = binary

    def unsupported_reason(self, model: ModelSpec) -> str | None:
        return None if model.ollama is not None else "no [ollama] entry in models.toml"

    def preflight(self) -> dict[str, Any]:
        path = shutil.which(self.binary)
        if path is None:
            raise RuntimeUnavailable(f"{self.binary!r} not found on PATH (install Ollama)")
        text = run_capture([path, "--version"])
        return {
            "binary": redact_home(path),
            "version_text": text,
            "client_version": parse_version(text),
        }

    def make_server(
        self, model: ModelSpec, settings: BenchSettings, log_path: Path
    ) -> ManagedServer:
        port = free_port()
        env = dict(os.environ)
        env.update(bench_env(port, settings))
        return ManagedServer(
            [self.binary, "serve"],
            base_url=f"http://127.0.0.1:{port}",
            ready_path="/api/version",
            log_path=log_path,
            env=env,
            ready_timeout_s=settings.ready_timeout_s,
        )

    def _tag(self, model: ModelSpec) -> str:
        if model.ollama is None:
            raise ModelMissing(f"{model.id}: no [ollama] entry")
        return model.ollama.tag

    def has_model(self, server: ManagedServer, tag: str, client: httpx.Client) -> bool:
        r = client.post(f"{server.base_url}/api/show", json={"model": tag}, timeout=30.0)
        if r.status_code == 404:
            return False
        r.raise_for_status()
        return True

    def after_ready(self, server: ManagedServer, model: ModelSpec, client: httpx.Client) -> None:
        tag = self._tag(model)
        if not self.has_model(server, tag, client):
            raise ModelMissing(f"{tag} is not pulled; run `llmbench fetch --runtime ollama`")

    def request(
        self,
        model: ModelSpec,
        prompt_text: str,
        settings: BenchSettings,
        prompt_cache: str = "default",
    ) -> tuple[str, dict[str, Any]]:
        # `prompt_cache` is ignored: Ollama always caches (module docstring).
        return "/api/generate", {
            "model": self._tag(model),
            "prompt": prompt_text,
            "raw": True,
            "stream": True,
            "keep_alive": KEEP_ALIVE,
            "options": {
                "temperature": settings.temperature,
                "seed": settings.seed,
                "num_predict": settings.n_predict,
                "num_ctx": settings.ctx,
                "num_batch": settings.batch,
                "num_thread": settings.threads,
            },
        }

    def parser(self) -> StreamParser:
        return OllamaParser()

    def pull(
        self,
        server: ManagedServer,
        tag: str,
        client: httpx.Client,
        log: Callable[[str], None] = print,
    ) -> None:
        last_status = None
        with client.stream(
            "POST",
            f"{server.base_url}/api/pull",
            json={"model": tag, "stream": True},
            timeout=httpx.Timeout(30.0, read=900.0),
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.strip():
                    continue
                obj = parse_json_line(line, "ollama pull")
                if "error" in obj:
                    raise StreamError(f"ollama pull {tag}: {obj['error']}")
                status = obj.get("status")
                if status and status != last_status and not status.startswith("pulling "):
                    log(f"  {tag}: {status}")
                last_status = status

    def model_info(self, server: ManagedServer, model: ModelSpec, client: httpx.Client) -> dict:
        tag = self._tag(model)
        info: dict[str, Any] = {"tag": tag}
        show = client.post(f"{server.base_url}/api/show", json={"model": tag}, timeout=30.0)
        show.raise_for_status()
        s = show.json()
        info["details"] = s.get("details", {})
        info["model_digest"] = blob_digest_from_modelfile(s.get("modelfile", ""))
        expected = model.ollama.model_digest if model.ollama else None
        info["model_digest_expected"] = expected
        info["model_digest_match"] = None if expected is None else info["model_digest"] == expected
        tags = client.get(f"{server.base_url}/api/tags", timeout=30.0).json().get("models", [])
        for t in tags:
            if tag in (t.get("name"), t.get("model")):
                info["manifest_digest"] = t.get("digest")
                info["size"] = t.get("size")
                break
        return info

    def describe(
        self, server: ManagedServer, model: ModelSpec, client: httpx.Client
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            out["version"] = client.get(f"{server.base_url}/api/version").json().get("version")
        except (httpx.HTTPError, ValueError) as exc:
            out["version_error"] = str(exc)
        try:
            out["model"] = self.model_info(server, model, client)
        except (httpx.HTTPError, ValueError) as exc:
            out["model_error"] = str(exc)
        try:
            ps = client.get(f"{server.base_url}/api/ps").json().get("models", [])
            out["loaded"] = [
                {k: p.get(k) for k in ("name", "size", "size_vram", "context_length")} for p in ps
            ]
        except (httpx.HTTPError, ValueError) as exc:
            out["loaded_error"] = str(exc)
        out["engine"] = self._engine_info(server)
        out["env"] = {k: v for k, v in (server.env or {}).items() if k.startswith("OLLAMA_")}
        return redact_home(out)

    def _engine_info(self, server: ManagedServer) -> list[dict[str, Any]]:
        """Command line and version of the child process(es) doing the inference."""
        engines = []
        try:
            children = server.process.children(recursive=True)
        except psutil.Error:
            return engines
        for child in children:
            entry: dict[str, Any] = {}
            try:
                entry["name"] = child.name()
                entry["cmdline"] = child.cmdline()
                exe = child.exe()
                child_env = child.environ()
            except psutil.Error as exc:
                entry["error"] = str(exc)
                engines.append(entry)
                continue
            if "llama-server" in Path(exe).name:
                try:
                    text = run_capture([exe, "--version"], timeout=20.0, env=child_env)
                    entry["version_text"] = version_lines(text)
                except RuntimeUnavailable as exc:
                    entry["version_error"] = str(exc)
            engines.append(entry)
        return engines
