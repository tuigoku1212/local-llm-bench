"""llama.cpp: ``llama-server`` + ``POST /completion`` (streaming server-sent events).

Field names verified against ggml-org/llama.cpp at tag b12948 (commit 18264f8):

* ``tools/server/README.md`` ("POST /completion"): request options ``prompt``, ``n_predict``,
  ``ignore_eos``, ``temperature``, ``seed``, ``stream``, ``cache_prompt`` (default ``true``). In
  streaming mode each event is ``data: {json}``; partial events carry ``content`` and
  ``stop: false``; the last one has ``stop: true``, ``stop_type`` (``limit`` when ``n_predict``
  was reached, ``eos`` otherwise), ``tokens_evaluated`` and a ``timings`` object.
* ``tools/server/server-common.cpp`` (``server_slot_stats::to_json``): ``timings`` holds
  ``cache_n`` (prompt tokens reused from cache), ``prompt_n`` (prompt tokens processed),
  ``prompt_ms``, ``predicted_n``, ``predicted_ms`` and the derived ``*_per_second`` values.
* ``tools/server/server-context.cpp``: while a long prompt is processed the server may send
  ``:`` comment lines as SSE pings; errors arrive as ``data: {"error": {...}}``.

The output length is forced with ``n_predict`` + ``ignore_eos: true``.

Prompt cache (used by ``--prompt-cache-test``; same tag, checked 2026-12-17):

* ``tools/server/README.md``: ``cache_prompt`` "Re-use KV cache from a previous request if
  possible", default ``true``. Server flags ``--cache-reuse`` (KV shifting of chunks, default 0)
  and ``--cache-ram`` (earlier prompts kept in RAM, default 8192 MiB, 0 disables) are left at
  their defaults; ``--llamacpp-args`` can change them.
* ``tools/server/server-context.cpp`` (slot start): with ``cache_prompt`` the slot reuses
  ``get_common_prefix`` of its cached tokens and the new prompt (minus one token on a full match,
  so logits are computed); without it ``n_past = 0`` and the whole prompt is processed again.
  ``timings.cache_n`` reports the reused tokens either way.

Normal runs do not send ``cache_prompt`` (the default applies; nonces keep reuse to BOS). The
prompt-cache test sends it explicitly, ``false`` or ``true``, on every request.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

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
    sse_data,
)

if TYPE_CHECKING:
    from llmbench.config import ModelSpec
    from llmbench.settings import BenchSettings

TIMING_KEYS = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")
_BUILD_RE = re.compile(r"build (\d+)|version: (\d+) \(")


class LlamaCppParser(StreamParser):
    metrics_source = "server"

    def feed(self, line: str, t: float) -> None:
        payload = sse_data(line.rstrip("\r\n"))
        if payload is None or payload.strip() == "[DONE]":
            return
        obj = parse_json_line(payload, "llama-server")
        if "error" in obj:
            err = obj["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise StreamError(f"llama-server: {msg}")
        self._content(obj.get("content"), t)
        if obj.get("stop") is True:
            self.final = obj

    def finish(self, t_end: float) -> Measurement:
        if self.final is None:
            raise StreamError("llama-server: stream ended without a stop=true event")
        f = self.final
        timings = f.get("timings")
        if not isinstance(timings, dict):
            raise StreamError("llama-server: final event has no timings object")
        m = self._base(t_end)
        cache_n = timings.get("cache_n")
        prompt_n = timings.get("prompt_n")
        if prompt_n is not None:
            m.prompt_tokens = prompt_n + (cache_n or 0)
        else:
            m.prompt_tokens = f.get("tokens_evaluated")
        m.prompt_tokens_cached = cache_n
        if timings.get("prompt_ms") is not None:
            m.prompt_eval_s = float(timings["prompt_ms"]) / 1000.0
        m.gen_tokens = timings.get("predicted_n", f.get("tokens_predicted"))
        m.decode_tokens = m.gen_tokens
        if timings.get("predicted_ms") is not None:
            m.decode_s = float(timings["predicted_ms"]) / 1000.0
        m.stop_reason = f.get("stop_type")
        m.server_metrics = {k: timings[k] for k in TIMING_KEYS if k in timings}
        m.server_metrics["tokens_evaluated"] = f.get("tokens_evaluated")
        return m


def version_lines(text: str) -> str:
    """Keep the ``version:`` and ``built with`` lines of ``--version`` (backend logs are noise)."""
    keep = [ln for ln in text.splitlines() if ln.startswith(("version:", "built with"))]
    return "\n".join(keep) if keep else "\n".join(text.splitlines()[:2])


def parse_build_number(text: str) -> int | None:
    m = _BUILD_RE.search(text)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


_HASH_CACHE: dict[tuple[str, int, float], str] = {}


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime)
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


class LlamaCppRuntime(Runtime):
    name = "llamacpp"
    display = "llama.cpp"
    prompt_cache_modes = ("off", "on")  # per-request `cache_prompt`

    def __init__(self, binary: str = "llama-server", gguf_dir: Path | str = "models/gguf") -> None:
        self.binary = binary
        self.gguf_dir = Path(gguf_dir)

    def model_path(self, model: ModelSpec) -> Path:
        if model.gguf is None:
            raise ModelMissing(f"{model.id}: no [gguf] entry")
        return self.gguf_dir / model.id / model.gguf.file

    def unsupported_reason(self, model: ModelSpec) -> str | None:
        return None if model.gguf is not None else "no [gguf] entry in models.toml"

    def preflight(self) -> dict[str, Any]:
        path = shutil.which(self.binary)
        if path is None:
            raise RuntimeUnavailable(f"{self.binary!r} not found on PATH (install llama.cpp)")
        text = version_lines(run_capture([path, "--version"]))
        return {
            "binary": redact_home(path),
            "version_text": text,
            "build": parse_build_number(text),
        }

    def server_argv(self, model: ModelSpec, settings: BenchSettings, port: int) -> list[str]:
        return [
            self.binary,
            "--model", str(self.model_path(model)),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--threads", str(settings.threads),
            "--ctx-size", str(settings.ctx),
            "--batch-size", str(settings.batch),
            "--ubatch-size", str(settings.batch),
            "--parallel", str(settings.parallel),
            "--flash-attn", settings.flash_attn,
            "--no-webui",
            *settings.llamacpp_extra,
        ]  # fmt: skip

    def make_server(
        self, model: ModelSpec, settings: BenchSettings, log_path: Path
    ) -> ManagedServer:
        path = self.model_path(model)
        if not path.is_file():
            raise ModelMissing(f"{path} not found; run `llmbench fetch --runtime llamacpp`")
        port = free_port()
        return ManagedServer(
            self.server_argv(model, settings, port),
            base_url=f"http://127.0.0.1:{port}",
            ready_path="/health",
            log_path=log_path,
            ready_timeout_s=settings.ready_timeout_s,
        )

    def request(
        self,
        model: ModelSpec,
        prompt_text: str,
        settings: BenchSettings,
        prompt_cache: str = "default",
    ) -> tuple[str, dict[str, Any]]:
        body: dict[str, Any] = {
            "prompt": prompt_text,
            "n_predict": settings.n_predict,
            "ignore_eos": True,
            "temperature": settings.temperature,
            "seed": settings.seed,
            "stream": True,
        }
        if prompt_cache in self.prompt_cache_modes:
            body["cache_prompt"] = prompt_cache == "on"
        elif prompt_cache != "default":
            raise ValueError(f"llama-server: unknown prompt_cache mode {prompt_cache!r}")
        return "/completion", body

    def parser(self) -> StreamParser:
        return LlamaCppParser()

    def describe(
        self, server: ManagedServer, model: ModelSpec, client: httpx.Client
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"argv": server.argv}
        try:
            props = client.get(f"{server.base_url}/props", timeout=30.0).json()
            dgs = props.get("default_generation_settings", {})
            out["build_info"] = props.get("build_info")
            out["n_ctx"] = dgs.get("n_ctx")
            out["total_slots"] = props.get("total_slots")
            out["model_path"] = props.get("model_path")
            out["model_ftype"] = props.get("model_ftype")
        except (httpx.HTTPError, ValueError) as exc:
            out["props_error"] = str(exc)
        path = self.model_path(model)
        out["gguf_file"] = str(path)
        out["gguf_size"] = path.stat().st_size
        out["gguf_sha256"] = sha256_file(path)
        expected = model.gguf.sha256 if model.gguf else None
        out["gguf_sha256_match"] = None if expected is None else out["gguf_sha256"] == expected
        return redact_home(out)
