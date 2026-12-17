"""MLX-LM (Apple Silicon only): ``mlx_lm server`` + ``POST /v1/completions`` (OpenAI-style SSE).

Verified against ml-explore/mlx-lm at commit 3c5fda5 (``mlx_lm/server.py``, PyPI 0.32.2):

* ``python -m mlx_lm server --model <path-or-repo> --host --port``; ``GET /health`` returns 200
  once the server is healthy.
* Streaming text completions send ``data: {"choices": [{"text": ..., "finish_reason": ...}]}``
  events and ``data: [DONE]``. With ``stream_options: {"include_usage": true}`` an extra event
  with ``choices: []`` and ``usage.prompt_tokens`` / ``usage.completion_tokens`` /
  ``usage.prompt_tokens_details.cached_tokens`` arrives before ``[DONE]``.
* There are no server-side timings and no ``ignore_eos``. Prompt time is approximated by the
  client TTFT and decode speed by ``(completion_tokens - 1) / (last chunk - first chunk)``, so
  MLX rows are marked as client-derived in the report. ``max_tokens`` caps the length.

MLX models are 4-bit affine quantisations from mlx-community, not Q4_K_M; compare MLX rows with
that in mind.
"""

from __future__ import annotations

import platform
import sys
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

_VERSION_SNIPPET = "import mlx_lm, mlx.core as mx; print(mlx_lm.__version__, mx.__version__)"
_SNAPSHOT_SNIPPET = (
    "import sys; from huggingface_hub import snapshot_download as s; "
    "print(s(sys.argv[1], revision=sys.argv[2] or None, local_files_only=sys.argv[3] == '1'))"
)


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


class MlxParser(StreamParser):
    metrics_source = "client"

    def __init__(self) -> None:
        super().__init__()
        self.usage: dict[str, Any] | None = None
        self.finish_reason: str | None = None
        self.done = False

    def feed(self, line: str, t: float) -> None:
        payload = sse_data(line.rstrip("\r\n"))
        if payload is None:
            return
        if payload.strip() == "[DONE]":
            self.done = True
            return
        obj = parse_json_line(payload, "mlx_lm")
        if "error" in obj:
            raise StreamError(f"mlx_lm: {obj['error']}")
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        for choice in obj.get("choices") or []:
            self._content(choice.get("text"), t)
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    def finish(self, t_end: float) -> Measurement:
        if self.usage is None:
            raise StreamError("mlx_lm: no usage event (stream_options.include_usage missing?)")
        m = self._base(t_end)
        u = self.usage
        m.prompt_tokens = u.get("prompt_tokens")
        m.prompt_tokens_cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        m.prompt_eval_s = self.first_t
        m.gen_tokens = u.get("completion_tokens")
        if m.gen_tokens is not None and self.first_t is not None and self.last_t is not None:
            m.decode_tokens = m.gen_tokens - 1
            m.decode_s = self.last_t - self.first_t
        m.stop_reason = self.finish_reason
        m.server_metrics = {"usage": u}
        return m


class MlxRuntime(Runtime):
    name = "mlx"
    display = "MLX-LM"

    def __init__(self, python: str = sys.executable) -> None:
        self.python = python

    def unsupported_reason(self, model: ModelSpec) -> str | None:
        if not is_apple_silicon():
            return "MLX-LM runs on Apple Silicon only"
        if model.mlx is None:
            return "no [mlx] entry in models.toml"
        return None

    def preflight(self) -> dict[str, Any]:
        if not is_apple_silicon():
            raise RuntimeUnavailable("MLX-LM runs on Apple Silicon only")
        text = run_capture([self.python, "-c", _VERSION_SNIPPET])
        parts = text.split()
        if len(parts) != 2:
            raise RuntimeUnavailable(
                f"mlx-lm not importable ({text[-200:]}); `uv sync --extra mlx`"
            )
        return {"python": redact_home(self.python), "mlx_lm": parts[0], "mlx": parts[1]}

    def snapshot(self, model: ModelSpec, *, download: bool) -> Path:
        if model.mlx is None:
            raise ModelMissing(f"{model.id}: no [mlx] entry")
        argv = [
            self.python,
            "-c",
            _SNAPSHOT_SNIPPET,
            model.mlx.repo,
            model.mlx.revision or "",
            "0" if download else "1",
        ]
        text = run_capture(argv, timeout=3600.0 if download else 60.0)
        path = Path(text.splitlines()[-1]) if text else Path()
        if not path.is_dir():
            hint = "" if download else "; run `llmbench fetch --runtime mlx`"
            raise ModelMissing(f"{model.mlx.repo}: not available locally{hint} ({text[-200:]})")
        return path

    def make_server(
        self, model: ModelSpec, settings: BenchSettings, log_path: Path
    ) -> ManagedServer:
        path = self.snapshot(model, download=False)
        port = free_port()
        argv = [
            self.python, "-m", "mlx_lm", "server",
            "--model", str(path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-tokens", str(settings.n_predict),
            "--temp", str(settings.temperature),
        ]  # fmt: skip
        return ManagedServer(
            argv,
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
        # No prompt-cache switch is verified here, so `prompt_cache_modes` stays empty and the
        # prompt-cache test skips MLX-LM; `prompt_cache` is ignored.
        return "/v1/completions", {
            "prompt": prompt_text,
            "max_tokens": settings.n_predict,
            "temperature": settings.temperature,
            "seed": settings.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    def parser(self) -> StreamParser:
        return MlxParser()

    def describe(
        self, server: ManagedServer, model: ModelSpec, client: httpx.Client
    ) -> dict[str, Any]:
        mlx = model.mlx
        return redact_home(
            {
                "argv": server.argv,
                "repo": mlx.repo if mlx else None,
                "revision": mlx.revision if mlx else None,
            }
        )
