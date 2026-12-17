"""Shared pieces for runtimes: the per-request measurement, stream parsing, server lifecycle."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import httpx
import psutil

if TYPE_CHECKING:
    from llmbench.config import ModelSpec
    from llmbench.settings import BenchSettings


class RuntimeUnavailable(RuntimeError):
    """The runtime's binary or package is not installed or does not run."""


class ModelMissing(RuntimeError):
    """The model is not present locally; ``llmbench fetch`` should be run first."""


class ServerError(RuntimeError):
    """The server process failed to start, crashed, or never became ready."""


class StreamError(RuntimeError):
    """The streamed response was malformed, reported an error, or ended early."""


# --------------------------------------------------------------------------------------------
# Measurement


def _ratio(num: float | int | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return float(num) / den


@dataclass
class Measurement:
    """One streamed request, timed by the client and annotated with the server's own counters.

    All ``*_t`` / ``*_s`` values are seconds; ``*_t`` are offsets from the moment the request
    was sent. ``metrics_source`` is ``"server"`` when token counts and durations come from the
    runtime's metrics, ``"client"`` when they are derived from stream timestamps (MLX-LM).
    """

    metrics_source: str
    e2e_s: float
    ttft_s: float | None = None
    first_token_t: float | None = None
    last_token_t: float | None = None
    n_chunks: int = 0
    text: str = ""
    prompt_tokens: int | None = None
    prompt_tokens_cached: int | None = None
    prompt_eval_s: float | None = None
    gen_tokens: int | None = None
    decode_tokens: int | None = None
    decode_s: float | None = None
    stop_reason: str | None = None
    load_s: float | None = None
    server_metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_tokens_evaluated(self) -> int | None:
        if self.prompt_tokens is None:
            return None
        return self.prompt_tokens - (self.prompt_tokens_cached or 0)

    @property
    def prompt_tps(self) -> float | None:
        return _ratio(self.prompt_tokens_evaluated, self.prompt_eval_s)

    @property
    def decode_tps(self) -> float | None:
        return _ratio(self.decode_tokens, self.decode_s)

    @property
    def client_decode_tps(self) -> float | None:
        """Generated tokens after the first, divided by first-to-last content arrival."""
        if self.gen_tokens is None or self.first_token_t is None or self.last_token_t is None:
            return None
        return _ratio(self.gen_tokens - 1, self.last_token_t - self.first_token_t)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prompt_tokens_evaluated"] = self.prompt_tokens_evaluated
        d["prompt_tps"] = self.prompt_tps
        d["decode_tps"] = self.decode_tps
        d["client_decode_tps"] = self.client_decode_tps
        return d


# --------------------------------------------------------------------------------------------
# Stream parsing


def sse_data(line: str) -> str | None:
    """Payload of an SSE ``data:`` field, or ``None`` for blank lines, comments and other fields.

    llama-server sends ``:`` comment lines as keep-alive pings during long prompt processing
    (``server-context.cpp``), so comments must be ignored rather than treated as errors.
    """
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    payload = line[5:]
    return payload[1:] if payload.startswith(" ") else payload


def parse_json_line(line: str, where: str) -> dict[str, Any]:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise StreamError(f"{where}: not JSON: {line[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise StreamError(f"{where}: expected a JSON object, got {type(obj).__name__}")
    return obj


class StreamParser(ABC):
    """Consumes one response line at a time, with the time it arrived."""

    metrics_source: ClassVar[str] = "server"

    def __init__(self) -> None:
        self.first_t: float | None = None
        self.last_t: float | None = None
        self.n_chunks = 0
        self._pieces: list[str] = []
        self.final: dict[str, Any] | None = None

    def _content(self, piece: str | None, t: float) -> None:
        if not piece:
            return
        if self.first_t is None:
            self.first_t = t
        self.last_t = t
        self.n_chunks += 1
        self._pieces.append(piece)

    @property
    def text(self) -> str:
        return "".join(self._pieces)

    def _base(self, t_end: float) -> Measurement:
        return Measurement(
            metrics_source=self.metrics_source,
            e2e_s=t_end,
            ttft_s=self.first_t,
            first_token_t=self.first_t,
            last_token_t=self.last_t,
            n_chunks=self.n_chunks,
            text=self.text,
        )

    @abstractmethod
    def feed(self, line: str, t: float) -> None: ...

    @abstractmethod
    def finish(self, t_end: float) -> Measurement: ...


# --------------------------------------------------------------------------------------------
# Server lifecycle


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def redact_home(value: Any) -> Any:
    """Replace the user's home directory with ``~`` in strings (recursively in lists/dicts).

    Results may be committed to a public repository; local paths would leak the user name.
    """
    home = str(Path.home())
    if isinstance(value, str):
        return value.replace(home, "~") if home and home != "/" else value
    if isinstance(value, list):
        return [redact_home(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_home(v) for v in value)
    if isinstance(value, dict):
        return {k: redact_home(v) for k, v in value.items()}
    return value


class ManagedServer:
    """A server subprocess in its own process group, with output captured to a log file."""

    def __init__(
        self,
        argv: list[str],
        *,
        base_url: str,
        ready_path: str,
        log_path: Path,
        env: dict[str, str] | None = None,
        ready_timeout_s: float = 600.0,
    ) -> None:
        self.argv = argv
        self.base_url = base_url
        self.ready_path = ready_path
        self.log_path = Path(log_path)
        self.env = env
        self.ready_timeout_s = ready_timeout_s
        self.popen: subprocess.Popen[bytes] | None = None
        self.ready_s: float | None = None
        self._log_fh: Any = None
        self._t_start = 0.0

    @property
    def pid(self) -> int:
        if self.popen is None:
            raise ServerError("server not started")
        return self.popen.pid

    @property
    def process(self) -> psutil.Process:
        return psutil.Process(self.pid)

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("ab")
        self._log_fh.write(f"$ {' '.join(self.argv)}\n".encode())
        self._log_fh.flush()
        try:
            self.popen = subprocess.Popen(
                self.argv,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._log_fh.close()
            raise ServerError(f"could not start {self.argv[0]!r}: {exc}") from exc
        self._t_start = time.monotonic()

    def log_tail(self, lines: int = 30) -> str:
        try:
            text = self.log_path.read_text("utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def wait_ready(self, client: httpx.Client) -> float:
        deadline = self._t_start + self.ready_timeout_s
        url = self.base_url + self.ready_path
        while time.monotonic() < deadline:
            if self.popen is None or self.popen.poll() is not None:
                code = None if self.popen is None else self.popen.returncode
                raise ServerError(f"server exited with code {code}; log tail:\n{self.log_tail()}")
            try:
                r = client.get(url, timeout=5.0)
                if r.status_code == 200:
                    self.ready_s = time.monotonic() - self._t_start
                    return self.ready_s
            except httpx.TransportError:
                pass
            time.sleep(0.25)
        raise ServerError(f"server not ready after {self.ready_timeout_s:.0f}s ({url})")

    def alive(self) -> bool:
        return self.popen is not None and self.popen.poll() is None

    def stop(self, timeout: float = 20.0) -> None:
        if self.popen is None:
            return
        descendants: list[psutil.Process] = []
        if self.popen.poll() is None:
            try:
                descendants = psutil.Process(self.popen.pid).children(recursive=True)
            except psutil.Error:
                descendants = []
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.popen.pid, signal.SIGTERM)
            try:
                self.popen.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.popen.pid, signal.SIGKILL)
                self.popen.wait(timeout=10)
        # Children that moved to their own process group would survive killpg.
        for proc in descendants:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except psutil.NoSuchProcess:
                continue
            except psutil.TimeoutExpired:
                proc.kill()
            except psutil.Error:
                continue
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


def run_capture(argv: list[str], timeout: float = 30.0, env: dict[str, str] | None = None) -> str:
    """Run a short command and return stdout+stderr; raises RuntimeUnavailable on failure."""
    try:
        cp = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeUnavailable(f"{argv[0]}: {exc}") from exc
    return (cp.stdout + cp.stderr).strip()


# --------------------------------------------------------------------------------------------
# Runtime interface


class Runtime(ABC):
    name: ClassVar[str]
    display: ClassVar[str]
    prompt_cache_modes: ClassVar[tuple[str, ...]] = ()
    """Modes the prompt-cache test measures: ``("off", "on")`` if each request can switch the
    prompt cache, ``("on",)`` if it is always on, empty if neither is known (the test skips it)."""

    @abstractmethod
    def unsupported_reason(self, model: ModelSpec) -> str | None:
        """Why this runtime cannot run ``model`` (``None`` if it can)."""

    @abstractmethod
    def preflight(self) -> dict[str, Any]:
        """Check the runtime is installed; return version information for run.json."""

    @abstractmethod
    def make_server(
        self, model: ModelSpec, settings: BenchSettings, log_path: Path
    ) -> ManagedServer: ...

    def after_ready(self, server: ManagedServer, model: ModelSpec, client: httpx.Client) -> None:
        """Hook run once the server answers (e.g. check the model is present)."""
        return None

    @abstractmethod
    def request(
        self,
        model: ModelSpec,
        prompt_text: str,
        settings: BenchSettings,
        prompt_cache: str = "default",
    ) -> tuple[str, dict[str, Any]]:
        """Return ``(path, json_body)`` for one streamed generation request.

        ``prompt_cache`` is ``"default"`` (leave the server's choice alone) or one of
        ``prompt_cache_modes``; runtimes without a switch ignore it.
        """

    @abstractmethod
    def parser(self) -> StreamParser: ...

    def describe(
        self, server: ManagedServer, model: ModelSpec, client: httpx.Client
    ) -> dict[str, Any]:
        """Versions, digests and effective settings, collected after warm-up."""
        return {}
