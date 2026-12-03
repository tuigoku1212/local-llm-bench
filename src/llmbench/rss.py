"""Peak resident memory of a server process tree, sampled in a background thread.

Ollama does the inference in a child process (``ollama serve`` starts a ``llama-server``), so the
sampler sums RSS over the root process and all of its descendants. Summing RSS double-counts
pages shared between the processes (mostly shared libraries), which overstates Ollama slightly;
it is still the honest "what does running this cost" number. Model weights are mmap'ed by both
runtimes, so resident weight pages are included once they have been touched.

The process objects only need ``memory_info().rss`` and ``children(recursive=True)``, so tests
can pass a fake instead of a real :class:`psutil.Process`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Protocol

import psutil

_GONE = (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied)


class ProcessLike(Protocol):
    def memory_info(self) -> Any: ...

    def children(self, recursive: bool = ...) -> list[Any]: ...


def tree_rss(root: ProcessLike) -> int:
    """Sum of RSS over ``root`` and its descendants; vanished children are skipped.

    Raises :class:`psutil.NoSuchProcess` if the root itself is gone.
    """
    total = root.memory_info().rss
    try:
        kids = root.children(recursive=True)
    except _GONE:
        kids = []
    for child in kids:
        try:
            total += child.memory_info().rss
        except _GONE:
            continue
    return total


def tree_breakdown(root: ProcessLike) -> list[dict[str, Any]]:
    """Per-process RSS for reporting (name and RSS only; no command lines or environment)."""
    rows = []
    procs = [root]
    with suppress(_GONE):
        procs += root.children(recursive=True)
    for p in procs:
        try:
            name = p.name() if hasattr(p, "name") else "?"
            rows.append({"name": name, "rss_bytes": p.memory_info().rss})
        except _GONE:
            continue
    return rows


@dataclass
class Window:
    """Peak observed between ``window()`` entry and exit."""

    peak_bytes: int = 0
    samples: int = 0
    _closed: bool = field(default=False, repr=False)


class RssSampler:
    """Polls :func:`tree_rss` every ``interval`` seconds while running.

    Use :meth:`window` around each request to get that request's peak. One sample is always
    taken at window entry and exit, so very short requests still get a value.
    """

    def __init__(
        self,
        root: ProcessLike,
        interval: float = 0.05,
        measure: Callable[[ProcessLike], int] = tree_rss,
    ) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.root = root
        self.interval = interval
        self._measure = measure
        self._lock = threading.Lock()
        self._windows: list[Window] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.overall_peak_bytes = 0
        self.last_error: str | None = None

    def sample_once(self) -> int | None:
        try:
            value = self._measure(self.root)
        except _GONE as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        with self._lock:
            self.overall_peak_bytes = max(self.overall_peak_bytes, value)
            for w in self._windows:
                w.peak_bytes = max(w.peak_bytes, value)
                w.samples += 1
        return value

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample_once()

    def start(self) -> RssSampler:
        if self._thread is not None:
            raise RuntimeError("sampler already started")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> RssSampler:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @contextmanager
    def window(self) -> Iterator[Window]:
        w = Window()
        with self._lock:
            self._windows.append(w)
        self.sample_once()
        try:
            yield w
        finally:
            self.sample_once()
            with self._lock:
                self._windows.remove(w)
            w._closed = True
