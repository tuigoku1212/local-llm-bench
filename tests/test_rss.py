"""The RSS sampler, driven by fake processes (no real process needed)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import psutil
import pytest

from llmbench.rss import RssSampler, tree_breakdown, tree_rss


class FakeProc:
    def __init__(self, rss, children=(), name="proc", gone=False):
        self._rss = rss  # an int, or a callable returning one
        self._children = list(children)
        self._name = name
        self.gone = gone

    def memory_info(self):
        if self.gone:
            raise psutil.NoSuchProcess(pid=1234)
        value = self._rss() if callable(self._rss) else self._rss
        return SimpleNamespace(rss=value)

    def children(self, recursive=False):
        # Like psutil, the listing itself works from a snapshot of the process table: a child
        # that has exited may still be listed, and only fails when it is queried.
        if self.gone:
            raise psutil.NoSuchProcess(pid=1234)
        out = []
        for c in self._children:
            out.append(c)
            if recursive and not c.gone:
                out.extend(c.children(recursive=True))
        return out

    def name(self):
        if self.gone:
            raise psutil.NoSuchProcess(pid=1234)
        return self._name


def test_tree_rss_sums_root_and_all_descendants():
    grandchild = FakeProc(5)
    root = FakeProc(100, [FakeProc(20, [grandchild]), FakeProc(3)])
    assert tree_rss(root) == 128


def test_vanished_child_is_skipped():
    root = FakeProc(100, [FakeProc(20, gone=True), FakeProc(3)])
    assert tree_rss(root) == 103


def test_root_gone_raises_and_sampler_records_it():
    root = FakeProc(100, gone=True)
    with pytest.raises(psutil.NoSuchProcess):
        tree_rss(root)
    sampler = RssSampler(root, interval=0.01)
    assert sampler.sample_once() is None
    assert "NoSuchProcess" in (sampler.last_error or "")


def test_window_reports_peak_within_window_only():
    values = iter([10, 50, 30, 999, 20, 40])
    root = FakeProc(lambda: next(values))
    sampler = RssSampler(root, interval=1.0)  # never started: manual samples only
    with sampler.window() as w1:  # samples 10 on entry
        sampler.sample_once()  # 50
    # exit sample 30
    assert w1.peak_bytes == 50
    assert w1.samples == 3
    sampler.sample_once()  # 999, outside any window
    with sampler.window() as w2:  # 20 on entry, 40 on exit
        pass
    assert w2.peak_bytes == 40
    assert sampler.overall_peak_bytes == 999


def test_background_thread_catches_a_short_spike():
    start = time.monotonic()

    def rss():
        elapsed = time.monotonic() - start
        return 5_000 if 0.05 < elapsed < 0.15 else 1_000

    sampler = RssSampler(FakeProc(rss), interval=0.005)
    with sampler, sampler.window() as w:
        time.sleep(0.25)
    assert w.peak_bytes == 5_000
    assert w.samples > 10


def test_sampler_rejects_bad_interval_and_double_start():
    with pytest.raises(ValueError):
        RssSampler(FakeProc(1), interval=0)
    s = RssSampler(FakeProc(1), interval=0.01).start()
    try:
        with pytest.raises(RuntimeError):
            s.start()
    finally:
        s.stop()


def test_tree_breakdown_lists_names_and_rss():
    root = FakeProc(100, [FakeProc(20, name="llama-server"), FakeProc(1, gone=True)], "ollama")
    assert tree_breakdown(root) == [
        {"name": "ollama", "rss_bytes": 100},
        {"name": "llama-server", "rss_bytes": 20},
    ]


def test_works_with_a_real_process():
    proc = psutil.Process()
    assert tree_rss(proc) > 1_000_000
