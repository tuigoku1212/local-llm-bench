"""End to end: the real runner, servers, RSS sampler and report, against fake servers.

``tests/fake_server.py`` stands in for both ``ollama serve`` and ``llama-server``; it is started
as a real subprocess through tiny wrapper scripts, exactly as the real binaries would be.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import stat
import sys
from pathlib import Path

import psutil
import pytest

from llmbench.config import GgufSpec, ModelSpec, OllamaSpec
from llmbench.prompts import load_prompts
from llmbench.report import write_report
from llmbench.runner import BenchRun, make_run_dir, runtime_order, slugify
from llmbench.runtimes import LlamaCppRuntime, OllamaRuntime
from llmbench.settings import BenchSettings

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

FAKE = Path(__file__).parent / "fake_server.py"
FAKE_DIGEST = "sha256:" + "ab" * 32


def wrapper(bin_dir: Path, name: str) -> str:
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def fake_model(gguf_dir: Path, model_id: str, tag: str = "fake:q4") -> ModelSpec:
    file = f"{model_id}-Q4_K_M.gguf"
    data = b"GGUF" + model_id.encode() * 100
    target = gguf_dir / model_id / file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return ModelSpec(
        id=model_id,
        name=model_id,
        params_b=1.0,
        quant="Q4_K_M",
        license="mit",
        sets=("ci",),
        ollama=OllamaSpec(tag=tag, model_digest=FAKE_DIGEST),
        gguf=GgufSpec("o/r", "0" * 40, file, hashlib.sha256(data).hexdigest(), len(data)),
    )


def fake_children() -> list[psutil.Process]:
    out = []
    for p in psutil.Process().children(recursive=True):
        try:
            if any("fake_server.py" in part or "time.sleep(120)" in part for part in p.cmdline()):
                out.append(p)
        except psutil.Error:
            continue
    return out


@pytest.fixture
def setup(tmp_path):
    bins = tmp_path / "bin"
    runtimes = [
        OllamaRuntime(binary=wrapper(bins, "ollama")),
        LlamaCppRuntime(binary=wrapper(bins, "llama-server"), gguf_dir=tmp_path / "gguf"),
    ]
    models = [fake_model(tmp_path / "gguf", "alpha-1b"), fake_model(tmp_path / "gguf", "beta-1b")]
    settings = BenchSettings(
        reps=2, warmup=1, n_predict=8, threads=2, rss_interval_s=0.01, ready_timeout_s=30
    )
    return tmp_path, runtimes, models, settings


def test_full_run_with_fake_servers(setup):
    tmp_path, runtimes, models, settings = setup
    out = tmp_path / "results" / "test" / "20261203T000000Z"
    run = BenchRun(
        out_dir=out,
        label="test",
        settings=settings,
        prompts=load_prompts(),
        models=models,
        runtimes=runtimes,
        log=lambda _msg: None,
    )
    assert run.execute() == 0

    records = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    assert len(records) == 2 * 2 * (1 + 2 * 2)
    assert all(r["error"] is None for r in records), [r["error"] for r in records if r["error"]]
    measured = [r for r in records if not r["warmup"]]
    assert {r["prompt"] for r in measured} == {"short", "long"}
    for r in measured:
        assert r["gen_tokens"] == 8
        assert 0 < r["ttft_s"] <= r["e2e_s"]
        assert r["prompt_tokens_cached"] == 1
        assert r["prompt_tokens_evaluated"] == r["prompt_tokens"] - 1
        assert r["decode_tps"] == pytest.approx(1000.0)  # fake: 1 ms per generated token
        assert r["peak_rss_bytes"] > 1_000_000
    # Long prompts carry many more tokens than short ones.
    long_tokens = min(r["prompt_tokens"] for r in measured if r["prompt"] == "long")
    short_tokens = max(r["prompt_tokens"] for r in measured if r["prompt"] == "short")
    assert long_tokens > 10 * short_tokens
    # Every request on a server starts with a different nonce word.
    for rt in ("ollama", "llamacpp"):
        seqs = [r["nonce"] for r in records if r["runtime"] == rt and r["model"] == "alpha-1b"]
        assert all(a[0] != b[0] for a, b in itertools.pairwise(seqs))

    meta = json.loads((out / "run.json").read_text())
    assert meta["status"] == "complete"
    assert [(p["model"], p["runtime"]) for p in meta["pairs"]] == [
        ("alpha-1b", "ollama"),
        ("alpha-1b", "llamacpp"),
        ("beta-1b", "llamacpp"),  # order alternates per model
        ("beta-1b", "ollama"),
    ]
    by = {(p["runtime"], p["model"]): p for p in meta["pairs"]}
    ol = by[("ollama", "alpha-1b")]
    assert ol["describe"]["version"] == "0.0.0-fake"
    assert ol["describe"]["model"]["model_digest_match"] is True
    assert ol["describe"]["env"]["OLLAMA_NUM_PARALLEL"] == "1"
    assert len(ol["idle_rss_breakdown"]) >= 2  # server + its inference child
    lc = by[("llamacpp", "alpha-1b")]
    assert lc["describe"]["build_info"] == "b0-fake"
    assert lc["describe"]["gguf_sha256_match"] is True
    assert "--threads" in lc["argv"] and "2" in lc["argv"]
    assert meta["runtimes"]["llamacpp"]["build"] == 0
    assert meta["settings"]["reps"] == 2

    assert fake_children() == []  # every server and its children were stopped

    paths = write_report(out)
    md = paths["report"].read_text()
    assert "`alpha-1b`: identical" in md
    assert "every measured run generated 8 tokens" in md
    assert "Errors:** none" in md


def test_missing_model_fails_the_pair_but_not_the_run(setup):
    tmp_path, runtimes, models, settings = setup
    ghost = fake_model(tmp_path / "gguf", "ghost-1b", tag="ghost:q4")
    (tmp_path / "gguf" / "ghost-1b" / ghost.gguf.file).unlink()  # type: ignore[union-attr]
    out = tmp_path / "out"
    run = BenchRun(
        out_dir=out,
        label="t",
        settings=settings,
        prompts=load_prompts(),
        models=[models[0], ghost],
        runtimes=runtimes,
        log=lambda _msg: None,
    )
    assert run.execute() == 1
    meta = json.loads((out / "run.json").read_text())
    status = {(p["runtime"], p["model"]): p for p in meta["pairs"]}
    assert status[("ollama", "alpha-1b")]["status"] == "ok"
    assert status[("ollama", "ghost-1b")]["status"] == "failed"
    assert "not pulled" in status[("ollama", "ghost-1b")]["error"]
    assert status[("llamacpp", "ghost-1b")]["status"] == "failed"
    assert "llmbench fetch" in status[("llamacpp", "ghost-1b")]["error"]
    assert fake_children() == []


def test_unavailable_runtime_is_reported(setup, tmp_path):
    _tmp, _runtimes, models, settings = setup
    out = tmp_path / "out2"
    run = BenchRun(
        out_dir=out,
        label="t",
        settings=settings,
        prompts=load_prompts(),
        models=models[:1],
        runtimes=[OllamaRuntime(binary=str(tmp_path / "no-such-ollama"))],
        log=lambda _msg: None,
    )
    assert run.execute() == 1
    meta = json.loads((out / "run.json").read_text())
    assert meta["runtimes"]["ollama"]["available"] is False
    assert meta["pairs"][0]["status"] == "skipped"


def test_run_dir_naming_and_order_helpers(tmp_path):
    from datetime import UTC, datetime

    d = make_run_dir(tmp_path, "ubuntu 24.04/arm", datetime(2026, 12, 3, 9, 5, 7, tzinfo=UTC))
    assert d == tmp_path / "ubuntu-24.04-arm" / "20261203T090507Z"
    assert slugify("///") == "run"
    a, b = OllamaRuntime(), LlamaCppRuntime()
    assert runtime_order([a, b], 0, "alternate") == [a, b]
    assert runtime_order([a, b], 1, "alternate") == [b, a]
    assert runtime_order([a, b], 1, "fixed") == [a, b]


def test_cli_models_command(capsys, monkeypatch):
    from llmbench.cli import main

    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    assert main(["models", "--ids"]) == 0
    ids = capsys.readouterr().out.strip().split(",")
    assert len(ids) >= 6
    assert main(["models", "--select", "nope"]) == 2
