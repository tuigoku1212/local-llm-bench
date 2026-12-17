"""Report rendering and run comparison from synthetic results (no servers involved)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from llmbench.cli import main
from llmbench.compare import compare, find_runs
from llmbench.report import (
    fmt_num,
    fmt_summary,
    load_run,
    render_report,
    summarize_cells,
    write_report,
)
from llmbench.stats import summarize

MODELS = [
    {"id": "small-1b", "ollama": {"tag": "small:1b-q4_K_M", "model_digest": "sha256:" + "1" * 64},
     "gguf": {"repo": "o/Small-GGUF", "file": "Small-Q4_K_M.gguf", "sha256": "2" * 64}},
    {"id": "big-3b", "ollama": {"tag": "big:3b-q4_K_M", "model_digest": "sha256:" + "3" * 64},
     "gguf": {"repo": "o/Big-GGUF", "file": "Big-Q4_K_M.gguf", "sha256": "4" * 64}},
]  # fmt: skip


def record(runtime, model, prompt, rep, *, decode, ttft, gen=8, warmup=False, error=None, text="x"):
    return {
        "schema": 1,
        "runtime": runtime,
        "model": model,
        "prompt": prompt,
        "rep": rep,
        "warmup": warmup,
        "seq": rep,
        "ttft_s": ttft,
        "e2e_s": ttft + 1.0,
        "prompt_tokens": 60 if prompt == "short" else 1470,
        "prompt_tokens_cached": 1,
        "prompt_tps": 150.0 + rep,
        "decode_tps": decode,
        "client_decode_tps": decode * 0.98,
        "gen_tokens": gen,
        "peak_rss_bytes": (500 + rep) * 2**20,
        "metrics_source": "server",
        "text": text,
        "error": error,
    }


def make_run(root: Path, label: str, scale: float = 1.0) -> Path:
    run_dir = root / label / "20261203T120000Z"
    run_dir.mkdir(parents=True)
    meta = {
        "schema": 1,
        "label": label,
        "status": "complete",
        "started_at": "2026-12-03T12:00:00Z",
        "finished_at": "2026-12-03T12:30:00Z",
        "settings": {"reps": 5, "warmup": 1, "n_predict": 8, "temperature": 0.0, "threads": 4,
                     "ctx": 4096, "batch": 512, "flash_attn": "on", "order": "alternate"},
        "system": {"cpu_model": "Test CPU 9000", "cpu_logical": 4, "cpu_physical": 2,
                   "mem_total_bytes": 16 * 2**30, "os": "Linux", "os_release": "6.8",
                   "machine": "x86_64"},
        "models": MODELS,
        "runtimes": {
            "ollama": {"available": True, "client_version": "0.40.19"},
            "llamacpp": {"available": True, "version_text": "version: 1.1.0 (build 12948)"},
        },
        "pairs": [
            {"runtime": "ollama", "model": "small-1b", "status": "ok",
             "describe": {"version": "0.40.19",
                          "engine": [{"version_text": "version: 1.0.0 (build 12734, commit x)"}],
                          "model": {"model_digest_match": True}}},
            {"runtime": "llamacpp", "model": "small-1b", "status": "ok",
             "describe": {"build_info": "b12948-18264f8e", "gguf_sha256_match": True}},
            {"runtime": "ollama", "model": "big-3b", "status": "ok"},
            {"runtime": "llamacpp", "model": "big-3b", "status": "ok"},
        ],
    }  # fmt: skip
    (run_dir / "run.json").write_text(json.dumps(meta))
    rows = []
    for model, base in (("small-1b", 40.0), ("big-3b", 10.0)):
        for rt, factor in (("ollama", 0.95), ("llamacpp", 1.0)):
            rows.append(record(rt, model, "short", 0, decode=999, ttft=9, warmup=True))
            for rep in range(5):
                for prompt in ("short", "long"):
                    gen = 6 if (rt == "ollama" and model == "big-3b" and rep == 2) else 8
                    rows.append(
                        record(
                            rt,
                            model,
                            prompt,
                            rep,
                            decode=scale * factor * (base + rep),
                            ttft=0.2 + rep * 0.01 if prompt == "short" else 8.0 + rep,
                            gen=gen,
                            text="same text" if model == "small-1b" else f"{rt} text",
                        )
                    )
    rows.append(record("llamacpp", "big-3b", "long", 9, decode=1, ttft=1, error="StreamError: x"))
    (run_dir / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run_dir


def test_cells_exclude_warmup_and_errors(tmp_path):
    run = load_run(make_run(tmp_path, "linux-x86_64"))
    cells = summarize_cells(run)
    assert [(c.model, c.runtime, c.prompt) for c in cells][:4] == [
        ("small-1b", "ollama", "short"),
        ("small-1b", "ollama", "long"),
        ("small-1b", "llamacpp", "short"),
        ("small-1b", "llamacpp", "long"),
    ]
    c = cells[2]
    assert c.n == 5
    assert c.decode_tps is not None and c.decode_tps.median == pytest.approx(42.0)
    assert c.decode_tps.iqr == pytest.approx(2.0)
    assert c.peak_rss_mib == pytest.approx(504)
    by_key = {(c.model, c.runtime, c.prompt): c for c in cells}
    err = by_key[("big-3b", "llamacpp", "long")]
    assert (err.n, err.n_errors) == (5, 1)
    short = by_key[("big-3b", "ollama", "short")]
    assert short.n_short == 1 and short.min_gen_tokens == 6


def test_write_report_outputs(tmp_path):
    run_dir = make_run(tmp_path, "linux-x86_64")
    paths = write_report(run_dir)
    assert set(paths) == {"summary", "report", "chart"}
    assert paths["chart"].stat().st_size > 5_000
    assert paths["chart"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    with paths["summary"].open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8
    first = rows[0]
    assert (first["runtime"], first["model"], first["prompt"]) == ("ollama", "small-1b", "short")
    assert float(first["decode_tps_median"]) == pytest.approx(0.95 * 42)
    assert float(first["ttft_s_median"]) == pytest.approx(0.22)

    md = paths["report"].read_text()
    assert md.startswith("# Results: linux-x86_64")
    assert "## Short prompt (~50 tokens)" in md and "## Long prompt (~1,500 tokens)" in md
    assert "| `small-1b` | llama.cpp | 60 | 0.220 [0.020] | 152 [2] | 42.0 [2.0] |" in md
    assert "Ollama 0.40.19 (engine: llama-server, `version: 1.0.0 (build 12734, commit x)`)" in md
    assert "llama-server `b12948-18264f8e`" in md
    assert "1 of 5 runs, shortest 6 tokens" in md
    assert "1 failed request(s)" in md
    assert "`small-1b`: identical" in md
    assert "`big-3b`: diverge at character 0" in md
    assert "![Decode speed" in md
    assert "Test CPU 9000" in md


def test_report_without_chart(tmp_path):
    run_dir = make_run(tmp_path, "r")
    paths = write_report(run_dir, chart=False)
    assert "chart" not in paths
    assert "![" not in paths["report"].read_text()


def test_number_formatting():
    assert fmt_num(None) == "-"
    assert fmt_num(1234.5) == "1,234"  # banker's rounding is fine at this precision
    assert fmt_num(45.67) == "45.7"
    assert fmt_num(3.14159) == "3.14"
    assert fmt_num(0.123456) == "0.123"
    assert fmt_num(612.0, 0) == "612"
    assert fmt_summary(None) == "-"
    assert fmt_summary(summarize([40, 41, 42, 43, 44])) == "42.0 [2.0]"
    assert fmt_summary(summarize([0.21, 0.22, 0.23])) == "0.220 [0.010]"


def test_render_handles_empty_run(tmp_path):
    run_dir = make_run(tmp_path, "empty")
    (run_dir / "raw.jsonl").write_text("")
    run = load_run(run_dir)
    md = render_report(run, summarize_cells(run))
    assert "# Results: empty" in md
    assert "## Model files" in md


def test_load_run_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path)
    run_dir = make_run(tmp_path, "bad")
    (run_dir / "raw.jsonl").write_text("{not json}\n")
    with pytest.raises(ValueError, match=r"raw\.jsonl:1"):
        load_run(run_dir)


def test_compare_two_runs_with_ratio(tmp_path):
    a = make_run(tmp_path, "ubuntu-latest-x64")
    b = make_run(tmp_path, "ubuntu-24.04-arm64", scale=1.5)
    md = compare([a, b])
    assert md.startswith("# Comparison")
    assert "| ubuntu-latest-x64 | Test CPU 9000 |" in md
    assert "### Decode tok/s" in md
    assert "| `small-1b` | llama.cpp | 42.0 | 63.0 | 1.50x |" in md
    assert "ubuntu-24.04-arm64 / ubuntu-latest-x64" in md


def test_compare_finds_runs_below_a_parent(tmp_path):
    make_run(tmp_path, "one")
    make_run(tmp_path, "two")
    assert len(find_runs([tmp_path])) == 2
    with pytest.raises(FileNotFoundError):
        find_runs([tmp_path / "missing"])


def test_cli_report_and_compare(tmp_path, capsys):
    a = make_run(tmp_path, "a")
    b = make_run(tmp_path, "b")
    assert main(["report", str(a), "--no-chart"]) == 0
    assert (a / "report.md").is_file()
    out = tmp_path / "cmp.md"
    assert main(["compare", str(a), str(b), "-o", str(out)]) == 0
    assert "| `big-3b` |" in out.read_text()
    assert main(["compare", str(tmp_path / "nothing")]) == 2
    assert "no run.json" in capsys.readouterr().err


def test_report_names_an_experiment_flag(tmp_path):
    run_dir = make_run(tmp_path, "r")
    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text())
    assert "Experiment" not in write_report(run_dir, chart=False)["report"].read_text()
    meta["settings"]["llamacpp_extra"] = ["--load-mode", "none"]
    meta_path.write_text(json.dumps(meta))
    text = write_report(run_dir, chart=False)["report"].read_text()
    assert "**Experiment:** llama-server also ran with `--load-mode none`" in text


def make_cache_run(root: Path, label: str, scale: float = 1.0) -> Path:
    """A prompt-cache test run: llama.cpp off and on, Ollama on only, one model."""
    run_dir = make_run(root, label)
    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text())
    meta["settings"]["prompt_cache_test"] = True
    meta_path.write_text(json.dumps(meta))
    rows = []
    for rt, modes in (("ollama", ("on",)), ("llamacpp", ("off", "on"))):
        rows.append(record(rt, "small-1b", "short", 0, decode=40, ttft=9, warmup=True))
        for rep in range(5):
            for mode in modes:
                for prompt in ("prefix-first", "prefix-repeat"):
                    hit = mode == "on" and prompt == "prefix-repeat"
                    r = record(
                        rt,
                        "small-1b",
                        prompt,
                        rep,
                        decode=40.0,
                        ttft=scale * ((0.5 + rep * 0.01) if hit else (8.0 + rep * 0.1)),
                    )
                    r["prompt_cache"] = mode
                    r["prompt_tokens"] = 1530
                    r["prompt_tokens_cached"] = 1470 if hit else (0 if mode == "off" else 1)
                    rows.append(r)
    (run_dir / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run_dir


def test_cells_are_split_by_prompt_cache_mode(tmp_path):
    run = load_run(make_cache_run(tmp_path, "c"))
    cells = summarize_cells(run)
    assert [(c.runtime, c.prompt, c.prompt_cache) for c in cells] == [
        ("ollama", "prefix-first", "on"),
        ("ollama", "prefix-repeat", "on"),
        ("llamacpp", "prefix-first", "off"),
        ("llamacpp", "prefix-first", "on"),
        ("llamacpp", "prefix-repeat", "off"),
        ("llamacpp", "prefix-repeat", "on"),
    ]
    # Rows written before the field existed count as "default".
    old = load_run(make_run(tmp_path, "old"))
    assert {c.prompt_cache for c in summarize_cells(old)} == {"default"}


def test_report_shows_prompt_cache_off_and_on_side_by_side(tmp_path):
    paths = write_report(make_cache_run(tmp_path, "c"))
    assert "chart" not in paths
    md = paths["report"].read_text()
    assert "**Experiment:** prompt cache off vs on." in md
    assert "## Prompt cache off vs on: time to first token" in md
    assert (
        "| Model | Runtime | Prompt tokens | First, off | First, on | Repeat, off | Repeat, on "
        "| Repeat off / on | Cached tokens, repeat on |"
    ) in md
    assert (
        "| `small-1b` | llama.cpp | 1,530 | 8.20 [0.20] | 8.20 [0.20] | 8.20 [0.20] "
        "| 0.520 [0.020] | 15.8x | 1,470 |"
    ) in md
    assert "| `small-1b` | Ollama | 1,530 | - | 8.20 [0.20] | - | 0.520 [0.020] | - | 1,470 |" in md
    assert "Ollama has no prompt-cache switch" in md
    # The detail tables gain a prompt-cache and a cached-tokens column.
    assert "## Shared prefix, repeat (same prefix, new ending)" in md
    assert "| Model | Runtime | Prompt cache | Prompt tokens | Cached tokens | TTFT (s) |" in md
    assert "| `small-1b` | llama.cpp | off | 1,530 | 0 | 8.20 [0.20] |" in md
    assert "- **Prompt cache off:** no request reused a cached token." in md
    assert "- **Shared prefix, first requests:** reused at most 1 cached token(s)" in md
    assert "- **Prompt cache:** no cell reused" not in md  # that check is for normal runs
    with paths["summary"].open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0])[:5] == ["label", "runtime", "model", "prompt", "prompt_cache"]
    assert [(r["runtime"], r["prompt"], r["prompt_cache"]) for r in rows][2:4] == [
        ("llamacpp", "prefix-first", "off"),
        ("llamacpp", "prefix-first", "on"),
    ]


def test_report_warns_when_the_cache_did_not_behave(tmp_path):
    run_dir = make_cache_run(tmp_path, "c")
    md = write_report(run_dir, chart=False)["report"].read_text()
    assert "so every group started cold." in md
    raw = run_dir / "raw.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    for r in rows:
        if r.get("prompt_cache") == "off" and r["prompt"] == "prefix-repeat":
            r["prompt_tokens_cached"] = 1470
        if r.get("prompt_cache") == "on" and r["prompt"] == "prefix-first" and r["rep"] == 3:
            r["prompt_tokens_cached"] = 400
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    md = write_report(run_dir, chart=False)["report"].read_text()
    assert "a request still reused up to 1470 cached tokens" in md
    assert "reused at most 400 cached token(s), so some groups found part of their prefix" in md


def test_normal_report_has_no_prompt_cache_column(tmp_path):
    md = write_report(make_run(tmp_path, "n"), chart=False)["report"].read_text()
    assert "Prompt cache off vs on" not in md
    assert "| Prompt cache |" not in md
    assert "Shared prefix" not in md


def test_compare_labels_rows_with_their_prompt_cache_mode(tmp_path):
    a = make_cache_run(tmp_path, "ubuntu-latest-x64")
    b = make_cache_run(tmp_path, "ubuntu-24.04-arm64", scale=2.0)
    md = compare([a, b])
    assert "2 reps" not in md and "5 reps, 4 threads, prompt-cache test" in md
    assert "## Shared prefix, repeat (same prefix, new ending)" in md
    assert "| `small-1b` | llama.cpp, cache off | 8.20 | 16.4 | 2.00x |" in md
    assert "| `small-1b` | llama.cpp, cache on | 0.520 | 1.04 | 2.00x |" in md
    assert "| `small-1b` | Ollama, cache on | 0.520 | 1.04 | 2.00x |" in md
    # Normal runs keep plain runtime names.
    assert "cache" not in compare([make_run(tmp_path, "p"), make_run(tmp_path, "q")])
