"""Merge several runs (e.g. the x86-64 and arm64 runners) into one Markdown comparison."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from llmbench.prompts import PROMPT_CACHE_MODES
from llmbench.report import (
    PROMPT_ORDER,
    PROMPT_TITLES,
    Cell,
    Run,
    _md_table,
    fmt_num,
    load_run,
    runtime_label,
    runtime_versions,
    summarize_cells,
)
from llmbench.runtimes import DISPLAY, RUNTIME_NAMES

METRICS: tuple[tuple[str, str, Callable[[Cell], float | None]], ...] = (
    ("decode", "Decode tok/s", lambda c: c.decode_tps.median if c.decode_tps else None),
    ("prompt", "Prompt tok/s", lambda c: c.prompt_tps.median if c.prompt_tps else None),
    ("ttft", "TTFT (s)", lambda c: c.ttft.median if c.ttft else None),
    ("rss", "Peak RSS (MiB)", lambda c: c.peak_rss_mib),
)


def find_runs(paths: list[Path]) -> list[Path]:
    """Accept run directories or parents of them (any directory containing run.json)."""
    found: list[Path] = []
    for p in paths:
        p = Path(p)
        if (p / "run.json").is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(q.parent for q in p.rglob("run.json")))
        else:
            raise FileNotFoundError(f"{p}: no run.json here or below")
    unique = list(dict.fromkeys(found))
    if not unique:
        raise FileNotFoundError("no runs found")
    return unique


def column_names(runs: list[Run]) -> list[str]:
    names = [r.label for r in runs]
    if len(set(names)) != len(names):
        names = [f"{r.label} ({r.path.name})" for r in runs]
    return names


def render_comparison(runs: list[Run]) -> str:
    cols = column_names(runs)
    cells = [
        {(c.runtime, c.model, c.prompt, c.prompt_cache): c for c in summarize_cells(r)}
        for r in runs
    ]
    out = ["# Comparison", ""]
    rows = []
    for name, run in zip(cols, runs, strict=True):
        s = run.meta.get("system", {})
        st = run.settings
        v = runtime_versions(run)
        test = ", prompt-cache test" if st.get("prompt_cache_test") else ""
        rows.append(
            [
                name,
                s.get("cpu_model") or "?",
                f"{s.get('cpu_logical', '?')} / {s.get('cpu_physical', '?')}",
                f"{s.get('os', '?')} {s.get('machine', '')}".strip(),
                "; ".join(f"{DISPLAY.get(k, k)}: {val}" for k, val in v.items()),
                f"{st.get('reps')} reps, {st.get('threads')} threads{test}",
                run.meta.get("started_at", "?"),
            ]
        )
    out.append(
        _md_table(
            ["Run", "CPU", "Logical / cores", "OS", "Runtimes", "Settings", "Started (UTC)"],
            rows,
            "lllllll",
        )
    )
    out.append("")
    out.append(
        "Medians over the measured repetitions of each run. Shared CI runners are noisy; "
        "treat differences under ~10% as unresolved."
    )

    model_order: list[str] = []
    for r in runs:
        for m in r.model_order():
            if m not in model_order:
                model_order.append(m)
    # A row is a runtime x model x prompt-cache mode; the mode shows only when a run chose one
    # (the prompt-cache test), e.g. "llama.cpp, cache off" next to "llama.cpp, cache on".
    keys = sorted(
        {(rt, m, mode) for table in cells for (rt, m, _p, mode) in table},
        key=lambda k: (
            model_order.index(k[1]) if k[1] in model_order else len(model_order),
            RUNTIME_NAMES.index(k[0]) if k[0] in RUNTIME_NAMES else len(RUNTIME_NAMES),
            PROMPT_CACHE_MODES.index(k[2]) if k[2] in PROMPT_CACHE_MODES else 99,
        ),
    )
    ratio = len(runs) == 2
    for prompt in PROMPT_ORDER:
        if not any(p == prompt for table in cells for (_r, _m, p, _c) in table):
            continue
        out.append("")
        out.append(f"## {PROMPT_TITLES.get(prompt, prompt)}")
        for _key, title, get in METRICS:
            header = ["Model", "Runtime", *cols]
            if ratio:
                header.append(f"{cols[1]} / {cols[0]}")
            body = []
            for rt, model, mode in keys:
                vals = []
                for table in cells:
                    c = table.get((rt, model, prompt, mode))
                    vals.append(get(c) if c else None)
                if all(v is None for v in vals):
                    continue
                row = [f"`{model}`", runtime_label(rt, mode), *(fmt_num(v) for v in vals)]
                if ratio:
                    a, b = vals
                    row.append(f"{b / a:.2f}x" if a and b is not None else "-")
                body.append(row)
            if body:
                out.append("")
                out.append(f"### {title}")
                out.append("")
                out.append(_md_table(header, body, "ll" + "r" * (len(header) - 2)))
    out.append("")
    return "\n".join(out)


def compare(paths: list[Path]) -> str:
    return render_comparison([load_run(p) for p in find_runs(paths)])
