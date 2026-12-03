"""Turn ``raw.jsonl`` + ``run.json`` into ``summary.csv``, ``report.md`` and a chart."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmbench.prompts import PROMPT_NAMES
from llmbench.runtimes import DISPLAY, RUNTIME_NAMES
from llmbench.stats import Summary, median, summarize

MIB = 2**20
PROMPT_TITLES = {"short": "Short prompt (~50 tokens)", "long": "Long prompt (~1,500 tokens)"}


@dataclass
class Run:
    path: Path
    meta: dict[str, Any]
    records: list[dict[str, Any]]

    @property
    def label(self) -> str:
        return str(self.meta.get("label") or self.path.parent.name)

    @property
    def settings(self) -> dict[str, Any]:
        return self.meta.get("settings", {})

    def model_order(self) -> list[str]:
        ids = [m["id"] for m in self.meta.get("models", [])]
        for r in self.records:
            if r["model"] not in ids:
                ids.append(r["model"])
        return ids

    def model_spec(self, model_id: str) -> dict[str, Any]:
        for m in self.meta.get("models", []):
            if m["id"] == model_id:
                return m
        return {}

    def pair(self, runtime: str, model: str) -> dict[str, Any] | None:
        for p in self.meta.get("pairs", []):
            if p["runtime"] == runtime and p["model"] == model:
                return p
        return None


def load_run(run_dir: Path | str) -> Run:
    run_dir = Path(run_dir)
    meta_path = run_dir / "run.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found (is this a results directory?)")
    meta = json.loads(meta_path.read_text("utf-8"))
    records = []
    raw = run_dir / "raw.jsonl"
    if raw.is_file():
        for n, line in enumerate(raw.read_text("utf-8").splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{raw}:{n}: invalid JSON") from exc
    return Run(path=run_dir, meta=meta, records=records)


# --------------------------------------------------------------------------------------------
# Summaries


@dataclass
class Cell:
    runtime: str
    model: str
    prompt: str
    n: int
    n_errors: int
    n_short: int
    min_gen_tokens: int | None
    prompt_tokens: float | None
    cached_tokens: float | None
    gen_tokens: float | None
    ttft: Summary | None
    prompt_tps: Summary | None
    decode_tps: Summary | None
    client_decode_tps: Summary | None
    e2e: Summary | None
    peak_rss_bytes: int | None
    metrics_source: str

    @property
    def peak_rss_mib(self) -> float | None:
        return None if self.peak_rss_bytes is None else self.peak_rss_bytes / MIB


def _median_or_none(values: Iterable[Any]) -> float | None:
    vals = [v for v in values if v is not None]
    return median(vals) if vals else None


def summarize_cells(run: Run) -> list[Cell]:
    n_predict = run.settings.get("n_predict")
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in run.records:
        if r.get("warmup"):
            continue
        groups.setdefault((r["runtime"], r["model"], r["prompt"]), []).append(r)

    def sort_key(key: tuple[str, str, str]) -> tuple[int, int, int]:
        rt, model, prompt = key
        order = run.model_order()
        return (
            order.index(model) if model in order else len(order),
            RUNTIME_NAMES.index(rt) if rt in RUNTIME_NAMES else len(RUNTIME_NAMES),
            PROMPT_NAMES.index(prompt) if prompt in PROMPT_NAMES else len(PROMPT_NAMES),
        )

    cells = []
    for key in sorted(groups, key=sort_key):
        rows = groups[key]
        ok = [r for r in rows if not r.get("error")]
        gens = [r.get("gen_tokens") for r in ok if r.get("gen_tokens") is not None]
        short = [g for g in gens if n_predict is not None and g < n_predict]
        peaks = [r["peak_rss_bytes"] for r in ok if r.get("peak_rss_bytes")]
        cells.append(
            Cell(
                runtime=key[0],
                model=key[1],
                prompt=key[2],
                n=len(ok),
                n_errors=len(rows) - len(ok),
                n_short=len(short),
                min_gen_tokens=min(gens) if gens else None,
                prompt_tokens=_median_or_none(r.get("prompt_tokens") for r in ok),
                cached_tokens=_median_or_none(r.get("prompt_tokens_cached") for r in ok),
                gen_tokens=_median_or_none(gens),
                ttft=summarize(r.get("ttft_s") for r in ok),
                prompt_tps=summarize(r.get("prompt_tps") for r in ok),
                decode_tps=summarize(r.get("decode_tps") for r in ok),
                client_decode_tps=summarize(r.get("client_decode_tps") for r in ok),
                e2e=summarize(r.get("e2e_s") for r in ok),
                peak_rss_bytes=max(peaks) if peaks else None,
                metrics_source=(ok[0].get("metrics_source") if ok else "") or "",
            )
        )
    return cells


CSV_FIELDS = [
    "label",
    "runtime",
    "model",
    "prompt",
    "n",
    "n_errors",
    "n_short_outputs",
    "prompt_tokens",
    "cached_tokens",
    "gen_tokens",
    "ttft_s_median",
    "ttft_s_iqr",
    "prompt_tps_median",
    "prompt_tps_iqr",
    "decode_tps_median",
    "decode_tps_iqr",
    "client_decode_tps_median",
    "e2e_s_median",
    "e2e_s_iqr",
    "peak_rss_mib",
    "metrics_source",
]


def _med(s: Summary | None) -> float | None:
    return None if s is None else round(s.median, 6)


def _iqr(s: Summary | None) -> float | None:
    return None if s is None else round(s.iqr, 6)


def write_summary_csv(run: Run, cells: list[Cell], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for c in cells:
            w.writerow(
                {
                    "label": run.label,
                    "runtime": c.runtime,
                    "model": c.model,
                    "prompt": c.prompt,
                    "n": c.n,
                    "n_errors": c.n_errors,
                    "n_short_outputs": c.n_short,
                    "prompt_tokens": c.prompt_tokens,
                    "cached_tokens": c.cached_tokens,
                    "gen_tokens": c.gen_tokens,
                    "ttft_s_median": _med(c.ttft),
                    "ttft_s_iqr": _iqr(c.ttft),
                    "prompt_tps_median": _med(c.prompt_tps),
                    "prompt_tps_iqr": _iqr(c.prompt_tps),
                    "decode_tps_median": _med(c.decode_tps),
                    "decode_tps_iqr": _iqr(c.decode_tps),
                    "client_decode_tps_median": _med(c.client_decode_tps),
                    "e2e_s_median": _med(c.e2e),
                    "e2e_s_iqr": _iqr(c.e2e),
                    "peak_rss_mib": None if c.peak_rss_mib is None else round(c.peak_rss_mib, 1),
                    "metrics_source": c.metrics_source,
                }
            )


# --------------------------------------------------------------------------------------------
# Formatting


def decimals_for(x: float) -> int:
    ax = abs(x)
    if ax >= 100:
        return 0
    if ax >= 10:
        return 1
    if ax >= 1:
        return 2
    return 3


def fmt_num(x: float | None, digits: int | None = None) -> str:
    if x is None:
        return "-"
    d = decimals_for(x) if digits is None else digits
    return f"{x:,.{d}f}"


def fmt_summary(s: Summary | None) -> str:
    """``median [IQR]`` with the IQR printed at the median's precision."""
    if s is None:
        return "-"
    d = decimals_for(s.median)
    return f"{s.median:,.{d}f} [{s.iqr:,.{d}f}]"


def _md_table(header: list[str], rows: list[list[str]], align: str) -> str:
    out = ["| " + " | ".join(header) + " |"]
    out.append("|" + "|".join(":---" if a == "l" else "---:" for a in align) + "|")
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(out)


def runtime_versions(run: Run) -> dict[str, str]:
    """One human-readable version string per runtime, from preflight and the first pair."""
    out: dict[str, str] = {}
    for name, info in run.meta.get("runtimes", {}).items():
        if not info.get("available"):
            out[name] = f"unavailable ({info.get('reason', '?')})"
            continue
        described = next(
            (
                p.get("describe")
                for p in run.meta.get("pairs", [])
                if p["runtime"] == name and p.get("describe")
            ),
            {},
        )
        if name == "ollama":
            version = described.get("version") or info.get("client_version") or "?"
            engines = [e.get("version_text", "") for e in described.get("engine", [])]
            engine = next((e for e in engines if e), "")
            text = f"Ollama {version}"
            if engine:
                text += f" (engine: llama-server, `{engine.splitlines()[0]}`)"
            out[name] = text
        elif name == "llamacpp":
            build = described.get("build_info") or info.get("version_text", "?").splitlines()[0]
            out[name] = f"llama-server `{build}`"
        elif name == "mlx":
            out[name] = f"mlx-lm {info.get('mlx_lm', '?')}, mlx {info.get('mlx', '?')}"
        else:
            out[name] = str(info.get("version_text", "?"))
    return out


def _system_line(run: Run) -> str:
    s = run.meta.get("system", {})
    mem = s.get("mem_total_bytes")
    parts = [
        s.get("cpu_model") or "unknown CPU",
        f"{s.get('cpu_logical', '?')} logical CPUs ({s.get('cpu_physical', '?')} cores)",
        f"{mem / 2**30:.0f} GiB RAM" if mem else None,
        f"{s.get('os', '?')} {s.get('os_release', '')}".strip(),
        s.get("machine"),
    ]
    ci = s.get("ci", {})
    if ci.get("ImageOS"):
        parts.append(f"runner image {ci.get('ImageOS')} {ci.get('ImageVersion', '')}".strip())
    return " · ".join(p for p in parts if p)


def _first_diff(a: str, b: str) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _agreement_lines(run: Run) -> list[str]:
    """Greedy decoding of the same input should give the same text on identical weights."""
    lines = []
    by_model: dict[str, dict[str, str]] = {}
    for r in run.records:
        if r.get("warmup") or r.get("error") or r.get("rep") != 0 or r.get("prompt") != "short":
            continue
        by_model.setdefault(r["model"], {})[r["runtime"]] = r.get("text", "")
    for model in run.model_order():
        texts = by_model.get(model, {})
        if "ollama" in texts and "llamacpp" in texts:
            diff = _first_diff(texts["ollama"], texts["llamacpp"])
            verdict = "identical" if diff is None else f"diverge at character {diff}"
            lines.append(f"`{model}`: {verdict}")
    return lines


def render_report(run: Run, cells: list[Cell], chart_name: str | None = None) -> str:
    st = run.settings
    out: list[str] = []
    out.append(f"# Results: {run.label}")
    out.append("")
    out.append(
        f"Started {run.meta.get('started_at', '?')}, finished "
        f"{run.meta.get('finished_at') or '(incomplete)'}. {_system_line(run)}."
    )
    out.append("")
    versions = runtime_versions(run)
    if versions:
        out.append(
            _md_table(
                ["Runtime", "Version"], [[DISPLAY.get(k, k), v] for k, v in versions.items()], "ll"
            )
        )
        out.append("")
    out.append(
        f"Settings: {st.get('n_predict')} generated tokens, temperature {st.get('temperature')}, "
        f"{st.get('threads')} threads, context {st.get('ctx')}, batch {st.get('batch')}, "
        f"flash attention {st.get('flash_attn')}, {st.get('warmup')} warm-up request(s) then "
        f"{st.get('reps')} measured repetitions per prompt, runtime order {st.get('order')}."
    )
    extra = st.get("llamacpp_extra") or []
    if extra:
        out.append("")
        out.append(
            f"**Experiment:** llama-server also ran with `{' '.join(extra)}`; "
            "Ollama ran with its defaults."
        )
    out.append("")
    out.append(
        "Each cell is **median [IQR]** over the measured repetitions. TTFT and end-to-end time "
        "are measured by the client; prompt and decode tok/s come from the server's own "
        "counters, except rows marked † (client timestamps). Peak RSS is the largest sample of "
        "the server process tree during that cell's requests."
    )
    for prompt in PROMPT_NAMES:
        rows = []
        for c in cells:
            if c.prompt != prompt:
                continue
            mark = " †" if c.metrics_source == "client" else ""
            rows.append(
                [
                    f"`{c.model}`",
                    DISPLAY.get(c.runtime, c.runtime) + mark,
                    fmt_num(c.prompt_tokens, 0),
                    fmt_summary(c.ttft),
                    fmt_summary(c.prompt_tps),
                    fmt_summary(c.decode_tps),
                    fmt_summary(c.e2e),
                    fmt_num(c.peak_rss_mib, 0),
                ]
            )
        if not rows:
            continue
        out.append("")
        out.append(f"## {PROMPT_TITLES.get(prompt, prompt)}")
        out.append("")
        out.append(
            _md_table(
                [
                    "Model",
                    "Runtime",
                    "Prompt tokens",
                    "TTFT (s)",
                    "Prompt tok/s",
                    "Decode tok/s",
                    "End-to-end (s)",
                    "Peak RSS (MiB)",
                ],
                rows,
                "llrrrrrr",
            )
        )
    if chart_name:
        out.append("")
        out.append(f"![Decode speed and long-prompt TTFT per model and runtime]({chart_name})")

    out.append("")
    out.append("## Checks")
    out.append("")
    n_predict = st.get("n_predict")
    short = [c for c in cells if c.n_short]
    if short:
        out.append(
            f"- **Output length:** some runs stopped before {n_predict} tokens (EOS; "
            "only llama.cpp can ignore it). Decode tok/s stays valid, end-to-end time "
            "is not comparable for these cells:"
        )
        out.extend(
            f"  - `{c.model}` / {DISPLAY.get(c.runtime, c.runtime)} / {c.prompt}: "
            f"{c.n_short} of {c.n} runs, shortest {c.min_gen_tokens} tokens"
            for c in short
        )
    elif cells:
        out.append(f"- **Output length:** every measured run generated {n_predict} tokens.")
    cached = [c for c in cells if (c.cached_tokens or 0) > 1]
    if cached:
        out.append("- **Prompt cache:** reused more than the BOS token in:")
        out.extend(
            f"  - `{c.model}` / {DISPLAY.get(c.runtime, c.runtime)} / {c.prompt}: "
            f"median {c.cached_tokens:.0f} cached tokens (subtracted before tok/s)"
            for c in cached
        )
    elif cells:
        out.append("- **Prompt cache:** no cell reused more than one cached prompt token.")
    errors = [c for c in cells if c.n_errors]
    failed = [p for p in run.meta.get("pairs", []) if p.get("status") == "failed"]
    skipped = [p for p in run.meta.get("pairs", []) if p.get("status") == "skipped"]
    if errors or failed:
        out.append("- **Errors:**")
        out.extend(
            f"  - `{c.model}` / {DISPLAY.get(c.runtime, c.runtime)} / {c.prompt}: "
            f"{c.n_errors} failed request(s)"
            for c in errors
        )
        out.extend(
            f"  - `{p['model']}` / {DISPLAY.get(p['runtime'], p['runtime'])}: {p.get('error')}"
            for p in failed
        )
    else:
        out.append("- **Errors:** none.")
    if skipped:
        out.append(
            "- **Skipped:** "
            + "; ".join(
                f"`{p['model']}` / {DISPLAY.get(p['runtime'], p['runtime'])} ({p.get('reason')})"
                for p in skipped
            )
        )
    mismatches = []
    for p in run.meta.get("pairs", []):
        d = p.get("describe") or {}
        if (d.get("model") or {}).get("model_digest_match") is False:
            mismatches.append(f"`{p['model']}` Ollama blob {d['model'].get('model_digest')}")
        if d.get("gguf_sha256_match") is False:
            mismatches.append(f"`{p['model']}` GGUF sha256 {d.get('gguf_sha256')}")
    if mismatches:
        out.append("- **File digests differ from models.toml:** " + "; ".join(mismatches))
    else:
        out.append("- **File digests:** every checked file matched models.toml.")
    agreement = _agreement_lines(run)
    if agreement:
        out.append(
            "- **Greedy output, Ollama vs llama.cpp** (short prompt, first measured "
            "repetition; same input text): " + "; ".join(agreement) + "."
        )

    out.append("")
    out.append("## Model files")
    out.append("")
    rows = []
    for model in run.model_order():
        spec = run.model_spec(model)
        ol = spec.get("ollama") or {}
        gg = spec.get("gguf") or {}
        rows.append(
            [
                f"`{model}`",
                f"`{ol['tag']}`" if ol else "-",
                f"`{ol.get('model_digest', '')[7:19]}`" if ol.get("model_digest") else "-",
                f"`{gg['repo']}` / `{gg['file']}`" if gg else "-",
                f"`{gg['sha256'][:12]}`" if gg else "-",
            ]
        )
    out.append(
        _md_table(
            ["Model", "Ollama tag", "Ollama blob sha256", "GGUF (Hugging Face)", "GGUF sha256"],
            rows,
            "lllll",
        )
    )
    out.append("")
    return "\n".join(out)


def write_report(run_dir: Path | str, chart: bool = True) -> dict[str, Path]:
    run = load_run(run_dir)
    cells = summarize_cells(run)
    paths = {"summary": run.path / "summary.csv", "report": run.path / "report.md"}
    write_summary_csv(run, cells, paths["summary"])
    chart_name = None
    if chart and cells:
        from llmbench.chart import render_chart

        chart_path = render_chart(run, cells, run.path / "chart.png")
        if chart_path is not None:
            paths["chart"] = chart_path
            chart_name = chart_path.name
    paths["report"].write_text(render_report(run, cells, chart_name), encoding="utf-8")
    return paths
