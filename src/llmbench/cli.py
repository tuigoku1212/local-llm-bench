"""Command line: ``llmbench models | fetch | run | report | compare``."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from llmbench import __version__
from llmbench.config import ConfigError, load_models
from llmbench.prompts import load_prompts
from llmbench.runtimes import (
    LlamaCppRuntime,
    MlxRuntime,
    OllamaRuntime,
    Runtime,
    parse_runtime_list,
)
from llmbench.settings import FLASH_ATTN_CHOICES, ORDER_CHOICES, BenchSettings, default_threads
from llmbench.sysinfo import default_label


def _log(msg: str) -> None:
    print(msg, flush=True)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def _threads(value: str) -> int:
    return default_threads() if value == "auto" else _positive_int(value)


def build_runtimes(names: list[str], args: argparse.Namespace) -> list[Runtime]:
    out: list[Runtime] = []
    for name in names:
        if name == "ollama":
            out.append(OllamaRuntime(binary=args.ollama_bin))
        elif name == "llamacpp":
            out.append(LlamaCppRuntime(binary=args.llama_server_bin, gguf_dir=args.gguf_dir))
        elif name == "mlx":
            out.append(MlxRuntime(python=args.mlx_python))
    return out


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--models",
        type=Path,
        default=Path("models.toml"),
        help="models file (default: models.toml)",
    )
    p.add_argument(
        "--select", default="ci", help="set name, 'all', or comma-separated model ids (default: ci)"
    )


def _add_runtime_args(p: argparse.ArgumentParser, default: str) -> None:
    p.add_argument(
        "--runtime",
        default=default,
        help=f"comma-separated: ollama, llamacpp, mlx, or all (default: {default})",
    )
    p.add_argument(
        "--gguf-dir",
        type=Path,
        default=Path("models/gguf"),
        help="where GGUF files live, one folder per model id (default: models/gguf)",
    )
    p.add_argument("--ollama-bin", default="ollama", help="ollama executable")
    p.add_argument("--llama-server-bin", default="llama-server", help="llama-server executable")
    p.add_argument(
        "--mlx-python", default=sys.executable, help="Python interpreter that has mlx-lm installed"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmbench",
        description="Micro-benchmark local LLM runtimes: TTFT, prompt/decode tok/s, peak RSS.",
    )
    parser.add_argument("--version", action="version", version=f"llmbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("models", help="list the models in the models file")
    _add_model_args(p)
    p.add_argument("--ids", action="store_true", help="print only the selected ids")

    p = sub.add_parser("fetch", help="download GGUFs, pull Ollama tags, fetch MLX snapshots")
    _add_model_args(p)
    _add_runtime_args(p, default="ollama,llamacpp")
    p.add_argument(
        "--log-dir",
        type=Path,
        default=Path("results/_fetch"),
        help="where the temporary Ollama server writes its log",
    )

    p = sub.add_parser("run", help="run the benchmark and write results/<label>/<timestamp>/")
    _add_model_args(p)
    _add_runtime_args(p, default="ollama,llamacpp")
    d = BenchSettings()
    p.add_argument(
        "--reps",
        type=_positive_int,
        default=d.reps,
        help=f"measured repetitions per prompt (default: {d.reps})",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=d.warmup,
        help=f"warm-up requests per runtime x model, excluded (default: {d.warmup})",
    )
    p.add_argument(
        "--n-predict",
        type=_positive_int,
        default=d.n_predict,
        help=f"tokens to generate (default: {d.n_predict})",
    )
    p.add_argument(
        "--threads",
        type=_threads,
        default="auto",
        help="CPU threads for every runtime; 'auto' = CPUs available to this process",
    )
    p.add_argument(
        "--ctx", type=_positive_int, default=d.ctx, help=f"context size (default: {d.ctx})"
    )
    p.add_argument(
        "--batch",
        type=_positive_int,
        default=d.batch,
        help=f"batch and micro-batch size (default: {d.batch})",
    )
    p.add_argument("--flash-attn", choices=FLASH_ATTN_CHOICES, default=d.flash_attn)
    p.add_argument(
        "--order",
        choices=ORDER_CHOICES,
        default=d.order,
        help="runtime order per model (default: alternate)",
    )
    p.add_argument(
        "--label", default=None, help="results folder name for this machine (default: <os>-<arch>)"
    )
    p.add_argument("--out-root", type=Path, default=Path("results"))
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="exact output directory (default: <out-root>/<label>/<UTC timestamp>)",
    )
    p.add_argument(
        "--llamacpp-args",
        default="",
        help="extra llama-server arguments for an experiment, as one string; "
        'write it with "=", e.g. --llamacpp-args="--load-mode none"',
    )
    p.add_argument(
        "--prompt-cache-test",
        action="store_true",
        help="experiment: instead of the short and long prompts, send a ~1,500-token prefix "
        "twice per group (first, then repeat with a new ending), llama-server with cache_prompt "
        "off and on; Ollama has no switch and is measured 'on' only, MLX-LM is skipped",
    )
    p.add_argument("--no-report", action="store_true", help="skip report.md / chart")

    p = sub.add_parser("report", help="(re)build summary.csv, report.md and chart.png")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--no-chart", action="store_true")

    p = sub.add_parser("compare", help="merge several runs into one Markdown table")
    p.add_argument("runs", type=Path, nargs="+", help="run directories (or parents of them)")
    p.add_argument("-o", "--output", type=Path, default=None, help="write to a file")
    return parser


# --------------------------------------------------------------------------------------------


def cmd_models(args: argparse.Namespace) -> int:
    mf = load_models(args.models)
    models = mf.select(args.select)
    if args.ids:
        print(",".join(m.id for m in models))
        return 0
    print(f"{mf.path} (verified {mf.verified}); selection {args.select!r}: {len(models)} model(s)")
    for m in models:
        print(f"\n{m.id}  {m.name}  {m.params_b:g}B  {m.quant}  sets={','.join(m.sets)}")
        if m.ollama:
            print(f"  ollama  {m.ollama.tag}  {m.ollama.model_digest or ''}")
        if m.gguf:
            print(
                f"  gguf    {m.gguf.repo}@{m.gguf.revision[:10]}  {m.gguf.file}  "
                f"{m.gguf.size / 2**20:.0f} MiB"
            )
        if m.mlx:
            print(f"  mlx     {m.mlx.repo}@{(m.mlx.revision or 'main')[:10]}")
        if m.notes:
            print(f"  note    {m.notes}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from llmbench import fetch

    models = load_models(args.models).select(args.select)
    errors: list[str] = []
    for rt in build_runtimes(parse_runtime_list(args.runtime), args):
        _log(f"== {rt.display}")
        if isinstance(rt, LlamaCppRuntime):
            errors += fetch.fetch_gguf(models, rt, _log)
        elif isinstance(rt, OllamaRuntime):
            errors += fetch.fetch_ollama(models, rt, args.log_dir, _log)
        elif isinstance(rt, MlxRuntime):
            errors += fetch.fetch_mlx(models, rt, _log)
    for e in errors:
        _log(f"! {e}")
    return 1 if errors else 0


def cmd_run(args: argparse.Namespace) -> int:
    from llmbench.report import write_report
    from llmbench.runner import BenchRun, make_run_dir

    mf = load_models(args.models)
    models = mf.select(args.select)
    if not models:
        raise ConfigError(f"selection {args.select!r} matched no models")
    settings = BenchSettings(
        reps=args.reps,
        warmup=args.warmup,
        n_predict=args.n_predict,
        threads=args.threads,
        ctx=args.ctx,
        batch=args.batch,
        flash_attn=args.flash_attn,
        order=args.order,
        llamacpp_extra=tuple(shlex.split(args.llamacpp_args)),
        prompt_cache_test=args.prompt_cache_test,
    ).validate()
    label = args.label or default_label()
    out_dir = args.out or make_run_dir(args.out_root, label)
    run = BenchRun(
        out_dir=out_dir,
        label=label,
        settings=settings,
        prompts=load_prompts(),
        models=models,
        runtimes=build_runtimes(parse_runtime_list(args.runtime), args),
        models_path=args.models,
        argv=["llmbench", *sys.argv[1:]],
        log=_log,
    )
    code = run.execute()
    if not args.no_report:
        paths = write_report(out_dir)
        _log("Wrote " + ", ".join(str(p) for p in paths.values()))
    return code


def cmd_report(args: argparse.Namespace) -> int:
    from llmbench.report import write_report

    paths = write_report(args.run_dir, chart=not args.no_chart)
    _log("Wrote " + ", ".join(str(p) for p in paths.values()))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from llmbench.compare import compare

    text = compare(args.runs)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        _log(f"Wrote {args.output}")
    else:
        print(text)
    return 0


COMMANDS = {
    "models": cmd_models,
    "fetch": cmd_fetch,
    "run": cmd_run,
    "report": cmd_report,
    "compare": cmd_compare,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        print(f"llmbench: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("llmbench: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
