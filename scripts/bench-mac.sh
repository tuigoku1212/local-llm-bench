#!/usr/bin/env bash
# Run the benchmark on a Mac with Homebrew's Ollama and llama.cpp (and MLX-LM, optionally).
#
#   scripts/bench-mac.sh                       # ci model set, 5 reps, Ollama + llama.cpp
#   MODELS=qwen2.5-0.5b REPS=3 scripts/bench-mac.sh
#   WITH_MLX=1 scripts/bench-mac.sh            # Apple Silicon: add MLX-LM as a third runtime
#   INSTALL_DEPS=1 scripts/bench-mac.sh        # let the script run `brew install` for you
#
# Environment: MODELS (default ci), REPS (5), THREADS (auto), LABEL (mac-<chip>),
#              WITH_MLX (0), INSTALL_DEPS (0), SKIP_FETCH (0).
#
# Both servers keep their macOS defaults, which offload every layer to the GPU via Metal, so a
# Mac run measures the GPU path while the GitHub Actions runs measure the CPU path.
set -euo pipefail

cd "$(dirname "$0")/.."

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "this script is for macOS; on Linux use 'make bench'"

MODELS="${MODELS:-ci}"
REPS="${REPS:-5}"
THREADS="${THREADS:-auto}"
WITH_MLX="${WITH_MLX:-0}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
SKIP_FETCH="${SKIP_FETCH:-0}"

arch="$(uname -m)"
chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "$arch")"
LABEL="${LABEL:-mac-$(printf '%s' "$chip" | tr '[:upper:] ' '[:lower:]-')}"

# --- tools --------------------------------------------------------------------------------
command -v brew >/dev/null || die "Homebrew not found (https://brew.sh)"

missing=()
command -v ollama >/dev/null || missing+=(ollama)
command -v llama-server >/dev/null || missing+=(llama.cpp)
command -v uv >/dev/null || missing+=(uv)
if [ "${#missing[@]}" -gt 0 ]; then
  if [ "$INSTALL_DEPS" = "1" ]; then
    say "brew install ${missing[*]}"
    brew install "${missing[@]}"
  else
    die "missing: ${missing[*]}. Install with: brew install ${missing[*]}  (or rerun with INSTALL_DEPS=1)"
  fi
fi

say "Versions"
ollama --version 2>&1 | tail -n 1 || true
llama-server --version 2>&1 | grep -E '^version' || true
echo "chip: $chip ($arch), macOS $(sw_vers -productVersion)"

# --- conditions that skew results -----------------------------------------------------------
# The benchmark starts its own `ollama serve` on a free port, so a running Ollama app does not
# clash, but it competes for memory and the GPU if it has a model loaded.
if pgrep -x ollama >/dev/null || pgrep -f 'Ollama.app' >/dev/null; then
  echo "warning: another Ollama is running; quit the Ollama app for cleaner numbers."
fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "warning: on battery power; plug in to avoid power-saving clocks."
fi

# --- runtimes -------------------------------------------------------------------------------
runtimes="ollama,llamacpp"
extras=(--extra charts)
if [ "$WITH_MLX" = "1" ]; then
  [ "$arch" = "arm64" ] || die "MLX-LM needs Apple Silicon (this Mac is $arch)"
  runtimes="ollama,llamacpp,mlx"
  extras+=(--extra mlx)
fi

say "uv sync ${extras[*]}"
uv sync --locked "${extras[@]}"

uv run --no-sync llmbench models --select "$MODELS"

if [ "$SKIP_FETCH" != "1" ]; then
  say "Fetching models (GGUF ~0.4-2 GB each, the same again for Ollama, and for MLX if enabled)"
  uv run --no-sync llmbench fetch --select "$MODELS" --runtime "$runtimes"
fi

# caffeinate -i keeps the Mac from idling to sleep during a long run.
say "Benchmark ($runtimes, models=$MODELS, reps=$REPS, threads=$THREADS)"
out="results/$LABEL/$(date -u +%Y%m%dT%H%M%SZ)"
status=0
caffeinate -i uv run --no-sync llmbench run \
  --select "$MODELS" --runtime "$runtimes" --reps "$REPS" --threads "$THREADS" \
  --label "$LABEL" --out "$out" || status=$?

say "Report: $out/report.md"
exit "$status"
