# Shortcuts around uv and the llmbench CLI. `make help` lists them.
#
# Override on the command line, e.g. `make bench MODELS=qwen2.5-0.5b REPS=3`.
MODELS   ?= ci
REPS     ?= 5
RUNTIMES ?= ollama,llamacpp
# Newest run folder, for `make report`; any run folder works: `make report RUN=results/x/y`.
RUN      ?= $(firstword $(filter-out results/_fetch/%,$(shell ls -td results/*/*/ 2>/dev/null)))
RUNS     ?= results

.DEFAULT_GOAL := help
.PHONY: help install lint format test check models fetch bench bench-mac report compare

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## create .venv from uv.lock (with the chart extra)
	uv sync --locked --extra charts

lint: ## ruff check + format check
	uv run ruff check .
	uv run ruff format --check .

format: ## apply ruff formatting and safe fixes
	uv run ruff format .
	uv run ruff check --fix .

test: ## offline test suite (no model files or servers needed)
	uv run pytest -q

check: lint test ## lint + tests, as CI runs them

models: ## show the selected models and their pinned files
	uv run llmbench models --select "$(MODELS)"

fetch: ## download GGUFs and pull Ollama tags for MODELS
	uv run llmbench fetch --select "$(MODELS)" --runtime "$(RUNTIMES)"

bench: ## run the benchmark (Linux or macOS) with MODELS, REPS, RUNTIMES
	uv run llmbench run --select "$(MODELS)" --runtime "$(RUNTIMES)" --reps "$(REPS)"

bench-mac: ## macOS: Homebrew Ollama + llama.cpp (WITH_MLX=1 adds MLX-LM)
	MODELS="$(MODELS)" REPS="$(REPS)" scripts/bench-mac.sh

report: ## rebuild summary.csv, report.md and chart.png for RUN (default: newest)
	@test -n "$(RUN)" || { echo "no run found under results/; set RUN=..."; exit 1; }
	uv run llmbench report "$(RUN)"

compare: ## merge every run under RUNS into results/comparison.md
	uv run llmbench compare $(RUNS) -o results/comparison.md
