# Changelog

## Unreleased

- `--prompt-cache-test`, also the `prompt_cache_test` input of the bench workflow: an experiment
  that sends a ~1,500-token prefix twice, as a first request and as a repeat with a new ending,
  with `llama-server`'s per-request `cache_prompt` off and on. The report puts time to first
  token for both modes side by side. Ollama has no such switch and is measured "on" only;
  MLX-LM is skipped.
- `raw.jsonl` rows and `summary.csv` gain a `prompt_cache` column (`default` in normal runs).
  The report and `llmbench compare` show the mode when a run set one. Normal runs send the
  same requests as before.

## 0.1.0 (2026-12-03)

First release, with the first measured results.

- `llmbench` CLI: `models`, `fetch`, `run`, `report`, `compare`.
- Runtimes: Ollama (`/api/generate`), llama.cpp `llama-server` (`/completion`) and, on a Mac,
  MLX-LM. Every metric comes from the server's own counters where it has them; TTFT and
  end-to-end time from the client; peak RSS from the whole server process tree.
- Nine models from 0.5B to 4B, all Q4_K_M, pinned in `models.toml` by Ollama blob digest and by
  Hugging Face commit and sha256.
- `bench` workflow on `ubuntu-latest` (x64) and `ubuntu-24.04-arm` (arm64), with pinned,
  sha256-checked Ollama and llama.cpp releases. `make bench-mac` for Apple Silicon.
- `--llamacpp-args` for one-off experiments on the standalone server, recorded in `run.json`
  and named in the report.
- Results of the first run in `results/2026-12-03-ci-runners/`; a summary is in the README.
