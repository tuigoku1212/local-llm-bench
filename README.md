# local-llm-bench

**On a 4-core machine with no GPU, should I serve a small model with Ollama or with llama.cpp's `llama-server`, and what will it feel like to use?**

"Feel" comes down to three numbers: how long until the first word appears, how fast text streams after that, and how much memory the server takes. This repository measures those numbers for both runtimes. It serves the same quantised models with the same prompts and settings on the same machine, and the whole run is in a workflow you can repeat.

One fact changes the question. Ollama (v0.40.19, the version pinned here) runs llama.cpp's own `llama-server` as a child process. So this is not "Go engine vs C++ engine". It asks what the Ollama layer adds or takes away compared with running the engine directly.

## Results

<!-- RESULTS:START. This section is filled from the `bench` workflow's artifacts. Do not type numbers here by hand. -->

> **Not run yet.** This section is filled in from the `bench` workflow: one `report.md` per runner, merged by `llmbench compare`. Until a run has been published here, there are no numbers. Nothing in this README is an estimate of the results.

Each runner's report will hold:

- one table each for the ~50-token and the ~1,500-token prompt;
- a median [IQR] chart of decode speed and time to first token;
- a list of the checks that ran (output length, prompt-cache reuse, file digests, greedy-output agreement).

<!-- RESULTS:END -->

## What is measured

Every request streams. The client times the request from the moment it is sent. The servers' own counters supply the token counts and the compute durations.

| Metric | How | Ollama (`/api/generate`, NDJSON) | llama.cpp (`/completion`, SSE) |
|:---|:---|:---|:---|
| **TTFT** | client: request sent → first non-empty text chunk | n/a (client) | n/a (client) |
| **Prompt tok/s** | (prompt tokens − cached) ÷ prompt time | `prompt_eval_count`, `prompt_eval_cached_count`, `prompt_eval_duration` (ns) | `timings.prompt_n`, `timings.cache_n`, `timings.prompt_ms` |
| **Decode tok/s** | generated tokens ÷ generation time | `eval_count`, `eval_duration` (ns) | `timings.predicted_n`, `timings.predicted_ms` |
| **End-to-end** | client: request sent → stream closed | n/a (client) | n/a (client) |
| **Peak RSS** | psutil samples the server's whole process tree every 50 ms | `ollama serve` + its `llama-server` child | `llama-server` |

The field names were checked against each project's docs and source at the pinned versions. Each adapter cites the exact files:

- **Ollama v0.40.19:** `docs/api.md`, `docs/api/usage.mdx`, `api/types.go`, `llm/llama_server.go`. See [`runtimes/ollama.py`](src/llmbench/runtimes/ollama.py).
- **llama.cpp b12948:** `tools/server/README.md`, `tools/server/server-common.cpp`, `tools/server/server-context.cpp`. See [`runtimes/llamacpp.py`](src/llmbench/runtimes/llamacpp.py).

A client-side decode rate, (tokens − 1) ÷ (last chunk − first chunk), is also kept in `raw.jsonl` as a cross-check.

## The models

The models range from 0.5B to 4B parameters, all Q4_K_M. Every artefact is pinned in [`models.toml`](models.toml), verified 2026-12-03:

- the Ollama tag and its blob digest;
- the Hugging Face repo at a fixed commit, with file name, sha256 and size.

The short Ollama tags are avoided on purpose: `llama3.2:1b` and `smollm2:1.7b` resolve to Q8_0.

| Model | Set | Ollama tag | GGUF (Hugging Face repo / file) | MiB |
|:---|:---|:---|:---|---:|
| Qwen2.5 0.5B Instruct | ci | `qwen2.5:0.5b-instruct-q4_K_M` | [`bartowski/Qwen2.5-0.5B-Instruct-GGUF`](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF) / `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | 379 |
| Llama 3.2 1B Instruct | ci | `llama3.2:1b-instruct-q4_K_M` | [`bartowski/Llama-3.2-1B-Instruct-GGUF`](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) / `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 770 |
| Gemma 3 1B IT | ci | `gemma3:1b-it-q4_K_M` | [`ggml-org/gemma-3-1b-it-GGUF`](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) / `gemma-3-1b-it-Q4_K_M.gguf` | 769 |
| Qwen2.5 1.5B Instruct | ci | `qwen2.5:1.5b-instruct-q4_K_M` | [`bartowski/Qwen2.5-1.5B-Instruct-GGUF`](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) / `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | 940 |
| SmolLM2 1.7B Instruct | ci | `smollm2:1.7b-instruct-q4_K_M` | [`HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF) / `smollm2-1.7b-instruct-q4_k_m.gguf` | 1,007 |
| Llama 3.2 3B Instruct | ci | `llama3.2:3b-instruct-q4_K_M` | [`bartowski/Llama-3.2-3B-Instruct-GGUF`](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 1,926 |
| Qwen2.5 3B Instruct | extended | `qwen2.5:3b-instruct-q4_K_M` | [`bartowski/Qwen2.5-3B-Instruct-GGUF`](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF) / `Qwen2.5-3B-Instruct-Q4_K_M.gguf` | 1,840 |
| Phi-4-mini Instruct | extended | `phi4-mini:3.8b-q4_K_M` | [`bartowski/microsoft_Phi-4-mini-instruct-GGUF`](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF) / `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` | 2,376 |
| Gemma 3 4B IT | extended | `gemma3:4b-it-q4_K_M` | [`ggml-org/gemma-3-4b-it-GGUF`](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) / `gemma-3-4b-it-Q4_K_M.gguf` | 2,374 |

"Q4_K_M" names a recipe, not one exact file. Converters mix tensor types differently, so each GGUF was picked to match the size of Ollama's blob:

- **Within a few hundred bytes (metadata only):** all but one model.
- **The gemma3-4b exception:** 0.37% smaller.
- **Avoided:** the official Qwen GGUFs, which are 12–23% larger.
- **Control:** SmolLM2 is byte-identical on both sides (same sha256).

`llmbench models` prints the full pins.

## How a run goes

1. **A fresh server for every (runtime, model) pair.** It runs on a random local port and is stopped afterwards, so no state carries over. The runtime that goes first alternates from model to model.
2. **One warm-up request, discarded.** It is the short prompt; model loading happens here.
3. **N measured repetitions** (default 5), interleaving the short and long prompts. Each request is *raw* text completion: no chat template, temperature 0, fixed seed, at most 128 new tokens.
4. **A nonce word starts every prompt**, with a different first letter each time (`Amber copy.`, `Birch copy.`, …). Both servers keep a prompt cache, and Ollama always enables it. The nonce stops a repeat from reusing the previous prompt. The few tokens that are still reused (typically just BOS) are counted and subtracted.
5. **Writes as it goes:** everything goes to `raw.jsonl` and `run.json`. A crash mid-run therefore leaves usable data, and `llmbench report` rebuilds the tables from it.

**Same settings on both sides:**

| Setting | Ollama | llama-server |
|:---|:---|:---|
| threads = vCPUs | `options.num_thread` | `--threads` |
| context 4096 | `options.num_ctx`, `OLLAMA_CONTEXT_LENGTH` | `--ctx-size` |
| batch 512 | `options.num_batch` | `--batch-size`, `--ubatch-size` |
| one slot | `OLLAMA_NUM_PARALLEL=1` | `--parallel 1` |
| flash attention on | `OLLAMA_FLASH_ATTENTION=1` | `--flash-attn on` |

**How the 128-token length is held:**

- **llama.cpp:** `n_predict: 128` with `ignore_eos: true` forces exactly 128 tokens.
- **Ollama:** it has no `ignore_eos`, so `num_predict: 128` is only a cap. The prompts end mid-list (`Step 1:` and `1.`) to make an early stop unlikely, and the report flags any run that stops early. Decode tok/s stays valid for such a run; its end-to-end time does not.
- **MLX-LM** (Mac only): `max_tokens: 128` is also just a cap.

**Recorded in `run.json`:**

- the CPU model and ISA flags, core counts, memory, OS and kernel;
- the runner image version (in CI);
- `ollama --version` and the version of its bundled `llama-server`;
- `llama-server --version` and `/props`;
- every server's argv and environment overrides;
- the model digests seen by each runtime;
- the prompt hashes, the `models.toml` hash and the UTC timestamps.

Home-directory paths are written as `~`, and no hostname is stored.

## Caveats

- **Shared CI hardware is noisy.** The runners are VMs on shared hosts. The tables report median [IQR] for that reason. A wide IQR means "don't read much into this cell". Compare runtimes within one run, not across runs.
- **Two different llama.cpp builds.** Ollama v0.40.19 bundles llama.cpp **b12734**, while the standalone server is **b12948**. Part of any gap may come from the 200-odd upstream commits between them rather than from Ollama itself. Both versions are printed at the top of every report.
- **Threads = vCPUs.** On the x64 runner, 4 vCPUs are 2 cores with SMT. The benchmark uses all 4 threads because that is what a user would set, even where fewer threads might run faster.
- **RSS is the process-tree sum.** Pages shared between Ollama's parent and child are counted twice. The weights are memory-mapped, so they count once touched. Gemma 3 4B on Ollama also loads an 851 MB vision projector the text prompts never use. On macOS, Metal allocations may not fully show up in RSS, so treat Mac memory figures as indicative only.
- **Greedy outputs are compared, not required to match.** The report shows whether Ollama and llama.cpp produced the same text for the same input. Different builds and kernels can legitimately diverge after a few tokens.
- **MLX-LM rows are not like-for-like.** MLX-LM serves 4-bit affine quantisations, not Q4_K_M. Its server reports no timings, so its rows use client timestamps and are marked †.

## Run it on GitHub Actions

Go to **Actions → bench → Run workflow** and set:

- `models`: `ci` by default; also `extended`, `all`, or comma-separated ids;
- `reps`: 5 by default;
- `runtimes`.

The workflow does the following:

- **Matrix:** runs on `ubuntu-latest` (x64) and `ubuntu-24.04-arm` (arm64), 4 vCPUs each, CPU only. If your repository can't use the arm runner, delete that matrix entry.
- **Installs:**
  - Ollama **v0.40.19** from its release tarball;
  - llama.cpp **b12948** from its `bin-ubuntu-<arch>` release asset.

  Each download is checked against a sha256 pinned in the workflow before it is extracted.
- **Model files:**
  - GGUFs download from `https://huggingface.co/<repo>/resolve/<commit>/<file>`, are checked against `models.toml`, and are cached with `actions/cache`.
  - Ollama's own copies are pulled fresh each run, because the two stores together exceed the 10 GB cache limit.
- **Outputs:**
  - each runner uploads `results-<runner>` and writes its report to the job summary;
  - a final job merges the runners with `llmbench compare`.

**Run time.** A runner should take roughly 35–55 minutes for the `ci` set at 5 reps, with setup and downloads under 10 of those. This is an estimate, not yet measured, and arm64 is expected to be faster. The `extended` set about doubles the benchmark time, so run it with `reps=3` or on its own. The job stops itself at 110 minutes and still uploads whatever it measured.

## Run it on your Mac

```sh
brew install ollama llama.cpp uv
make bench-mac                      # ci set, 5 reps; or: MODELS=qwen2.5-0.5b REPS=3 make bench-mac
WITH_MLX=1 make bench-mac           # Apple Silicon: add MLX-LM as a third runtime
```

[`scripts/bench-mac.sh`](scripts/bench-mac.sh) does the following:

- checks for the Homebrew binaries; it installs them only if you set `INSTALL_DEPS=1`;
- warns if the Ollama app is running or the Mac is on battery;
- keeps the machine awake with `caffeinate`;
- writes to `results/mac-<chip>/<timestamp>/`.

Two things differ from the CI runs:

- **Metal, not CPU:** on macOS both servers keep their default of offloading every layer to the GPU through Metal. A Mac run therefore answers the same question for the GPU path.
- **Disk:** the `ci` set needs about 6 GB per runtime.

## Run it anywhere else

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are needed, plus `ollama` and `llama-server` on `PATH`:

```sh
uv sync --extra charts
uv run llmbench models --select ci                   # what will be measured
uv run llmbench fetch  --select ci                   # GGUFs into models/gguf/, `ollama pull` for each tag
uv run llmbench run    --select ci --reps 5          # → results/<os>-<arch>/<UTC timestamp>/
uv run llmbench report  results/linux-x86_64/20261203T120000Z
uv run llmbench compare results/ -o comparison.md    # every run below results/, side by side
```

`run` also takes `--runtime ollama|llamacpp|mlx|all`, `--threads`, `--ctx`, `--batch`, `--flash-attn on|off`, `--warmup`, `--n-predict`, `--label` and `--out`. It exits non-zero if any requested runtime or pair failed.

Each run folder contains:

| File | What it holds |
|:---|:---|
| `run.json` | settings, system, versions, digests, per-pair status |
| `raw.jsonl` | one line per request, warm-ups included (flagged) |
| `summary.csv` | median and IQR of every metric, plus error and short-output counts, per model × runtime × prompt |
| `report.md` | the tables, the chart and the checks |
| `chart.png` | decode speed (short prompt) and TTFT (long prompt), median with IQR whiskers |
| `logs/` | each server's own log |

## Development

```sh
make check      # ruff check, ruff format --check, pytest
```

The tests are offline and run in a few seconds. They cover:

- stream and metrics parsing against recorded payloads from both servers;
- the median/IQR arithmetic;
- the RSS sampler with fake processes;
- report and comparison rendering;
- `models.toml` validation.

An end-to-end test drives the real runner, server management and report against a fake `ollama` and a fake `llama-server` running as real subprocesses. CI repeats all of this on Python 3.11, 3.12 and 3.13.

To add a model, add an entry to `models.toml` with the explicit Q4_K_M tag and a GGUF pinned to a commit. The tests check that the GGUF's size tracks Ollama's blob.

## License

MIT, see [LICENSE](LICENSE). Model weights are not part of this repository. Each model has its own license, recorded in `models.toml`.
