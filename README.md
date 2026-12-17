# local-llm-bench

**On a 4-core machine with no GPU, should I serve a small model with Ollama or with llama.cpp's `llama-server`, and what will it feel like to use?**

"Feel" comes down to three numbers: how long until the first word appears, how fast text streams after that, and how much memory the server takes. This repository measures those numbers for both runtimes. It serves the same quantised models with the same prompts and settings on the same machine, and the whole run is in a workflow you can repeat.

One fact changes the question. Ollama (v0.40.19, the version pinned here) runs llama.cpp's own `llama-server` as a child process. So this is not "Go engine vs C++ engine". It asks what the Ollama layer adds or takes away compared with running the engine directly.

## Results

<!-- RESULTS:START. Every number below is copied from a report in results/; each paragraph links to its source. -->

*First run: 3 December 2026, [`results/2026-12-03-ci-runners/`](results/2026-12-03-ci-runners/) ·
[workflow run](https://github.com/tuigoku1212/local-llm-bench/actions/runs/47097361529). Six models, Q4_K_M,
5 measured repetitions per cell, 128 generated tokens, on two stock GitHub runners:
`ubuntu-latest` (AMD EPYC 9V45, 2 cores / 4 threads, AVX-512) and `ubuntu-24.04-arm` (Neoverse-N2, 4 cores).*

**Short answer: pick by features, not speed.** Same engine, same speed. Ollama used up to 1.5 GiB less memory,
but that came from one load setting you can give `llama-server` yourself (point 3).

| Model | Decode tok/s, x64 | Decode tok/s, arm64 | Time to first token, 1.5k-token prompt, x64 | … arm64 | Peak RSS (MiB), x64 |
|:---|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | 70.1 / 71.7 | 68.3 / 64.9 | 4.2 s / 4.4 s | 16.0 s / 15.7 s | 665 / 655 |
| `llama3.2-1b` | 41.8 / 41.0 | 38.8 / 37.0 | 5.7 s / 5.8 s | 18.5 s / 19.1 s | 1,330 / 1,728 |
| `gemma3-1b` | 35.5 / 40.6 | 38.8 / 34.7 | 7.6 s / 7.7 s | 23.3 s / 23.7 s | 1,187 / 1,222 |
| `qwen2.5-1.5b` | 37.1 / 36.3 | 32.0 / 29.1 | 7.6 s / 7.8 s | 26.8 s / 27.2 s | 1,442 / 1,998 |
| `smollm2-1.7b` | 32.4 / 32.7 | 29.9 / 27.4 | 9.5 s / 9.6 s | 30.0 s / 31.1 s | 3,367 / 4,057 |
| `llama3.2-3b` | 18.8 / 17.6 | 16.0 / 15.7 | 15.7 s / 16.2 s | 53.6 s / 55.3 s | 3,396 / 4,652 |

*Each cell is **Ollama / llama.cpp**, median of 5. Decode speed is for the ~50-token prompt. Full tables with IQRs,
prompt throughput and end-to-end times: [x64 report](results/2026-12-03-ci-runners/ubuntu-latest-x64/report.md) ·
[arm64 report](results/2026-12-03-ci-runners/ubuntu-24.04-arm64/report.md) ·
[side by side](results/2026-12-03-ci-runners/comparison.md).*

![Decode speed and long-prompt TTFT on the arm64 runner](results/2026-12-03-ci-runners/ubuntu-24.04-arm64/chart.png)

What the numbers say:

1. **Speed is a wash on x64.** With the 1.5k-token prompt, prompt throughput and time to first token are within
   4% for every model. Decode speed is within 7% for five of six. The exception is `gemma3-1b`: the
   standalone server decoded 14% faster here, but 8% slower in the follow-up run (different load mode,
   2 repetitions), so I count it as unresolved.
2. **On arm64 Ollama is slightly ahead,** by 2–12% in decode speed for all six models, although it bundles the
   *older* llama.cpp build. Both load the same CPU backend (`libggml-cpu-armv8.6_2.so`, with int8 matrix
   multiply and SVE). The one build difference the logs show is threading: the standalone release is built
   with OpenMP, Ollama's engine is not. That is a lead, not a proven cause.
3. **The memory gap comes from one default, not from the Ollama layer.** Ollama's process tree peaked 17–31%
   lower than the standalone server for four of six models (−1,256 MiB for `llama3.2-3b` on x64). Both
   runtimes repack the weights into a CPU-friendly layout when they load a model. Ollama starts its
   `llama-server` with `--load-mode none`, so only the repacked copy is resident. A plain `llama-server` maps
   the file by default, and the mapped pages stay resident next to the repacked copy: on x64 the gap was close
   to the size of the `CPU_REPACK` buffer in the log (1,299 MiB for `llama3.2-3b`). A
   [follow-up run](results/2026-12-03-load-mode-none/) with `--llamacpp-args="--load-mode none -lv 4"` (the
   second flag only adds log detail) closed the gap on both runners. The standalone server then used 34–40 MiB
   *less* than Ollama in all six cells, a constant offset that is probably Ollama's own Go process. The mapped pages are clean page cache that the kernel can drop under memory pressure, so on
   a busy machine the default costs less than RSS suggests; `top` will still show it.
4. **The same "Q4_K_M" is not the same model.** With greedy decoding and identical input, the two runtimes
   produced different text for five of six models on x64, two of them from the very first token. The one that
   matched, `smollm2-1.7b`, is the only model whose GGUF file is byte-identical on both sides. On arm64 even
   SmolLM2 drifted apart after 66 characters, so the build matters too. If you compare output quality across
   runtimes, compare the files first.
5. **The 2-core x64 runner beats the 4-core arm64 runner,** by 1.3–2.1× in prompt throughput on the short
   prompt and 3.1–3.8× on the long one, but by at most 25% in decode speed. The likely reason: decode is mostly
   limited by memory bandwidth, while prompt processing is compute-bound, and the x64 CPU has AVX-512 with VNNI
   (its flags are in `run.json`).

**Not measured yet:** Apple Silicon (Metal and MLX-LM), the `extended` set (3–4B models), GPU, more than one
request at a time, and what the [prompt cache](#prompt-cache-experiment) saves. To fill the first gap, run
`make bench-mac` on a Mac.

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
4. **A nonce word starts every prompt**, with a different first letter each time (`Amber copy.`, `Birch copy.`, …). Both servers keep a prompt cache, and Ollama always enables it. The nonce stops a repeat from reusing the previous prompt. The few tokens that are still reused (typically just BOS) are counted and subtracted. The [prompt cache experiment](#prompt-cache-experiment) measures that reuse on purpose.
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
- **RSS is the process-tree sum.** Pages shared between Ollama's parent and child are counted twice. Ollama loads the weights without mmap; a plain `llama-server` maps them by default, so its mapped file pages count too (Results, point 3). Gemma 3 4B on Ollama also loads an 851 MB vision projector the text prompts never use. On macOS, Metal allocations may not fully show up in RSS, so treat Mac memory figures as indicative only.
- **Greedy outputs are compared, not required to match.** The report shows whether Ollama and llama.cpp produced the same text for the same input. Different builds and kernels can legitimately diverge after a few tokens.
- **MLX-LM rows are not like-for-like.** MLX-LM serves 4-bit affine quantisations, not Q4_K_M. Its server reports no timings, so its rows use client timestamps and are marked †.

## Run it on GitHub Actions

Go to **Actions → bench → Run workflow** and set:

- `models`: `ci` by default; also `extended`, `all`, or comma-separated ids;
- `reps`: 5 by default;
- `runtimes`;
- `prompt_cache_test`: off by default; see [Prompt cache experiment](#prompt-cache-experiment).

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

**Run time.** Measured on the first run (`ci` set, 5 reps): 22 minutes for the whole x64 job and 42 for arm64, whose slower prompt processing dominates. The benchmark step itself took 19 and 40 minutes. The `extended` set has larger models, so run it with `reps=3` or on its own. The job stops itself at 110 minutes and still uploads whatever it measured.

## Run it on your Mac

Nobody has run this path yet: every number above comes from the CI runners. If you run it, a pull request
with your `results/mac-<chip>/` folder is welcome.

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

## Prompt cache experiment

Agents send the same long prefix (system prompt, tool definitions, retrieved documents) again with every turn. Whether the server reuses it decides the time to first token they see. The normal run hides this on purpose (point 4 of [How a run goes](#how-a-run-goes)); `--prompt-cache-test` measures it instead.

- **What is sent.** The short and long prompts are replaced by groups of two requests. The *first* request has a ~1,500-token prefix that no earlier request used: an opening line unique to the group, then the long prompt. The short prompt follows as a ~60-token ending. The *repeat* sends the same prefix with a new ending.
- **The switch.** llama-server's per-request `cache_prompt` (default `true`). At b12948, `false` makes the slot process the whole prompt again, and `timings.cache_n` reports what was reused. Each repetition runs one group with `cache_prompt: false` and one with `true`, and which goes first alternates. Server flags keep their defaults: the RAM prompt cache (`--cache-ram`, 8192 MiB) is on and `--cache-reuse` is off. `--llamacpp-args` can change either.
- **Ollama has no equivalent switch.** It always sends `cache_prompt: true` to its `llama-server`, and `/api/generate` has no option that changes it. Ollama is measured "on" only, and its "off" columns stay empty. MLX-LM is skipped, because no switch has been verified for it.
- **Recorded:**
  - every `raw.jsonl` row and `summary.csv` line has `prompt_cache`: `off` or `on` here, `default` in normal runs, where the client leaves the choice to the server;
  - `report.md` shows time to first token for first and repeat requests, cache off and on, side by side, with the cached-token counts and a check that "off" reused nothing;
  - `llmbench compare` labels the rows "llama.cpp, cache off" and "llama.cpp, cache on".

Run it from **Actions → bench → Run workflow** with `prompt_cache_test` ticked (and `runtimes: llamacpp` for `llama-server` alone), or locally:

```sh
uv run llmbench run --select qwen2.5-1.5b,llama3.2-3b --reps 3 --prompt-cache-test
```

Each repetition of a `llama-server` pair processes the long prefix three times instead of once, so choose a few models or fewer repetitions to stay inside the 90-minute benchmark step. This experiment has not been run on real servers yet.

## Development

```sh
make check      # ruff check, ruff format --check, pytest
```

The tests are offline and run in a few seconds. They cover:

- stream and metrics parsing against recorded payloads from both servers;
- the median/IQR arithmetic;
- the RSS sampler with fake processes;
- report and comparison rendering;
- `models.toml` validation;
- the prompt cache experiment: request bodies, the shared-prefix prompts, the `prompt_cache` field and the off/on table.

An end-to-end test drives the real runner, server management and report against a fake `ollama` and a fake `llama-server` running as real subprocesses. The fakes keep their previous prompt and report the reused prefix, honouring `cache_prompt` the way `llama-server` does. CI repeats all of this on Python 3.11, 3.12 and 3.13.

To add a model, add an entry to `models.toml` with the explicit Q4_K_M tag and a GGUF pinned to a commit. The tests check that the GGUF's size tracks Ollama's blob.

## License

MIT, see [LICENSE](LICENSE). Model weights are not part of this repository. Each model has its own license, recorded in `models.toml`.
