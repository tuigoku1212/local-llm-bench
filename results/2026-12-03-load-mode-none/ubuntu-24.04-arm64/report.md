# Results: ubuntu-24.04-arm64

Started 2026-12-03T12:33:51Z, finished 2026-12-03T12:44:09Z. Neoverse-N2 · 4 logical CPUs (4 cores) · 16 GiB RAM · Linux 7.0.0-1020-azure · aarch64 · runner image ubuntu24-arm64 20261122.193.1.

| Runtime | Version |
|:---|:---|
| Ollama | Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`) |
| llama.cpp | llama-server `b12948-18264f8ee` |

Settings: 128 generated tokens, temperature 0.0, 4 threads, context 4096, batch 512, flash attention on, 1 warm-up request(s) then 2 measured repetitions per prompt, runtime order alternate.

**Experiment:** llama-server also ran with `--load-mode none -lv 4`; Ollama ran with its defaults.

Each cell is **median [IQR]** over the measured repetitions. TTFT and end-to-end time are measured by the client; prompt and decode tok/s come from the server's own counters, except rows marked † (client timestamps). Peak RSS is the largest sample of the server process tree during that cell's requests.

## Short prompt (~50 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `gemma3-1b` | Ollama | 58 | 0.666 [0.003] | 88.4 [0.0] | 39.1 [0.9] | 3.94 [0.07] | 1,325 |
| `gemma3-1b` | llama.cpp | 58 | 0.696 [0.003] | 84.0 [0.6] | 36.2 [0.3] | 4.23 [0.04] | 1,289 |
| `qwen2.5-1.5b` | Ollama | 54 | 0.437 [0.000] | 129 [1] | 33.4 [0.5] | 4.26 [0.06] | 1,465 |
| `qwen2.5-1.5b` | llama.cpp | 54 | 0.516 [0.002] | 107 [0] | 30.8 [0.1] | 4.68 [0.01] | 1,427 |
| `llama3.2-3b` | Ollama | 55 | 0.920 [0.025] | 61.4 [0.2] | 16.4 [0.2] | 8.71 [0.07] | 3,093 |
| `llama3.2-3b` | llama.cpp | 55 | 1.08 [0.02] | 51.7 [0.2] | 15.8 [0.1] | 9.21 [0.03] | 3,056 |

## Long prompt (~1,500 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `gemma3-1b` | Ollama | 1,477 | 23.3 [0.1] | 63.5 [0.2] | 34.8 [0.5] | 27.0 [0.1] | 1,352 |
| `gemma3-1b` | llama.cpp | 1,477 | 23.5 [0.0] | 62.9 [0.1] | 32.1 [0.6] | 27.5 [0.1] | 1,316 |
| `qwen2.5-1.5b` | Ollama | 1,466 | 26.4 [0.0] | 55.6 [0.1] | 24.4 [0.1] | 31.6 [0.0] | 1,470 |
| `qwen2.5-1.5b` | llama.cpp | 1,466 | 27.0 [0.0] | 54.2 [0.0] | 22.2 [0.2] | 32.8 [0.0] | 1,432 |
| `llama3.2-3b` | Ollama | 1,466 | 53.3 [0.3] | 27.5 [0.1] | 11.9 [0.1] | 64.1 [0.3] | 3,114 |
| `llama3.2-3b` | llama.cpp | 1,466 | 54.8 [0.2] | 26.7 [0.1] | 11.5 [0.0] | 66.0 [0.1] | 3,076 |

![Decode speed and long-prompt TTFT per model and runtime](chart.png)

## Checks

- **Output length:** every measured run generated 128 tokens.
- **Prompt cache:** no cell reused more than one cached prompt token.
- **Errors:** none.
- **File digests:** every checked file matched models.toml.
- **Greedy output, Ollama vs llama.cpp** (short prompt, first measured repetition; same input text): `gemma3-1b`: diverge at character 25; `qwen2.5-1.5b`: diverge at character 24; `llama3.2-3b`: diverge at character 110.

## Model files

| Model | Ollama tag | Ollama blob sha256 | GGUF (Hugging Face) | GGUF sha256 |
|:---|:---|:---|:---|:---|
| `gemma3-1b` | `gemma3:1b-it-q4_K_M` | `2f8c3d137f24` | `ggml-org/gemma-3-1b-it-GGUF` / `gemma-3-1b-it-Q4_K_M.gguf` | `8ccc5cd1f1b3` |
| `qwen2.5-1.5b` | `qwen2.5:1.5b-instruct-q4_K_M` | `183715c43589` | `bartowski/Qwen2.5-1.5B-Instruct-GGUF` / `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `1adf0b11065d` |
| `llama3.2-3b` | `llama3.2:3b-instruct-q4_K_M` | `dde5aa3fc5ff` | `bartowski/Llama-3.2-3B-Instruct-GGUF` / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `6c1a2b411610` |
