# Results: ubuntu-latest-x64

Started 2026-12-03T12:35:55Z, finished 2026-12-03T12:41:21Z. AMD EPYC 9V45 96-Core Processor · 4 logical CPUs (2 cores) · 16 GiB RAM · Linux 7.0.0-1020-azure · x86_64 · runner image ubuntu26 20261122.9.1.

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
| `gemma3-1b` | Ollama | 58 | 0.422 [0.019] | 142 [5] | 33.4 [0.4] | 4.25 [0.06] | 1,024 |
| `gemma3-1b` | llama.cpp | 58 | 0.431 [0.002] | 137 [2] | 30.6 [0.9] | 4.61 [0.13] | 990 |
| `qwen2.5-1.5b` | Ollama | 54 | 0.351 [0.017] | 163 [5] | 37.3 [0.0] | 3.78 [0.02] | 1,290 |
| `qwen2.5-1.5b` | llama.cpp | 54 | 0.372 [0.020] | 152 [7] | 34.0 [0.1] | 4.13 [0.00] | 1,251 |
| `llama3.2-3b` | Ollama | 55 | 0.743 [0.057] | 80.0 [0.3] | 19.0 [0.2] | 7.50 [0.11] | 2,791 |
| `llama3.2-3b` | llama.cpp | 55 | 0.777 [0.033] | 73.6 [0.0] | 18.4 [0.3] | 7.73 [0.09] | 2,754 |

## Long prompt (~1,500 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `gemma3-1b` | Ollama | 1,477 | 8.89 [0.05] | 167 [1] | 30.4 [0.0] | 13.1 [0.0] | 1,051 |
| `gemma3-1b` | llama.cpp | 1,477 | 9.13 [0.19] | 162 [3] | 28.9 [0.7] | 13.6 [0.3] | 1,017 |
| `qwen2.5-1.5b` | Ollama | 1,466 | 8.57 [0.11] | 171 [2] | 32.3 [0.3] | 12.5 [0.1] | 1,296 |
| `qwen2.5-1.5b` | llama.cpp | 1,466 | 9.01 [0.03] | 163 [1] | 29.6 [1.3] | 13.3 [0.1] | 1,256 |
| `llama3.2-3b` | Ollama | 1,466 | 18.5 [0.0] | 79.1 [0.2] | 14.0 [0.1] | 27.7 [0.1] | 2,812 |
| `llama3.2-3b` | llama.cpp | 1,466 | 18.5 [0.2] | 79.1 [0.8] | 14.4 [0.0] | 27.4 [0.2] | 2,774 |

![Decode speed and long-prompt TTFT per model and runtime](chart.png)

## Checks

- **Output length:** every measured run generated 128 tokens.
- **Prompt cache:** no cell reused more than one cached prompt token.
- **Errors:** none.
- **File digests:** every checked file matched models.toml.
- **Greedy output, Ollama vs llama.cpp** (short prompt, first measured repetition; same input text): `gemma3-1b`: diverge at character 85; `qwen2.5-1.5b`: diverge at character 10; `llama3.2-3b`: diverge at character 1.

## Model files

| Model | Ollama tag | Ollama blob sha256 | GGUF (Hugging Face) | GGUF sha256 |
|:---|:---|:---|:---|:---|
| `gemma3-1b` | `gemma3:1b-it-q4_K_M` | `2f8c3d137f24` | `ggml-org/gemma-3-1b-it-GGUF` / `gemma-3-1b-it-Q4_K_M.gguf` | `8ccc5cd1f1b3` |
| `qwen2.5-1.5b` | `qwen2.5:1.5b-instruct-q4_K_M` | `183715c43589` | `bartowski/Qwen2.5-1.5B-Instruct-GGUF` / `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `1adf0b11065d` |
| `llama3.2-3b` | `llama3.2:3b-instruct-q4_K_M` | `dde5aa3fc5ff` | `bartowski/Llama-3.2-3B-Instruct-GGUF` / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `6c1a2b411610` |
