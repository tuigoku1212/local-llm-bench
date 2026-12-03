# Results: ubuntu-24.04-arm64

Started 2026-12-03T11:36:45Z, finished 2026-12-03T12:17:09Z. Neoverse-N2 · 4 logical CPUs (4 cores) · 16 GiB RAM · Linux 7.0.0-1020-azure · aarch64 · runner image ubuntu24-arm64 20261129.199.1.

| Runtime | Version |
|:---|:---|
| Ollama | Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`) |
| llama.cpp | llama-server `b12948-18264f8ee` |

Settings: 128 generated tokens, temperature 0.0, 4 threads, context 4096, batch 512, flash attention on, 1 warm-up request(s) then 5 measured repetitions per prompt, runtime order alternate.

Each cell is **median [IQR]** over the measured repetitions. TTFT and end-to-end time are measured by the client; prompt and decode tok/s come from the server's own counters, except rows marked † (client timestamps). Peak RSS is the largest sample of the server process tree during that cell's requests.

## Short prompt (~50 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 54 | 0.349 [0.006] | 161 [1] | 68.3 [0.3] | 2.22 [0.01] | 793 |
| `qwen2.5-0.5b` | llama.cpp | 54 | 0.359 [0.009] | 154 [2] | 64.9 [3.2] | 2.33 [0.10] | 829 |
| `llama3.2-1b` | Ollama | 55 | 0.330 [0.006] | 176 [1] | 38.8 [0.3] | 3.63 [0.02] | 1,526 |
| `llama3.2-1b` | llama.cpp | 55 | 0.389 [0.008] | 146 [3] | 37.0 [0.5] | 3.85 [0.04] | 2,036 |
| `gemma3-1b` | Ollama | 58 | 0.675 [0.003] | 87.6 [0.5] | 38.8 [0.7] | 3.97 [0.06] | 1,459 |
| `gemma3-1b` | llama.cpp | 58 | 0.711 [0.014] | 82.4 [1.7] | 34.7 [0.5] | 4.40 [0.06] | 1,584 |
| `qwen2.5-1.5b` | Ollama | 54 | 0.458 [0.017] | 123 [5] | 32.0 [0.4] | 4.45 [0.03] | 1,608 |
| `qwen2.5-1.5b` | llama.cpp | 54 | 0.523 [0.009] | 107 [1] | 29.1 [1.2] | 4.91 [0.19] | 2,324 |
| `smollm2-1.7b` | Ollama | 59 | 0.661 [0.030] | 106 [7] | 29.9 [0.2] | 4.93 [0.04] | 3,399 |
| `smollm2-1.7b` | llama.cpp | 59 | 0.762 [0.035] | 89.3 [5.7] | 27.4 [0.1] | 5.43 [0.06] | 4,290 |
| `llama3.2-3b` | Ollama | 55 | 0.950 [0.003] | 61.1 [0.1] | 16.0 [0.4] | 8.95 [0.16] | 3,668 |
| `llama3.2-3b` | llama.cpp | 55 | 1.11 [0.01] | 51.2 [0.1] | 15.7 [0.2] | 9.27 [0.02] | 5,240 |

## Long prompt (~1,500 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 1,465 | 16.0 [0.0] | 91.7 [0.1] | 48.8 [0.3] | 18.6 [0.0] | 795 |
| `qwen2.5-0.5b` | llama.cpp | 1,465 | 15.7 [0.0] | 93.2 [0.2] | 45.7 [0.9] | 18.5 [0.0] | 831 |
| `llama3.2-1b` | Ollama | 1,466 | 18.5 [0.1] | 79.1 [0.3] | 28.4 [0.2] | 23.0 [0.1] | 1,531 |
| `llama3.2-1b` | llama.cpp | 1,466 | 19.1 [0.0] | 76.9 [0.1] | 27.7 [0.6] | 23.7 [0.1] | 2,041 |
| `gemma3-1b` | Ollama | 1,477 | 23.3 [0.1] | 63.4 [0.2] | 33.9 [0.6] | 27.1 [0.0] | 1,485 |
| `gemma3-1b` | llama.cpp | 1,477 | 23.7 [0.0] | 62.3 [0.1] | 30.8 [0.2] | 27.9 [0.0] | 1,611 |
| `qwen2.5-1.5b` | Ollama | 1,465 | 26.8 [0.1] | 54.7 [0.3] | 23.6 [0.2] | 32.2 [0.1] | 1,613 |
| `qwen2.5-1.5b` | llama.cpp | 1,465 | 27.2 [0.0] | 53.9 [0.1] | 21.4 [0.3] | 33.2 [0.1] | 2,329 |
| `smollm2-1.7b` | Ollama | 1,518 | 30.0 [0.1] | 50.7 [0.2] | 19.9 [0.3] | 36.4 [0.0] | 3,434 |
| `smollm2-1.7b` | llama.cpp | 1,518 | 31.1 [0.0] | 48.9 [0.0] | 18.7 [0.1] | 37.9 [0.0] | 4,325 |
| `llama3.2-3b` | Ollama | 1,466 | 53.6 [0.7] | 27.3 [0.4] | 11.7 [0.0] | 64.6 [0.6] | 3,688 |
| `llama3.2-3b` | llama.cpp | 1,466 | 55.3 [0.3] | 26.5 [0.2] | 11.2 [0.1] | 66.8 [0.5] | 5,259 |

![Decode speed and long-prompt TTFT per model and runtime](chart.png)

## Checks

- **Output length:** every measured run generated 128 tokens.
- **Prompt cache:** no cell reused more than one cached prompt token.
- **Errors:** none.
- **File digests:** every checked file matched models.toml.
- **Greedy output, Ollama vs llama.cpp** (short prompt, first measured repetition; same input text): `qwen2.5-0.5b`: diverge at character 20; `llama3.2-1b`: diverge at character 23; `gemma3-1b`: diverge at character 25; `qwen2.5-1.5b`: diverge at character 24; `smollm2-1.7b`: diverge at character 66; `llama3.2-3b`: diverge at character 110.

## Model files

| Model | Ollama tag | Ollama blob sha256 | GGUF (Hugging Face) | GGUF sha256 |
|:---|:---|:---|:---|:---|
| `qwen2.5-0.5b` | `qwen2.5:0.5b-instruct-q4_K_M` | `c5396e06af29` | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` / `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | `6eb923e7d26e` |
| `llama3.2-1b` | `llama3.2:1b-instruct-q4_K_M` | `84fffd9ce0ec` | `bartowski/Llama-3.2-1B-Instruct-GGUF` / `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | `6f85a640a97c` |
| `gemma3-1b` | `gemma3:1b-it-q4_K_M` | `2f8c3d137f24` | `ggml-org/gemma-3-1b-it-GGUF` / `gemma-3-1b-it-Q4_K_M.gguf` | `8ccc5cd1f1b3` |
| `qwen2.5-1.5b` | `qwen2.5:1.5b-instruct-q4_K_M` | `183715c43589` | `bartowski/Qwen2.5-1.5B-Instruct-GGUF` / `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `1adf0b11065d` |
| `smollm2-1.7b` | `smollm2:1.7b-instruct-q4_K_M` | `decd2598bc2c` | `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF` / `smollm2-1.7b-instruct-q4_k_m.gguf` | `decd2598bc2c` |
| `llama3.2-3b` | `llama3.2:3b-instruct-q4_K_M` | `dde5aa3fc5ff` | `bartowski/Llama-3.2-3B-Instruct-GGUF` / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `6c1a2b411610` |
