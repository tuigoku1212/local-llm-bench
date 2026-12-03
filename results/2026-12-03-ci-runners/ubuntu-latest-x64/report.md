# Results: ubuntu-latest-x64

Started 2026-12-03T11:38:35Z, finished 2026-12-03T11:57:25Z. AMD EPYC 9V45 96-Core Processor · 4 logical CPUs (2 cores) · 16 GiB RAM · Linux 7.0.0-1020-azure · x86_64 · runner image ubuntu26 20261122.9.1.

| Runtime | Version |
|:---|:---|
| Ollama | Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`) |
| llama.cpp | llama-server `b12948-18264f8ee` |

Settings: 128 generated tokens, temperature 0.0, 4 threads, context 4096, batch 512, flash attention on, 1 warm-up request(s) then 5 measured repetitions per prompt, runtime order alternate.

Each cell is **median [IQR]** over the measured repetitions. TTFT and end-to-end time are measured by the client; prompt and decode tok/s come from the server's own counters, except rows marked † (client timestamps). Peak RSS is the largest sample of the server process tree during that cell's requests.

## Short prompt (~50 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 54 | 0.182 [0.029] | 328 [38] | 70.1 [2.5] | 2.01 [0.09] | 663 |
| `qwen2.5-0.5b` | llama.cpp | 54 | 0.180 [0.000] | 318 [3] | 71.7 [0.2] | 1.96 [0.00] | 653 |
| `llama3.2-1b` | Ollama | 55 | 0.241 [0.011] | 257 [7] | 41.8 [1.7] | 3.31 [0.12] | 1,324 |
| `llama3.2-1b` | llama.cpp | 55 | 0.239 [0.008] | 246 [3] | 41.0 [0.7] | 3.37 [0.04] | 1,722 |
| `gemma3-1b` | Ollama | 58 | 0.360 [0.004] | 168 [1] | 35.5 [0.6] | 3.98 [0.06] | 1,160 |
| `gemma3-1b` | llama.cpp | 58 | 0.358 [0.003] | 166 [2] | 40.6 [0.3] | 3.51 [0.01] | 1,195 |
| `qwen2.5-1.5b` | Ollama | 54 | 0.315 [0.011] | 189 [3] | 37.1 [0.6] | 3.75 [0.07] | 1,437 |
| `qwen2.5-1.5b` | llama.cpp | 54 | 0.332 [0.008] | 171 [1] | 36.3 [0.8] | 3.86 [0.10] | 1,993 |
| `smollm2-1.7b` | Ollama | 59 | 0.561 [0.079] | 141 [20] | 32.4 [0.7] | 4.47 [0.09] | 3,332 |
| `smollm2-1.7b` | llama.cpp | 59 | 0.509 [0.029] | 156 [11] | 32.7 [0.4] | 4.43 [0.06] | 4,022 |
| `llama3.2-3b` | Ollama | 55 | 0.673 [0.053] | 92.2 [5.8] | 18.8 [0.3] | 7.48 [0.12] | 3,376 |
| `llama3.2-3b` | llama.cpp | 55 | 0.650 [0.030] | 89.9 [6.1] | 17.6 [1.1] | 7.91 [0.46] | 4,632 |

## Long prompt (~1,500 tokens)

| Model | Runtime | Prompt tokens | TTFT (s) | Prompt tok/s | Decode tok/s | End-to-end (s) | Peak RSS (MiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 1,465 | 4.20 [0.11] | 350 [10] | 53.9 [1.8] | 6.60 [0.17] | 665 |
| `qwen2.5-0.5b` | llama.cpp | 1,465 | 4.36 [0.04] | 337 [3] | 57.2 [0.2] | 6.59 [0.05] | 655 |
| `llama3.2-1b` | Ollama | 1,466 | 5.66 [0.07] | 259 [3] | 32.1 [0.2] | 9.65 [0.11] | 1,330 |
| `llama3.2-1b` | llama.cpp | 1,466 | 5.84 [0.15] | 251 [6] | 31.5 [0.6] | 9.92 [0.09] | 1,728 |
| `gemma3-1b` | Ollama | 1,477 | 7.59 [0.04] | 195 [1] | 34.0 [0.4] | 11.4 [0.1] | 1,187 |
| `gemma3-1b` | llama.cpp | 1,477 | 7.68 [0.04] | 193 [1] | 38.5 [0.4] | 11.0 [0.1] | 1,222 |
| `qwen2.5-1.5b` | Ollama | 1,465 | 7.55 [0.10] | 195 [3] | 32.3 [1.0] | 11.5 [0.1] | 1,442 |
| `qwen2.5-1.5b` | llama.cpp | 1,465 | 7.82 [0.05] | 187 [1] | 31.5 [0.3] | 11.9 [0.0] | 1,998 |
| `smollm2-1.7b` | Ollama | 1,518 | 9.46 [0.02] | 161 [0] | 18.2 [0.2] | 16.5 [0.1] | 3,367 |
| `smollm2-1.7b` | llama.cpp | 1,518 | 9.63 [0.12] | 158 [2] | 18.1 [0.4] | 16.7 [0.2] | 4,057 |
| `llama3.2-3b` | Ollama | 1,466 | 15.7 [0.2] | 93.7 [1.2] | 15.0 [0.7] | 24.2 [0.0] | 3,396 |
| `llama3.2-3b` | llama.cpp | 1,466 | 16.2 [0.5] | 90.4 [2.6] | 15.0 [0.8] | 24.9 [1.0] | 4,652 |

![Decode speed and long-prompt TTFT per model and runtime](chart.png)

## Checks

- **Output length:** every measured run generated 128 tokens.
- **Prompt cache:** no cell reused more than one cached prompt token.
- **Errors:** none.
- **File digests:** every checked file matched models.toml.
- **Greedy output, Ollama vs llama.cpp** (short prompt, first measured repetition; same input text): `qwen2.5-0.5b`: diverge at character 1; `llama3.2-1b`: diverge at character 23; `gemma3-1b`: diverge at character 85; `qwen2.5-1.5b`: diverge at character 10; `smollm2-1.7b`: identical; `llama3.2-3b`: diverge at character 1.

## Model files

| Model | Ollama tag | Ollama blob sha256 | GGUF (Hugging Face) | GGUF sha256 |
|:---|:---|:---|:---|:---|
| `qwen2.5-0.5b` | `qwen2.5:0.5b-instruct-q4_K_M` | `c5396e06af29` | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` / `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | `6eb923e7d26e` |
| `llama3.2-1b` | `llama3.2:1b-instruct-q4_K_M` | `84fffd9ce0ec` | `bartowski/Llama-3.2-1B-Instruct-GGUF` / `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | `6f85a640a97c` |
| `gemma3-1b` | `gemma3:1b-it-q4_K_M` | `2f8c3d137f24` | `ggml-org/gemma-3-1b-it-GGUF` / `gemma-3-1b-it-Q4_K_M.gguf` | `8ccc5cd1f1b3` |
| `qwen2.5-1.5b` | `qwen2.5:1.5b-instruct-q4_K_M` | `183715c43589` | `bartowski/Qwen2.5-1.5B-Instruct-GGUF` / `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `1adf0b11065d` |
| `smollm2-1.7b` | `smollm2:1.7b-instruct-q4_K_M` | `decd2598bc2c` | `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF` / `smollm2-1.7b-instruct-q4_k_m.gguf` | `decd2598bc2c` |
| `llama3.2-3b` | `llama3.2:3b-instruct-q4_K_M` | `dde5aa3fc5ff` | `bartowski/Llama-3.2-3B-Instruct-GGUF` / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `6c1a2b411610` |
