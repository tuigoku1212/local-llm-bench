# Comparison

| Run | CPU | Logical / cores | OS | Runtimes | Settings | Started (UTC) |
|:---|:---|:---|:---|:---|:---|:---|
| ubuntu-24.04-arm64 | Neoverse-N2 | 4 / 4 | Linux aarch64 | Ollama: Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`); llama.cpp: llama-server `b12948-18264f8ee` | 2 reps, 4 threads | 2026-12-03T12:33:51Z |
| ubuntu-latest-x64 | AMD EPYC 9V45 96-Core Processor | 4 / 2 | Linux x86_64 | Ollama: Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`); llama.cpp: llama-server `b12948-18264f8ee` | 2 reps, 4 threads | 2026-12-03T12:35:55Z |

Medians over the measured repetitions of each run. Shared CI runners are noisy; treat differences under ~10% as unresolved.

## Short prompt (~50 tokens)

### Decode tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 39.1 | 33.4 | 0.85x |
| `gemma3-1b` | llama.cpp | 36.2 | 30.6 | 0.85x |
| `qwen2.5-1.5b` | Ollama | 33.4 | 37.3 | 1.12x |
| `qwen2.5-1.5b` | llama.cpp | 30.8 | 34.0 | 1.11x |
| `llama3.2-3b` | Ollama | 16.4 | 19.0 | 1.15x |
| `llama3.2-3b` | llama.cpp | 15.8 | 18.4 | 1.17x |

### Prompt tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 88.4 | 142 | 1.60x |
| `gemma3-1b` | llama.cpp | 84.0 | 137 | 1.63x |
| `qwen2.5-1.5b` | Ollama | 129 | 163 | 1.26x |
| `qwen2.5-1.5b` | llama.cpp | 107 | 152 | 1.42x |
| `llama3.2-3b` | Ollama | 61.4 | 80.0 | 1.30x |
| `llama3.2-3b` | llama.cpp | 51.7 | 73.6 | 1.42x |

### TTFT (s)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 0.666 | 0.422 | 0.63x |
| `gemma3-1b` | llama.cpp | 0.696 | 0.431 | 0.62x |
| `qwen2.5-1.5b` | Ollama | 0.437 | 0.351 | 0.80x |
| `qwen2.5-1.5b` | llama.cpp | 0.516 | 0.372 | 0.72x |
| `llama3.2-3b` | Ollama | 0.920 | 0.743 | 0.81x |
| `llama3.2-3b` | llama.cpp | 1.08 | 0.777 | 0.72x |

### Peak RSS (MiB)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 1,325 | 1,024 | 0.77x |
| `gemma3-1b` | llama.cpp | 1,289 | 990 | 0.77x |
| `qwen2.5-1.5b` | Ollama | 1,465 | 1,290 | 0.88x |
| `qwen2.5-1.5b` | llama.cpp | 1,427 | 1,251 | 0.88x |
| `llama3.2-3b` | Ollama | 3,093 | 2,791 | 0.90x |
| `llama3.2-3b` | llama.cpp | 3,056 | 2,754 | 0.90x |

## Long prompt (~1,500 tokens)

### Decode tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 34.8 | 30.4 | 0.87x |
| `gemma3-1b` | llama.cpp | 32.1 | 28.9 | 0.90x |
| `qwen2.5-1.5b` | Ollama | 24.4 | 32.3 | 1.32x |
| `qwen2.5-1.5b` | llama.cpp | 22.2 | 29.6 | 1.33x |
| `llama3.2-3b` | Ollama | 11.9 | 14.0 | 1.17x |
| `llama3.2-3b` | llama.cpp | 11.5 | 14.4 | 1.25x |

### Prompt tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 63.5 | 167 | 2.62x |
| `gemma3-1b` | llama.cpp | 62.9 | 162 | 2.58x |
| `qwen2.5-1.5b` | Ollama | 55.6 | 171 | 3.08x |
| `qwen2.5-1.5b` | llama.cpp | 54.2 | 163 | 3.00x |
| `llama3.2-3b` | Ollama | 27.5 | 79.1 | 2.88x |
| `llama3.2-3b` | llama.cpp | 26.7 | 79.1 | 2.96x |

### TTFT (s)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 23.3 | 8.89 | 0.38x |
| `gemma3-1b` | llama.cpp | 23.5 | 9.13 | 0.39x |
| `qwen2.5-1.5b` | Ollama | 26.4 | 8.57 | 0.33x |
| `qwen2.5-1.5b` | llama.cpp | 27.0 | 9.01 | 0.33x |
| `llama3.2-3b` | Ollama | 53.3 | 18.5 | 0.35x |
| `llama3.2-3b` | llama.cpp | 54.8 | 18.5 | 0.34x |

### Peak RSS (MiB)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `gemma3-1b` | Ollama | 1,352 | 1,051 | 0.78x |
| `gemma3-1b` | llama.cpp | 1,316 | 1,017 | 0.77x |
| `qwen2.5-1.5b` | Ollama | 1,470 | 1,296 | 0.88x |
| `qwen2.5-1.5b` | llama.cpp | 1,432 | 1,256 | 0.88x |
| `llama3.2-3b` | Ollama | 3,114 | 2,812 | 0.90x |
| `llama3.2-3b` | llama.cpp | 3,076 | 2,774 | 0.90x |
