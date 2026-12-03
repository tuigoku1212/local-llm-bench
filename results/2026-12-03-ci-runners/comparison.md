# Comparison

| Run | CPU | Logical / cores | OS | Runtimes | Settings | Started (UTC) |
|:---|:---|:---|:---|:---|:---|:---|
| ubuntu-24.04-arm64 | Neoverse-N2 | 4 / 4 | Linux aarch64 | Ollama: Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`); llama.cpp: llama-server `b12948-18264f8ee` | 5 reps, 4 threads | 2026-12-03T11:36:45Z |
| ubuntu-latest-x64 | AMD EPYC 9V45 96-Core Processor | 4 / 2 | Linux x86_64 | Ollama: Ollama 0.40.19 (engine: llama-server, `version: 1.0.0-dev (build 1, commit 52f6e0247)`); llama.cpp: llama-server `b12948-18264f8ee` | 5 reps, 4 threads | 2026-12-03T11:38:35Z |

Medians over the measured repetitions of each run. Shared CI runners are noisy; treat differences under ~10% as unresolved.

## Short prompt (~50 tokens)

### Decode tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 68.3 | 70.1 | 1.03x |
| `qwen2.5-0.5b` | llama.cpp | 64.9 | 71.7 | 1.11x |
| `llama3.2-1b` | Ollama | 38.8 | 41.8 | 1.08x |
| `llama3.2-1b` | llama.cpp | 37.0 | 41.0 | 1.11x |
| `gemma3-1b` | Ollama | 38.8 | 35.5 | 0.91x |
| `gemma3-1b` | llama.cpp | 34.7 | 40.6 | 1.17x |
| `qwen2.5-1.5b` | Ollama | 32.0 | 37.1 | 1.16x |
| `qwen2.5-1.5b` | llama.cpp | 29.1 | 36.3 | 1.25x |
| `smollm2-1.7b` | Ollama | 29.9 | 32.4 | 1.08x |
| `smollm2-1.7b` | llama.cpp | 27.4 | 32.7 | 1.19x |
| `llama3.2-3b` | Ollama | 16.0 | 18.8 | 1.17x |
| `llama3.2-3b` | llama.cpp | 15.7 | 17.6 | 1.12x |

### Prompt tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 161 | 328 | 2.03x |
| `qwen2.5-0.5b` | llama.cpp | 154 | 318 | 2.06x |
| `llama3.2-1b` | Ollama | 176 | 257 | 1.46x |
| `llama3.2-1b` | llama.cpp | 146 | 246 | 1.68x |
| `gemma3-1b` | Ollama | 87.6 | 168 | 1.91x |
| `gemma3-1b` | llama.cpp | 82.4 | 166 | 2.01x |
| `qwen2.5-1.5b` | Ollama | 123 | 189 | 1.53x |
| `qwen2.5-1.5b` | llama.cpp | 107 | 171 | 1.61x |
| `smollm2-1.7b` | Ollama | 106 | 141 | 1.32x |
| `smollm2-1.7b` | llama.cpp | 89.3 | 156 | 1.74x |
| `llama3.2-3b` | Ollama | 61.1 | 92.2 | 1.51x |
| `llama3.2-3b` | llama.cpp | 51.2 | 89.9 | 1.76x |

### TTFT (s)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 0.349 | 0.182 | 0.52x |
| `qwen2.5-0.5b` | llama.cpp | 0.359 | 0.180 | 0.50x |
| `llama3.2-1b` | Ollama | 0.330 | 0.241 | 0.73x |
| `llama3.2-1b` | llama.cpp | 0.389 | 0.239 | 0.62x |
| `gemma3-1b` | Ollama | 0.675 | 0.360 | 0.53x |
| `gemma3-1b` | llama.cpp | 0.711 | 0.358 | 0.50x |
| `qwen2.5-1.5b` | Ollama | 0.458 | 0.315 | 0.69x |
| `qwen2.5-1.5b` | llama.cpp | 0.523 | 0.332 | 0.64x |
| `smollm2-1.7b` | Ollama | 0.661 | 0.561 | 0.85x |
| `smollm2-1.7b` | llama.cpp | 0.762 | 0.509 | 0.67x |
| `llama3.2-3b` | Ollama | 0.950 | 0.673 | 0.71x |
| `llama3.2-3b` | llama.cpp | 1.11 | 0.650 | 0.58x |

### Peak RSS (MiB)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 793 | 663 | 0.84x |
| `qwen2.5-0.5b` | llama.cpp | 829 | 653 | 0.79x |
| `llama3.2-1b` | Ollama | 1,526 | 1,324 | 0.87x |
| `llama3.2-1b` | llama.cpp | 2,036 | 1,722 | 0.85x |
| `gemma3-1b` | Ollama | 1,459 | 1,160 | 0.80x |
| `gemma3-1b` | llama.cpp | 1,584 | 1,195 | 0.75x |
| `qwen2.5-1.5b` | Ollama | 1,608 | 1,437 | 0.89x |
| `qwen2.5-1.5b` | llama.cpp | 2,324 | 1,993 | 0.86x |
| `smollm2-1.7b` | Ollama | 3,399 | 3,332 | 0.98x |
| `smollm2-1.7b` | llama.cpp | 4,290 | 4,022 | 0.94x |
| `llama3.2-3b` | Ollama | 3,668 | 3,376 | 0.92x |
| `llama3.2-3b` | llama.cpp | 5,240 | 4,632 | 0.88x |

## Long prompt (~1,500 tokens)

### Decode tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 48.8 | 53.9 | 1.10x |
| `qwen2.5-0.5b` | llama.cpp | 45.7 | 57.2 | 1.25x |
| `llama3.2-1b` | Ollama | 28.4 | 32.1 | 1.13x |
| `llama3.2-1b` | llama.cpp | 27.7 | 31.5 | 1.14x |
| `gemma3-1b` | Ollama | 33.9 | 34.0 | 1.00x |
| `gemma3-1b` | llama.cpp | 30.8 | 38.5 | 1.25x |
| `qwen2.5-1.5b` | Ollama | 23.6 | 32.3 | 1.37x |
| `qwen2.5-1.5b` | llama.cpp | 21.4 | 31.5 | 1.47x |
| `smollm2-1.7b` | Ollama | 19.9 | 18.2 | 0.91x |
| `smollm2-1.7b` | llama.cpp | 18.7 | 18.1 | 0.97x |
| `llama3.2-3b` | Ollama | 11.7 | 15.0 | 1.29x |
| `llama3.2-3b` | llama.cpp | 11.2 | 15.0 | 1.35x |

### Prompt tok/s

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 91.7 | 350 | 3.82x |
| `qwen2.5-0.5b` | llama.cpp | 93.2 | 337 | 3.61x |
| `llama3.2-1b` | Ollama | 79.1 | 259 | 3.28x |
| `llama3.2-1b` | llama.cpp | 76.9 | 251 | 3.26x |
| `gemma3-1b` | Ollama | 63.4 | 195 | 3.08x |
| `gemma3-1b` | llama.cpp | 62.3 | 193 | 3.09x |
| `qwen2.5-1.5b` | Ollama | 54.7 | 195 | 3.55x |
| `qwen2.5-1.5b` | llama.cpp | 53.9 | 187 | 3.48x |
| `smollm2-1.7b` | Ollama | 50.7 | 161 | 3.18x |
| `smollm2-1.7b` | llama.cpp | 48.9 | 158 | 3.23x |
| `llama3.2-3b` | Ollama | 27.3 | 93.7 | 3.43x |
| `llama3.2-3b` | llama.cpp | 26.5 | 90.4 | 3.41x |

### TTFT (s)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 16.0 | 4.20 | 0.26x |
| `qwen2.5-0.5b` | llama.cpp | 15.7 | 4.36 | 0.28x |
| `llama3.2-1b` | Ollama | 18.5 | 5.66 | 0.31x |
| `llama3.2-1b` | llama.cpp | 19.1 | 5.84 | 0.31x |
| `gemma3-1b` | Ollama | 23.3 | 7.59 | 0.33x |
| `gemma3-1b` | llama.cpp | 23.7 | 7.68 | 0.32x |
| `qwen2.5-1.5b` | Ollama | 26.8 | 7.55 | 0.28x |
| `qwen2.5-1.5b` | llama.cpp | 27.2 | 7.82 | 0.29x |
| `smollm2-1.7b` | Ollama | 30.0 | 9.46 | 0.32x |
| `smollm2-1.7b` | llama.cpp | 31.1 | 9.63 | 0.31x |
| `llama3.2-3b` | Ollama | 53.6 | 15.7 | 0.29x |
| `llama3.2-3b` | llama.cpp | 55.3 | 16.2 | 0.29x |

### Peak RSS (MiB)

| Model | Runtime | ubuntu-24.04-arm64 | ubuntu-latest-x64 | ubuntu-latest-x64 / ubuntu-24.04-arm64 |
|:---|:---|---:|---:|---:|
| `qwen2.5-0.5b` | Ollama | 795 | 665 | 0.84x |
| `qwen2.5-0.5b` | llama.cpp | 831 | 655 | 0.79x |
| `llama3.2-1b` | Ollama | 1,531 | 1,330 | 0.87x |
| `llama3.2-1b` | llama.cpp | 2,041 | 1,728 | 0.85x |
| `gemma3-1b` | Ollama | 1,485 | 1,187 | 0.80x |
| `gemma3-1b` | llama.cpp | 1,611 | 1,222 | 0.76x |
| `qwen2.5-1.5b` | Ollama | 1,613 | 1,442 | 0.89x |
| `qwen2.5-1.5b` | llama.cpp | 2,329 | 1,998 | 0.86x |
| `smollm2-1.7b` | Ollama | 3,434 | 3,367 | 0.98x |
| `smollm2-1.7b` | llama.cpp | 4,325 | 4,057 | 0.94x |
| `llama3.2-3b` | Ollama | 3,688 | 3,396 | 0.92x |
| `llama3.2-3b` | llama.cpp | 5,259 | 4,652 | 0.88x |
