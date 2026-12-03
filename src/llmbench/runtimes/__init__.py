"""Runtime adapters. Each one knows how to start its server, build a request and parse a stream."""

from __future__ import annotations

from llmbench.runtimes.base import Runtime
from llmbench.runtimes.llamacpp import LlamaCppRuntime
from llmbench.runtimes.mlx import MlxRuntime
from llmbench.runtimes.ollama import OllamaRuntime

RUNTIME_NAMES = ("ollama", "llamacpp", "mlx")
DISPLAY = {"ollama": "Ollama", "llamacpp": "llama.cpp", "mlx": "MLX-LM"}


def parse_runtime_list(value: str) -> list[str]:
    """``"ollama,llamacpp"`` -> ``["ollama", "llamacpp"]``; ``"all"`` -> every runtime."""
    names: list[str] = []
    for token in (t.strip().lower() for t in value.split(",")):
        if not token:
            continue
        if token == "all":
            names.extend(n for n in RUNTIME_NAMES if n not in names)
            continue
        if token in ("llama.cpp", "llama-server", "llama_cpp"):
            token = "llamacpp"
        if token not in RUNTIME_NAMES:
            raise ValueError(f"unknown runtime {token!r}; choose from {', '.join(RUNTIME_NAMES)}")
        if token not in names:
            names.append(token)
    if not names:
        raise ValueError("no runtime selected")
    return names


__all__ = [
    "DISPLAY",
    "RUNTIME_NAMES",
    "LlamaCppRuntime",
    "MlxRuntime",
    "OllamaRuntime",
    "Runtime",
    "parse_runtime_list",
]
