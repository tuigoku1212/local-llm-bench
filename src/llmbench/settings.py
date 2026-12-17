"""Benchmark settings shared by every runtime. All of them end up in ``run.json``."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

FLASH_ATTN_CHOICES = ("on", "off")
ORDER_CHOICES = ("alternate", "fixed")


def default_threads() -> int:
    """Number of CPUs this process may run on (respects cgroup/affinity limits on Linux)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


@dataclass(frozen=True)
class BenchSettings:
    reps: int = 5
    """Measured repetitions per (runtime, model, prompt)."""
    warmup: int = 1
    """Warm-up requests per (runtime, model), using the short prompt; recorded but excluded."""
    n_predict: int = 128
    temperature: float = 0.0
    seed: int = 42
    threads: int = field(default_factory=default_threads)
    ctx: int = 4096
    batch: int = 512
    """Logical and physical batch size (llama-server -b/-ub; Ollama num_batch sets both)."""
    flash_attn: str = "on"
    parallel: int = 1
    rss_interval_s: float = 0.05
    order: str = "alternate"
    """``alternate`` flips the runtime order on every other model to spread drift evenly."""
    request_timeout_s: float = 900.0
    ready_timeout_s: float = 600.0
    llamacpp_extra: tuple[str, ...] = ()
    """Extra ``llama-server`` arguments, for one-off experiments (e.g. ``--load-mode none``)."""
    prompt_cache_test: bool = False
    """Experiment: replace the short/long prompts with a shared prefix sent twice per group,
    llama-server's per-request ``cache_prompt`` off and on (see ``runner.py``)."""

    def validate(self) -> BenchSettings:
        problems = []
        if self.reps < 1:
            problems.append("reps must be >= 1")
        if self.warmup < 0:
            problems.append("warmup must be >= 0")
        if self.n_predict < 1:
            problems.append("n_predict must be >= 1")
        if self.threads < 1:
            problems.append("threads must be >= 1")
        if self.ctx < 256:
            problems.append("ctx must be >= 256")
        if self.batch < 1:
            problems.append("batch must be >= 1")
        if self.parallel != 1:
            problems.append("parallel must be 1 (single-stream benchmark)")
        if self.flash_attn not in FLASH_ATTN_CHOICES:
            problems.append(f"flash_attn must be one of {FLASH_ATTN_CHOICES}")
        if self.order not in ORDER_CHOICES:
            problems.append(f"order must be one of {ORDER_CHOICES}")
        if self.rss_interval_s <= 0:
            problems.append("rss_interval_s must be > 0")
        if any(not isinstance(a, str) or not a for a in self.llamacpp_extra):
            problems.append("llamacpp_extra must be non-empty strings")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def to_dict(self) -> dict:
        return asdict(self)
