"""Describe the machine a run happened on, without anything that identifies a person.

Recorded: OS and kernel, CPU model and flags relevant to llama.cpp kernels, core counts, memory,
Python version and, on GitHub Actions, the runner image and run id. Not recorded: host name,
user name, IP addresses, environment variables beyond the documented CI ones.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

# CPU features that change which llama.cpp kernels run.
X86_FLAGS = (
    "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni",
    "avx512_bf16", "avx_vnni", "amx_tile", "amx_int8", "amx_bf16",
)  # fmt: skip
ARM_FEATURES = ("asimd", "asimddp", "asimdhp", "fphp", "i8mm", "bf16", "sve", "sve2", "sme")

CI_ENV_KEYS = (
    "GITHUB_ACTIONS",
    "RUNNER_OS",
    "RUNNER_ARCH",
    "ImageOS",
    "ImageVersion",
    "GITHUB_REPOSITORY",
    "GITHUB_WORKFLOW",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_SHA",
)


def parse_cpuinfo(text: str) -> dict[str, Any]:
    """Extract model name and SIMD features from Linux ``/proc/cpuinfo`` text."""
    model = None
    flags: set[str] = set()
    implementer = part = None
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = (s.strip() for s in line.partition(":"))
        if key == "model name" and model is None:
            model = value
        elif key in ("flags", "Features") and not flags:
            flags = set(value.split())
        elif key == "CPU implementer" and implementer is None:
            implementer = value
        elif key == "CPU part" and part is None:
            part = value
    wanted = X86_FLAGS if "avx" in flags or "sse2" in flags else ARM_FEATURES
    out: dict[str, Any] = {"model": model, "flags": [f for f in wanted if f in flags]}
    if implementer or part:
        out["arm_id"] = f"implementer {implementer} part {part}"
    return out


def parse_lscpu_model(text: str) -> str | None:
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "Model name" and value.strip() and value.strip() != "-":
            return value.strip()
    return None


def _run(argv: list[str]) -> str:
    if shutil.which(argv[0]) is None:
        return ""
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return cp.stdout


def cpu_description() -> dict[str, Any]:
    if sys.platform.startswith("linux"):
        try:
            info = parse_cpuinfo(Path("/proc/cpuinfo").read_text())
        except OSError:
            info = {"model": None, "flags": []}
        if not info.get("model"):
            # arm64 /proc/cpuinfo has no "model name"; lscpu maps the part number to a name.
            info["model"] = parse_lscpu_model(_run(["lscpu"])) or info.get("arm_id")
        return info
    if sys.platform == "darwin":
        brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        return {"model": brand or platform.processor() or None, "flags": []}
    return {"model": platform.processor() or None, "flags": []}


def collect_system_info() -> dict[str, Any]:
    cpu = cpu_description()
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    info: dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu.get("model"),
        "cpu_flags": cpu.get("flags", []),
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "mem_total_bytes": psutil.virtual_memory().total,
        "python": platform.python_version(),
        "load_avg_at_start": load,
    }
    if sys.platform == "darwin":
        info["macos_version"] = platform.mac_ver()[0]
    if os.environ.get("GITHUB_ACTIONS") == "true":
        info["ci"] = {k: os.environ[k] for k in CI_ENV_KEYS if k in os.environ}
    return info


def default_label(info: dict[str, Any] | None = None) -> str:
    """A short runner label such as ``linux-x86_64`` or ``darwin-arm64``."""
    info = info or {"os": platform.system(), "machine": platform.machine()}
    return f"{info['os'].lower()}-{info['machine'].lower()}"
