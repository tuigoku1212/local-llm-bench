"""Get model files in place: GGUFs from Hugging Face, Ollama tags via ``/api/pull``, MLX snapshots.

GGUFs are fetched from ``https://huggingface.co/<repo>/resolve/<revision>/<file>`` (a pinned
commit, not ``main``), streamed to a ``.part`` file while hashing, and only renamed into place
when both size and sha256 match ``models.toml``.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from llmbench import __version__
from llmbench.config import GgufSpec, ModelSpec
from llmbench.runtimes.llamacpp import LlamaCppRuntime, sha256_file
from llmbench.runtimes.mlx import MlxRuntime
from llmbench.runtimes.ollama import OllamaRuntime
from llmbench.settings import BenchSettings

USER_AGENT = f"local-llm-bench/{__version__}"


class FetchError(RuntimeError):
    pass


def verify_file(path: Path, spec: GgufSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size and sha256_file(path) == spec.sha256


def download_gguf(
    spec: GgufSpec,
    dest: Path,
    client: httpx.Client,
    log: Callable[[str], None] = print,
    chunk: int = 8 << 20,
) -> str:
    """Download and verify one GGUF. Returns ``"cached"`` or ``"downloaded"``."""
    if dest.is_file():
        if verify_file(dest, spec):
            return "cached"
        log(f"  {dest.name}: existing file does not match models.toml, downloading again")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    written = 0
    t0 = time.monotonic()
    with client.stream("GET", spec.url, follow_redirects=True) as r:
        if r.status_code != 200:
            raise FetchError(f"{spec.url}: HTTP {r.status_code}")
        with part.open("wb") as fh:
            for block in r.iter_bytes(chunk):
                fh.write(block)
                h.update(block)
                written += len(block)
    elapsed = max(time.monotonic() - t0, 1e-6)
    if written != spec.size or h.hexdigest() != spec.sha256:
        part.unlink(missing_ok=True)
        raise FetchError(
            f"{spec.file}: got {written} bytes sha256 {h.hexdigest()[:12]}..., "
            f"expected {spec.size} bytes sha256 {spec.sha256[:12]}..."
        )
    part.replace(dest)
    log(f"  {spec.file}: {written / 2**20:.0f} MiB in {elapsed:.0f}s, sha256 verified")
    return "downloaded"


def fetch_gguf(
    models: list[ModelSpec], runtime: LlamaCppRuntime, log: Callable[[str], None] = print
) -> list[str]:
    errors = []
    timeout = httpx.Timeout(30.0, read=300.0)
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout) as client:
        for m in models:
            if m.gguf is None:
                continue
            dest = runtime.model_path(m)
            try:
                status = download_gguf(m.gguf, dest, client, log)
                if status == "cached":
                    log(f"  {m.gguf.file}: already present, sha256 verified")
            except (FetchError, httpx.HTTPError, OSError) as exc:
                errors.append(f"{m.id} (gguf): {exc}")
                log(f"  {m.id}: FAILED: {exc}")
    return errors


def fetch_ollama(
    models: list[ModelSpec],
    runtime: OllamaRuntime,
    log_dir: Path,
    log: Callable[[str], None] = print,
) -> list[str]:
    todo = [m for m in models if m.ollama is not None]
    if not todo:
        return []
    errors = []
    settings = BenchSettings()
    server = runtime.make_server(todo[0], settings, log_dir / "ollama-fetch.log")
    server.start()
    try:
        with httpx.Client(timeout=httpx.Timeout(30.0, read=900.0)) as client:
            server.wait_ready(client)
            for m in todo:
                assert m.ollama is not None
                tag = m.ollama.tag
                try:
                    if runtime.has_model(server, tag, client):
                        log(f"  {tag}: already pulled")
                    else:
                        runtime.pull(server, tag, client, log)
                    info = runtime.model_info(server, m, client)
                    if info.get("model_digest_match") is False:
                        errors.append(
                            f"{m.id} (ollama): blob {info.get('model_digest')} differs from "
                            f"models.toml {m.ollama.model_digest} (tag was re-published?)"
                        )
                        log(f"  {tag}: DIGEST MISMATCH {info.get('model_digest')}")
                    else:
                        log(f"  {tag}: blob {str(info.get('model_digest'))[:19]}... ok")
                except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                    errors.append(f"{m.id} (ollama): {exc}")
                    log(f"  {tag}: FAILED: {exc}")
    finally:
        server.stop()
    return errors


def fetch_mlx(
    models: list[ModelSpec], runtime: MlxRuntime, log: Callable[[str], None] = print
) -> list[str]:
    errors = []
    for m in models:
        if runtime.unsupported_reason(m):
            continue
        try:
            path = runtime.snapshot(m, download=True)
            log(f"  {m.mlx.repo if m.mlx else m.id}: {path.name}")
        except RuntimeError as exc:
            errors.append(f"{m.id} (mlx): {exc}")
            log(f"  {m.id}: FAILED: {exc}")
    return errors
