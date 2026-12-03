"""Load and validate ``models.toml``.

The models file is the single source of truth for *what* gets benchmarked. Validation is strict
(unknown keys are errors) because a typo in a tag or a hash should stop a run, not silently
benchmark something else.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")
# Ollama references look like `name:tag` or `namespace/name:tag`.
_OLLAMA_TAG_RE = re.compile(r"^[a-z0-9][\w.\-]*(/[a-z0-9][\w.\-]*)?:[\w.\-]+$")


class ConfigError(ValueError):
    """Raised when models.toml is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class OllamaSpec:
    tag: str
    model_digest: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class GgufSpec:
    repo: str
    revision: str
    file: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"


@dataclass(frozen=True)
class MlxSpec:
    repo: str
    revision: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    params_b: float
    quant: str
    license: str
    sets: tuple[str, ...]
    ollama: OllamaSpec | None = None
    gguf: GgufSpec | None = None
    mlx: MlxSpec | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sets"] = list(self.sets)
        if self.gguf is not None:
            d["gguf"]["url"] = self.gguf.url
        return d


@dataclass(frozen=True)
class ModelsFile:
    path: Path
    schema: int
    verified: str
    sets: dict[str, str]
    models: tuple[ModelSpec, ...] = field(default_factory=tuple)

    def get(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise ConfigError(f"unknown model id {model_id!r}; known: {', '.join(self.ids)}")

    @property
    def ids(self) -> list[str]:
        return [m.id for m in self.models]

    def select(self, selector: str | None) -> list[ModelSpec]:
        """Resolve a selector into models, keeping file order.

        ``None``/``"all"`` selects everything; a set name (e.g. ``ci``) selects its members;
        otherwise a comma-separated list of ids and/or set names.
        """
        if selector is None or selector.strip() in ("", "all"):
            return list(self.models)
        wanted: set[str] = set()
        for token in (t.strip() for t in selector.split(",")):
            if not token:
                continue
            if token == "all":
                wanted.update(self.ids)
            elif token in self.sets:
                wanted.update(m.id for m in self.models if token in m.sets)
            elif token in self.ids:
                wanted.add(token)
            else:
                raise ConfigError(
                    f"{token!r} is neither a model id nor a set; "
                    f"sets: {', '.join(sorted(self.sets))}; ids: {', '.join(self.ids)}"
                )
        return [m for m in self.models if m.id in wanted]


def _expect_keys(where: str, table: dict[str, Any], required: set[str], optional: set[str]):
    missing = required - table.keys()
    if missing:
        raise ConfigError(f"{where}: missing key(s) {', '.join(sorted(missing))}")
    unknown = table.keys() - required - optional
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")


def _str(where: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _pos_int(where: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{where}: expected a positive integer, got {value!r}")
    return value


def _parse_ollama(where: str, t: Any) -> OllamaSpec:
    if not isinstance(t, dict):
        raise ConfigError(f"{where}: expected a table")
    _expect_keys(where, t, {"tag"}, {"model_digest", "size"})
    tag = _str(f"{where}.tag", t["tag"])
    if not _OLLAMA_TAG_RE.match(tag):
        raise ConfigError(
            f"{where}.tag: {tag!r} must be an explicit `name:tag` (default tags hide the quant)"
        )
    digest = t.get("model_digest")
    if digest is not None and not _DIGEST_RE.match(digest):
        raise ConfigError(f"{where}.model_digest: expected 'sha256:<64 hex>', got {digest!r}")
    size = _pos_int(f"{where}.size", t["size"]) if "size" in t else None
    return OllamaSpec(tag=tag, model_digest=digest, size=size)


def _parse_gguf(where: str, t: Any) -> GgufSpec:
    if not isinstance(t, dict):
        raise ConfigError(f"{where}: expected a table")
    _expect_keys(where, t, {"repo", "revision", "file", "sha256", "size"}, set())
    repo = _str(f"{where}.repo", t["repo"])
    if not _REPO_RE.match(repo):
        raise ConfigError(f"{where}.repo: expected 'owner/name', got {repo!r}")
    revision = _str(f"{where}.revision", t["revision"])
    if not _COMMIT_RE.match(revision):
        raise ConfigError(f"{where}.revision: pin a 40-hex commit, not {revision!r}")
    file = _str(f"{where}.file", t["file"])
    if not file.endswith(".gguf") or "/" in file or file.startswith("."):
        raise ConfigError(f"{where}.file: expected a plain '*.gguf' file name, got {file!r}")
    sha = _str(f"{where}.sha256", t["sha256"])
    if not _SHA256_RE.match(sha):
        raise ConfigError(f"{where}.sha256: expected 64 lowercase hex characters")
    return GgufSpec(repo, revision, file, sha, _pos_int(f"{where}.size", t["size"]))


def _parse_mlx(where: str, t: Any) -> MlxSpec:
    if not isinstance(t, dict):
        raise ConfigError(f"{where}: expected a table")
    _expect_keys(where, t, {"repo"}, {"revision"})
    repo = _str(f"{where}.repo", t["repo"])
    if not _REPO_RE.match(repo):
        raise ConfigError(f"{where}.repo: expected 'owner/name', got {repo!r}")
    revision = t.get("revision")
    if revision is not None and not _COMMIT_RE.match(revision):
        raise ConfigError(f"{where}.revision: pin a 40-hex commit, not {revision!r}")
    return MlxSpec(repo=repo, revision=revision)


def _parse_model(i: int, t: Any, set_names: set[str]) -> ModelSpec:
    where = f"models[{i}]"
    if not isinstance(t, dict):
        raise ConfigError(f"{where}: expected a table")
    _expect_keys(
        where,
        t,
        {"id", "name", "params_b", "quant", "license", "sets"},
        {"ollama", "gguf", "mlx", "notes"},
    )
    mid = _str(f"{where}.id", t["id"])
    if not _ID_RE.match(mid):
        raise ConfigError(f"{where}.id: {mid!r} must be lowercase letters, digits, '.' or '-'")
    where = f"model {mid!r}"
    params = t["params_b"]
    if isinstance(params, bool) or not isinstance(params, int | float) or not 0 < params <= 1000:
        raise ConfigError(f"{where}.params_b: expected a number of billions, got {params!r}")
    sets = t["sets"]
    if not isinstance(sets, list) or not all(isinstance(s, str) for s in sets):
        raise ConfigError(f"{where}.sets: expected a list of set names")
    for s in sets:
        if s not in set_names:
            raise ConfigError(f"{where}.sets: {s!r} is not declared in [sets]")
    spec = ModelSpec(
        id=mid,
        name=_str(f"{where}.name", t["name"]),
        params_b=float(params),
        quant=_str(f"{where}.quant", t["quant"]),
        license=_str(f"{where}.license", t["license"]),
        sets=tuple(sets),
        ollama=_parse_ollama(f"{where}.ollama", t["ollama"]) if "ollama" in t else None,
        gguf=_parse_gguf(f"{where}.gguf", t["gguf"]) if "gguf" in t else None,
        mlx=_parse_mlx(f"{where}.mlx", t["mlx"]) if "mlx" in t else None,
        notes=t.get("notes", ""),
    )
    if spec.ollama is None and spec.gguf is None and spec.mlx is None:
        raise ConfigError(f"{where}: needs at least one of [ollama], [gguf], [mlx]")
    return spec


def parse_models(data: dict[str, Any], path: Path | str = "<memory>") -> ModelsFile:
    path = Path(path)
    _expect_keys(str(path), data, {"schema", "models"}, {"verified", "sets"})
    if data["schema"] != SCHEMA_VERSION:
        raise ConfigError(f"{path}: schema {data['schema']!r} unsupported (want {SCHEMA_VERSION})")
    sets = data.get("sets", {})
    if not isinstance(sets, dict) or not all(isinstance(v, str) for v in sets.values()):
        raise ConfigError(f"{path}: [sets] must map set names to descriptions")
    if "all" in sets:
        raise ConfigError(f"{path}: 'all' is reserved and cannot be declared in [sets]")
    raw_models = data["models"]
    if not isinstance(raw_models, list) or not raw_models:
        raise ConfigError(f"{path}: [[models]] must contain at least one entry")
    models = tuple(_parse_model(i, m, set(sets)) for i, m in enumerate(raw_models))
    seen: set[str] = set()
    for m in models:
        if m.id in seen:
            raise ConfigError(f"{path}: duplicate model id {m.id!r}")
        seen.add(m.id)
    return ModelsFile(
        path=path,
        schema=data["schema"],
        verified=str(data.get("verified", "")),
        sets=dict(sets),
        models=models,
    )


def load_models(path: Path | str) -> ModelsFile:
    path = Path(path)
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"models file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    return parse_models(data, path)
