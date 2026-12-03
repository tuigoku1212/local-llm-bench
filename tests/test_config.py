"""models.toml validation, plus checks that the shipped models file is internally consistent."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from llmbench.config import ConfigError, load_models, parse_models

REPO_MODELS = Path(__file__).resolve().parent.parent / "models.toml"

VALID = {
    "schema": 1,
    "verified": "2026-12-03",
    "sets": {"ci": "small", "big": "large"},
    "models": [
        {
            "id": "tiny-1b",
            "name": "Tiny 1B",
            "params_b": 1.0,
            "quant": "Q4_K_M",
            "license": "mit",
            "sets": ["ci"],
            "ollama": {"tag": "tiny:1b-q4_K_M", "model_digest": "sha256:" + "a" * 64},
            "gguf": {
                "repo": "someone/Tiny-1B-GGUF",
                "revision": "0" * 40,
                "file": "Tiny-1B-Q4_K_M.gguf",
                "sha256": "b" * 64,
                "size": 123,
            },
        },
        {
            "id": "big-3b",
            "name": "Big 3B",
            "params_b": 3,
            "quant": "Q4_K_M",
            "license": "mit",
            "sets": ["big"],
            "mlx": {"repo": "mlx-community/Big-3B-4bit"},
        },
    ],
}


def mutated(fn):
    data = copy.deepcopy(VALID)
    fn(data)
    return data


def test_valid_file_parses_and_selects():
    mf = parse_models(VALID)
    assert mf.ids == ["tiny-1b", "big-3b"]
    assert [m.id for m in mf.select("ci")] == ["tiny-1b"]
    assert [m.id for m in mf.select("all")] == ["tiny-1b", "big-3b"]
    assert [m.id for m in mf.select(None)] == ["tiny-1b", "big-3b"]
    assert [m.id for m in mf.select("big-3b, ci")] == ["tiny-1b", "big-3b"]  # file order
    g = mf.get("tiny-1b").gguf
    assert g is not None
    base = "https://huggingface.co/someone/Tiny-1B-GGUF/resolve"
    assert g.url == f"{base}/{'0' * 40}/Tiny-1B-Q4_K_M.gguf"
    assert mf.get("tiny-1b").to_dict()["gguf"]["url"] == g.url


def test_unknown_selector_and_id():
    mf = parse_models(VALID)
    with pytest.raises(ConfigError, match="neither a model id nor a set"):
        mf.select("nope")
    with pytest.raises(ConfigError, match="unknown model id"):
        mf.get("nope")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema=2), "schema"),
        (lambda d: d["models"][0].update(colour="red"), "unknown key"),
        (lambda d: d["models"][0].pop("license"), "missing key"),
        (lambda d: d["models"][0].update(id="Tiny 1B"), "lowercase"),
        (lambda d: d["models"][1].update(id="tiny-1b"), "duplicate"),
        (lambda d: d["models"][0].update(sets=["nightly"]), "not declared"),
        (lambda d: d["models"][0].update(params_b="1B"), "params_b"),
        (lambda d: d["models"][0]["ollama"].update(tag="tiny"), "explicit"),
        (lambda d: d["models"][0]["ollama"].update(model_digest="abc"), "sha256:"),
        (lambda d: d["models"][0]["gguf"].update(revision="main"), "40-hex"),
        (lambda d: d["models"][0]["gguf"].update(sha256="XYZ"), "64 lowercase hex"),
        (lambda d: d["models"][0]["gguf"].update(file="../evil.gguf"), "plain"),
        (lambda d: d["models"][0]["gguf"].update(size=0), "positive integer"),
        (lambda d: d["models"][0]["gguf"].update(repo="no-owner"), "owner/name"),
        (lambda d: d["models"][1].pop("mlx"), "at least one"),
        (lambda d: d["sets"].update(all="everything"), "reserved"),
        (lambda d: d.update(models=[]), "at least one entry"),
    ],
)
def test_invalid_files_are_rejected(change, message):
    with pytest.raises(ConfigError, match=message):
        parse_models(mutated(change))


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_models(tmp_path / "missing.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("schema = [\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_models(bad)


# ------------------------------------------------------------------- the shipped models.toml


def test_repo_models_file_is_valid_and_complete():
    mf = load_models(REPO_MODELS)
    assert len(mf.models) >= 6
    ci = mf.select("ci")
    assert len(ci) >= 6
    for m in mf.models:
        # Both CI runtimes need an explicit, pinned artefact for every model.
        assert m.ollama is not None and m.gguf is not None, m.id
        assert m.ollama.model_digest is not None, m.id
        assert m.quant == "Q4_K_M"
        assert m.ollama.tag.lower().endswith("q4_k_m"), m.id
        assert "q4_k_m" in m.gguf.file.lower(), m.id
        assert 0.4 <= m.params_b <= 4.0, m.id


def test_repo_models_gguf_sizes_track_ollama_blobs():
    """Both sides should load (nearly) the same Q4_K_M tensor mix.

    Most pairs differ by a few hundred bytes of GGUF metadata; gemma3-4b is the documented
    0.37% outlier. A wrong file (Q8_0, a different conversion's type mix) is off by 10% or more.
    """
    for m in load_models(REPO_MODELS).models:
        assert m.ollama is not None and m.gguf is not None and m.ollama.size
        rel = abs(m.gguf.size - m.ollama.size) / m.ollama.size
        assert rel < 0.005, f"{m.id}: {m.gguf.size} vs {m.ollama.size}"


def test_smollm2_is_a_byte_identical_control():
    m = load_models(REPO_MODELS).get("smollm2-1.7b")
    assert m.ollama is not None and m.gguf is not None
    assert m.ollama.model_digest == f"sha256:{m.gguf.sha256}"
