"""Request bodies, server command lines, prompts, settings and system info."""

from __future__ import annotations

from pathlib import Path

import pytest

from llmbench.config import GgufSpec, MlxSpec, ModelSpec, OllamaSpec
from llmbench.prompts import NONCE_WORDS, load_prompts, nonce_for, with_nonce, with_shared_prefix
from llmbench.runner import measured_plan
from llmbench.runtimes import parse_runtime_list
from llmbench.runtimes.base import redact_home
from llmbench.runtimes.llamacpp import LlamaCppRuntime
from llmbench.runtimes.mlx import MlxRuntime
from llmbench.runtimes.ollama import OllamaRuntime, bench_env
from llmbench.settings import BenchSettings
from llmbench.sysinfo import collect_system_info, default_label, parse_cpuinfo, parse_lscpu_model

MODEL = ModelSpec(
    id="tiny-1b",
    name="Tiny",
    params_b=1.0,
    quant="Q4_K_M",
    license="mit",
    sets=("ci",),
    ollama=OllamaSpec(tag="tiny:1b-q4_K_M"),
    gguf=GgufSpec("o/Tiny-GGUF", "0" * 40, "Tiny-Q4_K_M.gguf", "a" * 64, 10),
    mlx=MlxSpec("mlx-community/Tiny-4bit"),
)
SETTINGS = BenchSettings(threads=4, n_predict=128, ctx=4096, batch=512, flash_attn="on")


def test_ollama_request_is_raw_streaming_with_fixed_options():
    path, body = OllamaRuntime().request(MODEL, "Amber copy.\n\nhello", SETTINGS)
    assert path == "/api/generate"
    assert body["raw"] is True and body["stream"] is True
    assert body["model"] == "tiny:1b-q4_K_M"
    assert body["options"] == {
        "temperature": 0.0,
        "seed": 42,
        "num_predict": 128,
        "num_ctx": 4096,
        "num_batch": 512,
        "num_thread": 4,
    }


def test_ollama_server_env_aligns_settings():
    env = bench_env(12345, SETTINGS)
    assert env["OLLAMA_HOST"] == "127.0.0.1:12345"
    assert env["OLLAMA_NUM_PARALLEL"] == "1"
    assert env["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert env["OLLAMA_CONTEXT_LENGTH"] == "4096"
    assert env["OLLAMA_FLASH_ATTENTION"] == "1"
    off = bench_env(1, BenchSettings(flash_attn="off"))
    assert off["OLLAMA_FLASH_ATTENTION"] == "0"


def test_llamacpp_request_forces_length():
    path, body = LlamaCppRuntime().request(MODEL, "x", SETTINGS)
    assert path == "/completion"
    assert body["n_predict"] == 128
    assert body["ignore_eos"] is True
    assert body["temperature"] == 0.0
    assert body["stream"] is True
    assert "cache_prompt" not in body  # same default as Ollama sends (true); nonces defeat it


def test_llamacpp_argv_mirrors_the_ollama_settings(tmp_path):
    rt = LlamaCppRuntime(binary="llama-server", gguf_dir=tmp_path)
    argv = rt.server_argv(MODEL, SETTINGS, 8099)
    joined = " ".join(argv)
    assert str(tmp_path / "tiny-1b" / "Tiny-Q4_K_M.gguf") in joined
    for flag in (
        "--threads 4",
        "--ctx-size 4096",
        "--batch-size 512",
        "--ubatch-size 512",
        "--parallel 1",
        "--flash-attn on",
        "--port 8099",
        "--host 127.0.0.1",
    ):
        assert flag in joined


def test_llamacpp_missing_gguf_is_reported(tmp_path):
    from llmbench.runtimes.base import ModelMissing

    rt = LlamaCppRuntime(gguf_dir=tmp_path)
    with pytest.raises(ModelMissing, match="llmbench fetch"):
        rt.make_server(MODEL, SETTINGS, tmp_path / "log.txt")


def test_mlx_request_asks_for_usage():
    path, body = MlxRuntime().request(MODEL, "x", SETTINGS)
    assert path == "/v1/completions"
    assert body["max_tokens"] == 128
    assert body["stream_options"] == {"include_usage": True}


def test_unsupported_reasons():
    bare = ModelSpec("m", "M", 1.0, "Q4_K_M", "mit", ("ci",), mlx=MlxSpec("a/b"))
    assert OllamaRuntime().unsupported_reason(bare)
    assert LlamaCppRuntime().unsupported_reason(bare)
    assert OllamaRuntime().unsupported_reason(MODEL) is None


def test_parse_runtime_list():
    assert parse_runtime_list("ollama,llamacpp") == ["ollama", "llamacpp"]
    assert parse_runtime_list("llama.cpp, ollama, ollama") == ["llamacpp", "ollama"]
    assert parse_runtime_list("all") == ["ollama", "llamacpp", "mlx"]
    with pytest.raises(ValueError):
        parse_runtime_list("vllm")
    with pytest.raises(ValueError):
        parse_runtime_list(" , ")


def test_prompts_are_fixed_and_shaped_for_continuation():
    short, long = load_prompts()
    assert short.name == "short" and long.name == "long"
    assert 30 <= short.approx_words <= 60
    assert 1100 <= long.approx_words <= 1400
    assert short.text.rstrip().endswith("Step 1:")
    assert long.text.rstrip().endswith("1.")
    assert len(short.sha256) == 64


def test_nonces_change_the_first_token_every_request():
    assert len({w[0] for w in NONCE_WORDS}) == len(NONCE_WORDS)
    for i in range(60):
        assert nonce_for(i)[0] != nonce_for(i + 1)[0]
    text, word = with_nonce("body", 3)
    assert word == NONCE_WORDS[3]
    assert text == f"{word} copy.\n\nbody"


def test_settings_validation():
    assert BenchSettings().validate().threads >= 1
    for bad in (
        {"reps": 0},
        {"warmup": -1},
        {"flash_attn": "auto"},
        {"order": "random"},
        {"parallel": 2},
        {"ctx": 16},
    ):
        with pytest.raises(ValueError):
            BenchSettings(**bad).validate()


def test_redact_home_replaces_home_directory():
    home = str(Path.home())
    data = {"argv": [f"{home}/bin/ollama", "serve"], "path": f"{home}/m.gguf", "n": 3}
    out = redact_home(data)
    assert out == {"argv": ["~/bin/ollama", "serve"], "path": "~/m.gguf", "n": 3}


X86_CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD EPYC 7763 64-Core Processor
flags\t\t: fpu sse2 avx avx2 fma f16c bmi2
processor\t: 1
model name\t: AMD EPYC 7763 64-Core Processor
"""

ARM_CPUINFO = """processor\t: 0
BogoMIPS\t: 2000.00
Features\t: fp asimd evtstrm aes asimddp sve i8mm bf16 sve2
CPU implementer\t: 0x41
CPU part\t: 0xd49
"""


def test_parse_cpuinfo_x86_and_arm():
    x86 = parse_cpuinfo(X86_CPUINFO)
    assert x86["model"] == "AMD EPYC 7763 64-Core Processor"
    assert x86["flags"] == ["avx", "avx2", "fma", "f16c"]
    arm = parse_cpuinfo(ARM_CPUINFO)
    assert arm["model"] is None
    assert arm["flags"] == ["asimd", "asimddp", "i8mm", "bf16", "sve", "sve2"]
    assert arm["arm_id"] == "implementer 0x41 part 0xd49"
    assert parse_lscpu_model("Vendor ID: ARM\nModel name: Neoverse-N2\n") == "Neoverse-N2"
    assert parse_lscpu_model("Model name: -\n") is None


def test_system_info_has_no_identifying_fields():
    info = collect_system_info()
    for key in ("os", "machine", "cpu_logical", "mem_total_bytes", "python"):
        assert key in info
    flat = repr(info).lower()
    assert "hostname" not in flat and "node" not in info
    assert default_label({"os": "Linux", "machine": "x86_64"}) == "linux-x86_64"


def test_llamacpp_request_sets_cache_prompt_only_when_asked():
    rt = LlamaCppRuntime()
    _path, default = rt.request(MODEL, "x", SETTINGS)
    assert "cache_prompt" not in default
    assert rt.request(MODEL, "x", SETTINGS, "default")[1] == default
    assert rt.request(MODEL, "x", SETTINGS, "off")[1] == {**default, "cache_prompt": False}
    assert rt.request(MODEL, "x", SETTINGS, "on")[1] == {**default, "cache_prompt": True}
    with pytest.raises(ValueError, match="prompt_cache"):
        rt.request(MODEL, "x", SETTINGS, "sometimes")


def test_prompt_cache_modes_per_runtime():
    assert LlamaCppRuntime.prompt_cache_modes == ("off", "on")
    assert OllamaRuntime.prompt_cache_modes == ("on",)  # no switch: always on
    assert MlxRuntime.prompt_cache_modes == ()  # nothing verified: the test skips it
    # Runtimes without a switch send the same body whatever the mode.
    for rt in (OllamaRuntime(), MlxRuntime()):
        assert rt.request(MODEL, "x", SETTINGS, "on") == rt.request(MODEL, "x", SETTINGS)


def test_shared_prefix_requests_share_everything_but_the_ending():
    _short, long = load_prompts()
    first, w1 = with_shared_prefix(long.text, "ending", group=0, first_counter=1, counter=1)
    repeat, w2 = with_shared_prefix(long.text, "ending", group=0, first_counter=1, counter=2)
    assert (w1, w2) == (NONCE_WORDS[1], NONCE_WORDS[2])
    assert first.startswith(f"{w1} copy 1.\n\n{long.text}\n\n{w1} copy.\n\nending")
    assert repeat.startswith(f"{w1} copy 1.\n\n{long.text}\n\n{w2} copy.")
    shared = len(f"{w1} copy 1.\n\n{long.text}\n\n")
    assert first[:shared] == repeat[:shared] and first[shared] != repeat[shared]
    # The next group (two requests later) opens with a different first letter and number, and
    # no two groups share an opening line even after the 26 nonce words wrap around.
    nxt, _ = with_shared_prefix(long.text, "ending", group=1, first_counter=3, counter=3)
    assert nxt[0] != first[0]
    heads = {
        with_shared_prefix("p", "e", g, 1 + 2 * g, 1 + 2 * g)[0].split("\n")[0] for g in range(60)
    }
    assert len(heads) == 60


def test_measured_plan_normal_and_prompt_cache_test():
    normal = measured_plan(BenchSettings(reps=2), ["short", "long"], ("off", "on"))
    assert [(p.rep, p.prompt, p.prompt_cache) for p in normal] == [
        (0, "short", "default"),
        (0, "long", "default"),
        (1, "short", "default"),
        (1, "long", "default"),
    ]
    test = BenchSettings(reps=2, prompt_cache_test=True)
    plan = measured_plan(test, ["short", "long"], ("off", "on"))
    assert [(p.rep, p.prompt, p.prompt_cache) for p in plan] == [
        (0, "prefix-first", "off"),
        (0, "prefix-repeat", "off"),
        (0, "prefix-first", "on"),
        (0, "prefix-repeat", "on"),
        (1, "prefix-first", "on"),  # the mode that goes first alternates
        (1, "prefix-repeat", "on"),
        (1, "prefix-first", "off"),
        (1, "prefix-repeat", "off"),
    ]
    assert len(measured_plan(test, ["short", "long"], ("on",))) == 4
    assert measured_plan(test, ["short", "long"], ()) == []


def test_prompt_cache_test_setting_and_cli_option(monkeypatch):
    from llmbench import cli, runner

    assert BenchSettings().prompt_cache_test is False
    assert BenchSettings(prompt_cache_test=True).to_dict()["prompt_cache_test"] is True
    parser = cli.build_parser()
    assert parser.parse_args(["run"]).prompt_cache_test is False
    assert parser.parse_args(["run", "--prompt-cache-test"]).prompt_cache_test is True

    seen = {}

    class FakeRun:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def execute(self):
            return 0

    monkeypatch.setattr(runner, "BenchRun", FakeRun)
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    argv = ["run", "--select", "qwen2.5-0.5b", "--runtime", "llamacpp", "--out", "unused"]
    assert cli.main([*argv, "--no-report", "--prompt-cache-test"]) == 0
    assert seen["settings"].prompt_cache_test is True
    assert cli.main([*argv, "--no-report"]) == 0
    assert seen["settings"].prompt_cache_test is False


def test_llamacpp_extra_args_are_appended_and_validated(tmp_path):
    rt = LlamaCppRuntime(binary="llama-server", gguf_dir=tmp_path)
    settings = BenchSettings(threads=4, llamacpp_extra=("--load-mode", "none", "--cache-ram", "0"))
    argv = rt.server_argv(MODEL, settings.validate(), 8099)
    assert argv[-4:] == ["--load-mode", "none", "--cache-ram", "0"]
    assert rt.server_argv(MODEL, SETTINGS, 8099)[-1] == "--no-webui"
    with pytest.raises(ValueError, match="llamacpp_extra"):
        BenchSettings(llamacpp_extra=("",)).validate()
