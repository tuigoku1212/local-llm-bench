"""Stream/metrics parsing for each runtime, against fixtures shaped like the documented payloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from llmbench.runtimes.base import Measurement, StreamError, sse_data
from llmbench.runtimes.llamacpp import (
    LlamaCppParser,
    parse_build_number,
    version_lines,
)
from llmbench.runtimes.mlx import MlxParser
from llmbench.runtimes.ollama import OllamaParser, blob_digest_from_modelfile, parse_version

FIXTURES = Path(__file__).parent / "fixtures"
T0, DT = 0.25, 0.015


def feed_fixture(parser, name: str) -> list[tuple[str, float]]:
    """Feed every line with a synthetic arrival time T0 + i*DT; return (line, time) pairs."""
    fed = []
    for i, line in enumerate((FIXTURES / name).read_text().splitlines()):
        t = T0 + i * DT
        parser.feed(line, t)
        fed.append((line, t))
    return fed


def content_times(fed: list[tuple[str, float]], marker: str) -> list[float]:
    return [t for line, t in fed if marker in line]


# ---------------------------------------------------------------------------------- Ollama


def test_ollama_stream_metrics():
    p = OllamaParser()
    fed = feed_fixture(p, "ollama_generate_stream.ndjson")
    m = p.finish(0.6)
    times = content_times(fed, '"done":false')
    assert m.metrics_source == "server"
    assert m.ttft_s == pytest.approx(times[0])
    assert m.last_token_t == pytest.approx(times[-1])
    assert m.e2e_s == 0.6
    assert m.text == " Choose a sunny, open spot for the"
    assert m.n_chunks == 8
    assert m.prompt_tokens == 60
    assert m.prompt_tokens_cached == 1
    assert m.prompt_tokens_evaluated == 59
    assert m.prompt_eval_s == pytest.approx(0.354)
    assert m.prompt_tps == pytest.approx(59 / 0.354)
    assert m.gen_tokens == 8
    assert m.decode_s == pytest.approx(0.121)
    assert m.decode_tps == pytest.approx(8 / 0.121)
    assert m.client_decode_tps == pytest.approx(7 / (times[-1] - times[0]))
    assert m.stop_reason == "length"
    assert m.load_s == pytest.approx(0.031044208)
    assert m.server_metrics["eval_duration"] == 121000000


def test_ollama_without_cached_count_uses_prompt_eval_count():
    p = OllamaParser()
    p.feed('{"response":"x","done":false}', 0.1)
    p.feed(
        '{"response":"","done":true,"prompt_eval_count":40,"prompt_eval_duration":200000000,'
        '"eval_count":1,"eval_duration":10000000,"done_reason":"stop"}',
        0.2,
    )
    m = p.finish(0.2)
    assert m.prompt_tokens_cached is None
    assert m.prompt_tokens_evaluated == 40
    assert m.prompt_tps == pytest.approx(200.0)
    assert m.stop_reason == "stop"


def test_ollama_error_line_raises():
    p = OllamaParser()
    with pytest.raises(StreamError, match="not found"):
        p.feed('{"error":"model \\"nope:1b\\" not found, try pulling it first"}', 0.1)


def test_ollama_truncated_stream_raises():
    p = OllamaParser()
    p.feed('{"response":"Hi","done":false}', 0.1)
    with pytest.raises(StreamError, match="done=true"):
        p.finish(0.2)


def test_ollama_blank_lines_ignored_and_bad_json_raises():
    p = OllamaParser()
    p.feed("   ", 0.1)
    with pytest.raises(StreamError, match="not JSON"):
        p.feed("{oops", 0.2)


def test_ollama_helpers():
    mf = "# Modelfile\nFROM /root/.ollama/models/blobs/sha256-" + "a" * 64 + "\nTEMPLATE x\n"
    assert blob_digest_from_modelfile(mf) == "sha256:" + "a" * 64
    mf_colon = "FROM /Users/x/.ollama/models/blobs/sha256:" + "b" * 64
    assert blob_digest_from_modelfile(mf_colon) == "sha256:" + "b" * 64
    assert blob_digest_from_modelfile("FROM llama3.2") is None
    text = (
        "Warning: could not connect to a running Ollama instance\n"
        "Warning: client version is 0.40.19"
    )
    assert parse_version(text) == "0.40.19"
    assert parse_version("ollama version is 0.40.19") == "0.40.19"


# ------------------------------------------------------------------------------- llama.cpp


def test_llamacpp_stream_metrics():
    p = LlamaCppParser()
    fed = feed_fixture(p, "llamacpp_completion_stream.sse")
    m = p.finish(0.7)
    times = content_times(fed, '"stop":false')
    assert m.ttft_s == pytest.approx(times[0])  # the ":" ping line does not count
    assert m.last_token_t == pytest.approx(times[-1])
    assert m.text == " Choose a sunny, open spot for the"
    assert m.prompt_tokens == 60
    assert m.prompt_tokens_cached == 1
    assert m.prompt_eval_s == pytest.approx(0.348112)
    assert m.prompt_tps == pytest.approx(59 / 0.348112)
    assert m.gen_tokens == 8
    assert m.decode_s == pytest.approx(0.1184)
    assert m.decode_tps == pytest.approx(8 / 0.1184)
    assert m.stop_reason == "limit"
    assert m.server_metrics["tokens_evaluated"] == 60
    assert m.load_s is None


def test_llamacpp_error_event_raises():
    p = LlamaCppParser()
    line = (
        'data: {"error":{"code":400,"message":"the request exceeds the available context size",'
        '"type":"exceed_context_size_error"}}'
    )
    with pytest.raises(StreamError, match="exceeds the available context"):
        p.feed(line, 0.1)


def test_llamacpp_final_without_timings_raises():
    p = LlamaCppParser()
    p.feed('data: {"content":"x","stop":false}', 0.1)
    p.feed('data: {"content":"","stop":true}', 0.2)
    with pytest.raises(StreamError, match="timings"):
        p.finish(0.2)


def test_llamacpp_ignores_done_marker_and_crlf():
    p = LlamaCppParser()
    p.feed('data: {"content":"a","stop":false}\r\n', 0.1)
    p.feed("data: [DONE]", 0.2)
    p.feed(
        'data: {"content":"","stop":true,"stop_type":"eos","tokens_evaluated":5,'
        '"timings":{"prompt_n":5,"prompt_ms":50,"predicted_n":1,"predicted_ms":10}}',
        0.3,
    )
    m = p.finish(0.3)
    assert m.prompt_tokens == 5
    assert m.prompt_tokens_cached is None
    assert m.stop_reason == "eos"


def test_llamacpp_version_helpers():
    new = (
        "load_backend: loaded CPU backend\n"
        "version: 1.1.0 (build 12948, commit 18264f8e)\n"
        "built with GNU 14.2.0 for Linux x86_64"
    )
    assert parse_build_number(new) == 12948
    assert version_lines(new).splitlines()[0].startswith("version: 1.1.0")
    assert "load_backend" not in version_lines(new)
    assert parse_build_number("version: 4567 (abcdef12)") == 4567
    assert parse_build_number("no version here") is None


# ---------------------------------------------------------------------------------- MLX-LM


def test_mlx_stream_is_client_derived():
    p = MlxParser()
    fed = feed_fixture(p, "mlx_completion_stream.sse")
    m = p.finish(0.5)
    times = content_times(fed, '"text_completion"')
    assert p.done
    assert m.metrics_source == "client"
    assert m.n_chunks == 5  # MLX may merge several tokens into one event
    assert m.text == " Choose a sunny, open spot for the"
    assert m.prompt_tokens == 60
    assert m.prompt_tokens_cached == 1
    assert m.prompt_eval_s == pytest.approx(times[0])  # approximated by TTFT
    assert m.gen_tokens == 8
    assert m.decode_tokens == 7
    assert m.decode_s == pytest.approx(times[-1] - times[0])
    assert m.decode_tps == pytest.approx(7 / (times[-1] - times[0]))
    assert m.stop_reason == "length"


def test_mlx_without_usage_raises():
    p = MlxParser()
    p.feed('data: {"choices":[{"index":0,"finish_reason":null,"text":"a"}]}', 0.1)
    with pytest.raises(StreamError, match="usage"):
        p.finish(0.2)


# ---------------------------------------------------------------------------------- shared


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("data: {}", "{}"),
        ("data:{}", "{}"),
        ("data:  x", " x"),
        (":", None),
        (": ping", None),
        ("", None),
        ("event: message", None),
        ("id: 3", None),
    ],
)
def test_sse_data(line, expected):
    assert sse_data(line) == expected


def test_measurement_derived_values_handle_missing_data():
    m = Measurement(metrics_source="server", e2e_s=1.0)
    assert m.prompt_tps is None
    assert m.decode_tps is None
    assert m.client_decode_tps is None
    m = Measurement(metrics_source="server", e2e_s=1.0, prompt_tokens=10, prompt_eval_s=0.0)
    assert m.prompt_tps is None  # zero duration is not a speed
    d = Measurement(
        metrics_source="server",
        e2e_s=2.0,
        prompt_tokens=11,
        prompt_tokens_cached=1,
        prompt_eval_s=0.5,
        gen_tokens=5,
        decode_tokens=5,
        decode_s=0.25,
    ).to_dict()
    assert d["prompt_tokens_evaluated"] == 10
    assert d["prompt_tps"] == pytest.approx(20.0)
    assert d["decode_tps"] == pytest.approx(20.0)
