"""A tiny stand-in for ``llama-server`` and ``ollama serve`` used by the end-to-end test.

It speaks just enough of each API (same field names as the real servers, see the runtime
modules) to drive the real runner: health checks, streaming generation with server timings,
and the metadata endpoints read by ``describe``. Generation is deterministic in the prompt, so
both "runtimes" produce the same text for the same input. Each server keeps one slot's previous
prompt and reports the reused prefix as cached tokens: llama-server mode honours
``cache_prompt``, Ollama mode always caches.

    fake_server.py --version                       -> llama-server style version text
    fake_server.py --model F --port P [...]        -> llama-server mode
    fake_server.py serve                           -> ollama mode (port from OLLAMA_HOST)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

FAKE_DIGEST = "ab" * 32
TOKEN_DELAY_S = 0.002


def tokens_for(prompt: str, n: int) -> list[str]:
    seed = sum(prompt.encode()) % 89
    return [f" t{(seed + i) % 97}" for i in range(n)]


def arg_value(argv: list[str], flag: str, default: str | None = None) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else default


def cached_tokens(previous: list[str], words: list[str], cache_prompt: bool) -> int:
    """Prompt tokens reused from the previous request, the way llama-server's slot counts them.

    A "token" is BOS plus one per word. With ``cache_prompt`` the common prefix is reused, minus
    one on a full match (logits need one evaluated token); without it nothing is reused.
    """
    if not cache_prompt or not previous:
        return 0
    common = 0
    for a, b in zip(previous, words, strict=False):
        if a != b:
            break
        common += 1
    reused = 1 + common  # BOS
    return reused - 1 if common == len(words) else reused


class Handler(BaseHTTPRequestHandler):
    mode = "llamacpp"
    model_path = ""
    last_words: ClassVar[list[str]] = []  # the one slot's previous prompt

    def log_message(self, *args: object) -> None:  # keep test output quiet
        pass

    def _json(self, obj: object, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n) or b"{}")

    def _stream_start(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.end_headers()

    def _send(self, text: str) -> None:
        self.wfile.write(text.encode())
        self.wfile.flush()

    # -- GET ----------------------------------------------------------------------------------
    def do_GET(self) -> None:
        if self.mode == "llamacpp":
            if self.path == "/health":
                return self._json({"status": "ok"})
            if self.path == "/props":
                return self._json(
                    {
                        "build_info": "b0-fake",
                        "default_generation_settings": {"n_ctx": 4096},
                        "total_slots": 1,
                        "model_path": self.model_path,
                        "model_ftype": "Q4_K - Medium",
                    }
                )
        else:
            if self.path == "/api/version":
                return self._json({"version": "0.0.0-fake"})
            if self.path == "/api/tags":
                return self._json(
                    {"models": [{"name": "fake:q4", "model": "fake:q4", "digest": "cd" * 32}]}
                )
            if self.path == "/api/ps":
                return self._json({"models": [{"name": "fake:q4", "size": 1, "size_vram": 0}]})
        return self._json({"error": "not found"}, 404)

    # -- POST ---------------------------------------------------------------------------------
    def do_POST(self) -> None:
        req = self._body()
        if self.mode == "llamacpp" and self.path == "/completion":
            return self._completion(req)
        if self.mode == "ollama" and self.path == "/api/show":
            if req.get("model") != "fake:q4":
                return self._json({"error": "model not found"}, 404)
            return self._json(
                {
                    "details": {"quantization_level": "Q4_K_M"},
                    "modelfile": f"# generated\nFROM /models/blobs/sha256-{FAKE_DIGEST}\n",
                }
            )
        if self.mode == "ollama" and self.path == "/api/generate":
            return self._generate(req)
        return self._json({"error": "not found"}, 404)

    def _reuse(self, prompt: str, cache_prompt: bool) -> tuple[int, int]:
        """``(prompt tokens, cached tokens)``; the slot then holds this prompt."""
        words = prompt.split()
        cache_n = cached_tokens(Handler.last_words, words, cache_prompt)
        Handler.last_words = words
        return len(words) + 1, cache_n

    def _completion(self, req: dict) -> None:
        prompt, n = req["prompt"], int(req["n_predict"])
        n_prompt, cache_n = self._reuse(prompt, req.get("cache_prompt", True))
        self._stream_start("text/event-stream")
        self._send(":\n\n")
        for i, tok in enumerate(tokens_for(prompt, n)):
            time.sleep(TOKEN_DELAY_S)
            event = {
                "index": 0,
                "content": tok,
                "tokens": [i],
                "stop": False,
                "id_slot": 0,
                "tokens_predicted": i + 1,
                "tokens_evaluated": n_prompt,
            }
            self._send(f"data: {json.dumps(event)}\n\n")
        final = {
            "index": 0, "content": "", "tokens": [], "id_slot": 0, "stop": True,
            "tokens_predicted": n, "tokens_evaluated": n_prompt, "stop_type": "limit",
            "timings": {"cache_n": cache_n, "prompt_n": n_prompt - cache_n,
                        "prompt_ms": 0.5 * n_prompt, "predicted_n": n, "predicted_ms": 1.0 * n},
        }  # fmt: skip
        self._send(f"data: {json.dumps(final)}\n\n")

    def _generate(self, req: dict) -> None:
        prompt = req["prompt"]
        n = int(req.get("options", {}).get("num_predict", 8))
        n_prompt, cache_n = self._reuse(prompt, True)  # Ollama always caches
        self._stream_start("application/x-ndjson")
        for tok in tokens_for(prompt, n):
            time.sleep(TOKEN_DELAY_S)
            self._send(json.dumps({"model": "fake:q4", "response": tok, "done": False}) + "\n")
        final = {
            "model": "fake:q4", "response": "", "done": True, "done_reason": "length",
            "total_duration": 9_000_000, "load_duration": 1_000_000,
            "prompt_eval_count": n_prompt, "prompt_eval_cached_count": cache_n,
            "prompt_eval_duration": int(0.5e6 * n_prompt),
            "eval_count": n, "eval_duration": int(1e6 * n),
        }  # fmt: skip
        self._send(json.dumps(final) + "\n")


def main(argv: list[str]) -> int:
    if "--version" in argv:
        print("version: 0.0.0 (build 0, commit fake)\nbuilt with test for test", file=sys.stderr)
        return 0
    if argv and argv[0] == "serve":
        Handler.mode = "ollama"
        port = int(os.environ["OLLAMA_HOST"].rsplit(":", 1)[1])
        # Stand-in for the inference child process Ollama starts.
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    else:
        Handler.mode = "llamacpp"
        Handler.model_path = arg_value(argv, "--model", "") or ""
        port = int(arg_value(argv, "--port", "0") or 0)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
