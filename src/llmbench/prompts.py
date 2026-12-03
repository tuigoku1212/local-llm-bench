"""Fixed prompts and the per-request nonce that defeats prefix caching.

Both prompts are plain text written as the *start of a document* (the long one ends on "1." in a
list), sent as raw completions with no chat template. That keeps the token sequence identical for
every runtime that shares a tokenizer, and makes an early end-of-sequence unlikely for runtimes
that cannot ignore EOS (Ollama, MLX-LM).

Ollama always asks its llama-server for ``cache_prompt: true`` (ollama ``llm/llama_server.go``),
so repeating an identical prompt would measure the cache, not prompt processing. Every request
therefore starts with a different word whose first letter differs from the previous request's,
which makes the first token after BOS differ and limits any reusable prefix to the BOS token.
Cached tokens are still read back from each server and subtracted before computing prompt tok/s.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources

PROMPT_NAMES = ("short", "long")

# 26 words with distinct first letters; consecutive requests never share a first token.
NONCE_WORDS = (
    "Amber", "Birch", "Cobalt", "Dune", "Ember", "Fjord", "Garnet", "Harbor", "Indigo",
    "Juniper", "Kelp", "Lichen", "Maple", "Nectar", "Onyx", "Pumice", "Quartz", "Russet",
    "Sable", "Tundra", "Umber", "Violet", "Walnut", "Xenon", "Yarrow", "Zephyr",
)  # fmt: skip


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def approx_words(self) -> int:
        return len(self.text.split())


def load_prompt(name: str) -> Prompt:
    if name not in PROMPT_NAMES:
        raise ValueError(f"unknown prompt {name!r}; available: {', '.join(PROMPT_NAMES)}")
    text = resources.files("llmbench.prompt_texts").joinpath(f"{name}.txt").read_text("utf-8")
    return Prompt(name=name, text=text)


def load_prompts(names: tuple[str, ...] = PROMPT_NAMES) -> list[Prompt]:
    return [load_prompt(n) for n in names]


def nonce_for(counter: int) -> str:
    return NONCE_WORDS[counter % len(NONCE_WORDS)]


def with_nonce(text: str, counter: int) -> tuple[str, str]:
    """Return ``(prompt_with_nonce, nonce_word)`` for the ``counter``-th request on a server."""
    word = nonce_for(counter)
    return f"{word} copy.\n\n{text}", word
