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

The prompt-cache test (``llmbench run --prompt-cache-test``) does the opposite on purpose: it sends
the long prompt as a shared prefix twice in a row, so the cache has something to reuse (see
``with_shared_prefix``).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources

PROMPT_NAMES = ("short", "long")
# Requests of the prompt-cache test: the first one with a new prefix, then the same prefix again.
PREFIX_PROMPT_NAMES = ("prefix-first", "prefix-repeat")
# What a raw.jsonl row records as ``prompt_cache``. "default": the client did not choose (every
# row of a normal run); "off"/"on": the prompt-cache test chose for that request.
PROMPT_CACHE_MODES = ("default", "off", "on")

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


def with_shared_prefix(
    prefix: str, ending: str, group: int, first_counter: int, counter: int
) -> tuple[str, str]:
    """Return ``(prompt, nonce_word)`` for one request of the prompt-cache test.

    The two requests of a group share everything before the ending: an opening line used by no
    other group (its first word changes from group to group and its number is the group's), then
    ``prefix``. The ending is ``with_nonce(ending, counter)``, so the repeat diverges from the
    first request right after the shared prefix, like a new question after the same system prompt
    and documents. ``first_counter`` is the counter of the group's first request.
    """
    head = f"{nonce_for(first_counter)} copy {group + 1}.\n\n"
    tail, word = with_nonce(ending, counter)
    return f"{head}{prefix.rstrip()}\n\n{tail}", word
