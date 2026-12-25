"""Prompt syntax of the DiT families: ``\\(`` and ``\\)`` are plain parentheses, and on
Anima ``(text:1.3)`` weighs its text.

Unlike the CLIP path's :func:`~diffucore.conditioning.parse_prompt_attention`, bare
parentheses stay text: danbooru names are full of them (``jean (genshin impact)``).
Other backslashes do too (``>\\\\<`` and ``\\m/`` are tags).
"""

from __future__ import annotations

import re
from typing import NamedTuple

# No space or comma before the colon, so ":3" the emoticon is not a weight.
_WEIGHT = re.compile(r"(?<=[^\s,:]):\s*(\d+\.?\d*|\.\d+)\s*$")
# Above this it is a clock or a ratio, not a weight.
MAX_WEIGHT = 3.0


class Group(NamedTuple):
    """``(text:weight)`` in a prompt: indices of its ``(``, last ``:`` and ``)``."""
    open: int
    colon: int
    close: int
    weight: float


def unescape_parens(prompt: str) -> str:
    return prompt.replace("\\(", "(").replace("\\)", ")")


def weighted_groups(prompt: str) -> list[Group]:
    """Every ``(text:weight)`` in ``prompt``, inner ones first."""
    groups, stack, i = [], [], 0
    while i < len(prompt):
        c = prompt[i]
        if c == "\\" and prompt[i + 1:i + 2] in ("(", ")"):
            i += 1
        elif c == "(":
            stack.append(i)
        elif c == ")" and stack:
            start = stack.pop()
            m = _WEIGHT.search(prompt, start + 1, i)
            if (m and float(m.group(1)) <= MAX_WEIGHT
                    and any(ch.isalpha() for ch in prompt[start + 1:m.start()])):
                groups.append(Group(start, m.start(), i, float(m.group(1))))
        i += 1
    return groups


def parse_emphasis(prompt: str) -> tuple[str, list[float]]:
    """``(text, weight of every character)``: the prompt without its syntax. Nested
    weights multiply."""
    weights = [1.0] * len(prompt)
    keep = [not (c == "\\" and prompt[i + 1:i + 2] in ("(", ")")) for i, c in enumerate(prompt)]
    for g in weighted_groups(prompt):
        keep[g.open] = False
        keep[g.colon:g.close + 1] = [False] * (g.close + 1 - g.colon)
        for i in range(g.open, g.close):
            weights[i] *= g.weight
    return ("".join(c for c, k in zip(prompt, keep) if k),
            [w for w, k in zip(weights, keep) if k])


def token_weights(offsets: list[tuple[int, int]], weights: list[float]) -> list[float]:
    """Per-token weights from the tokenizer's character offsets: a token takes its last
    character's, since a leading space belongs to the text before it."""
    return [weights[end - 1] if end > start else 1.0 for start, end in offsets]
