"""Prompt syntax of the DiT families: escaped parentheses and Anima's (text:1.3) weights."""

from __future__ import annotations

import pytest
import torch

from diffucore.conditioning.anima_tokenizer import AnimaTokenizer
from diffucore.conditioning.emphasis import parse_emphasis
from diffucore.conditioning.krea2_tokenizer import Krea2Tokenizer
from diffucore.conditioning.moss_tokenizer import MossTokenizer
from diffucore.conditioning.z_image_tokenizer import ZImageTokenizer


@pytest.mark.parametrize("prompt, text, weighted", [
    ("(red eyes:1.3), cat", "red eyes, cat", {"red eyes": 1.3}),
    ("((a cat:1.2), hat:1.5) x", "a cat, hat x", {"a cat": 1.8, "hat": 1.5}),
    (r"(jean \(genshin impact\):0.8), hat", "jean (genshin impact), hat", {"jean (genshin impact)": 0.8}),
])
def test_weights_cover_their_text(prompt, text, weighted):
    out, w = parse_emphasis(prompt)
    assert out == text and len(w) == len(text)
    for piece, weight in weighted.items():
        i = out.index(piece)
        assert w[i:i + len(piece)] == pytest.approx([weight] * len(piece))
    assert w[-1] == 1.0 or out.endswith(tuple(weighted))


@pytest.mark.parametrize("prompt", [
    "jean (genshin impact), smile", "(smile, :3)", "(:3)", "(aspect ratio 16:9)", "(meet at 12:30)",
    r">\\<, \m/, \o/", "(unclosed:1.2", "unopened:1.2)", "",
])
def test_text_that_only_looks_like_syntax_is_kept(prompt):
    assert parse_emphasis(prompt) == (prompt, [1.0] * len(prompt))


@pytest.mark.parametrize("tokenizer", [AnimaTokenizer, Krea2Tokenizer, MossTokenizer, ZImageTokenizer])
def test_escaped_parens_tokenize_as_plain_ones(tokenizer):
    ids = lambda tok: tok.qwen_ids if hasattr(tok, "qwen_ids") else tok.ids
    tok = tokenizer()
    assert torch.equal(ids(tok(r"jean \(genshin impact\), hat")), ids(tok("jean (genshin impact), hat")))


def test_anima_weights_follow_the_t5_tokens():
    tok = AnimaTokenizer()
    plain, weighted = tok("1girl, red scarf, hat"), tok("1girl, (red scarf:1.5), hat")
    assert plain.t5_weights is None
    assert torch.equal(plain.t5_ids, weighted.t5_ids) and torch.equal(plain.qwen_ids, weighted.qwen_ids)
    tokens = tok._t5.encode("1girl, red scarf, hat").tokens
    w = weighted.t5_weights
    assert w.shape == (1, len(tokens), 1)
    assert [t for t, x in zip(tokens, w.flatten().tolist()) if x == 1.5] == ["▁red", "▁scarf"]
