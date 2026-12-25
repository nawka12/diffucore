"""Prompt X-ray: splitting the prompt, normalising the maps, and the full pass on a
stub model whose x0 is a sum of per-tag patches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from diffucore.pipelines import prompt_xray as px
from diffucore.pipelines.prompt_xray import PromptXray, _regions, _without, anima_prompt_xray, prompt_spans
from diffucore.runtime import DevicePolicy


def _pieces(prompt):
    return [prompt[a:b] for a, b in prompt_spans(prompt)]


@pytest.mark.parametrize("prompt, pieces", [
    ("1girl, red scarf,, moon,", ["1girl", "red scarf", "moon"]),
    ("A cat sits. It holds a 1.5 m sword!\nrain", ["A cat sits", "It holds a 1.5 m sword", "rain"]),
    ("猫、傘。夜", ["猫", "傘", "夜"]),
    (" , \n", []),
    ("moon", ["moon"]),
    ("cat, (red scarf, moon:1.3), jean \\(genshin impact\\)", ["cat", "(red scarf, moon:1.3)", "jean \\(genshin impact\\)"]),
])
def test_prompt_spans(prompt, pieces):
    assert _pieces(prompt) == pieces


@pytest.mark.parametrize("i, left", [(0, "b, c."), (1, "a, c."), (2, "a, b.")])
def test_without_drops_one_piece_and_its_separator(i, left):
    prompt = "a, b, c."
    assert _without(prompt, prompt_spans(prompt), i) == left


def test_without_the_only_piece():
    assert _without("moon", prompt_spans("moon"), 0) == ""


@pytest.mark.parametrize("prompt, strong, left", [
    ("masterpiece, moon, solo, cat,", {"moon", "cat"}, "moon, cat,"),
    ("masterpiece, best quality. A keeper stands. He waves.\nGulls circle.",
     {"A keeper stands", "Gulls circle"}, "A keeper stands. Gulls circle."),
    ("moon, cat", {"moon", "cat"}, "moon, cat"),
    ("solo, safe", set(), ""),
])
def test_trimmed_drops_every_weak_piece(prompt, strong, left):
    tags = _pieces(prompt)
    x = PromptXray(prompt, tags, [9.0 if t in strong else 1.0 for t in tags], torch.zeros(len(tags), 1, 1))
    assert x.trimmed == left


def test_regions_cancel_what_any_edit_stirs():
    """An unstable corner that every edit moves must not count as a tag's region."""
    noise = torch.full((16, 16), 1e-4)
    noise[:6, :6] = 1.0
    tag = noise.clone()
    tag[10:, 10:] = 4.0
    strength, regions = _regions(torch.stack([tag, noise]), torch.stack([noise, noise]))
    assert strength[0] > px.WEAK_STRENGTH > strength[1]
    assert regions.shape == (2, 8, 8)
    assert regions[0, 6:, 6:].min() > 0.9 and regions[0, :3, :3].max() == 0
    assert regions[1].max() == 0


class _Backbone(nn.Module):
    """v moves by 1 in a tag's patch when the tag is in the prompt, plus a faint wobble
    keyed to the exact text."""
    PATCH = {"moon": (slice(0, 8), slice(0, 8)), "cat": (slice(20, 28), slice(30, 40))}

    def __init__(self):
        super().__init__()
        self.calls = 0

    def preprocess_text_embeds(self, hidden, t5_ids, t5xxl_weights=None):
        return hidden

    def forward(self, x, t, ctx):
        self.calls += 1
        text = "".join(map(chr, ctx[0, :, 0].int().tolist()))
        v = torch.zeros_like(x)
        gen = torch.Generator().manual_seed(sum(map(ord, text)))
        v += 0.01 * torch.randn(x.shape, generator=gen)
        for tag, (r, c) in self.PATCH.items():
            if tag in text:
                v[..., r, c] += 1.0
        return v


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, ids, attention_mask=None):
        return ids[..., None].float()


class _VAE(nn.Module):
    def encode(self, x):
        return torch.zeros(1, 16, x.shape[-2] // 8, x.shape[-1] // 8)

    def process_in(self, z):
        return z


def _stub(**policy):
    def tokenizer(p):
        ids = torch.tensor([[ord(c) for c in p] or [0]])
        return SimpleNamespace(qwen_ids=ids, qwen_mask=torch.ones_like(ids), t5_ids=ids, t5_weights=None)
    return SimpleNamespace(
        policy=DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32, **policy),
        tokenizer=tokenizer, text_encoder=_Encoder(), vae=_VAE(), backbone=_Backbone())


def test_xray_finds_each_tags_patch():
    model, ticks = _stub(), []
    x = anima_prompt_xray(model, Image.new("RGB", (1024, 1024)), "moon, solo, cat",
                          progress_callback=lambda i, n: ticks.append((i, n)))
    assert x.tags == ["moon", "solo", "cat"]
    assert x.weak == [False, True, False]
    # Never above the half-size budget, on the 32 px token grid.
    _, h, w = x.regions.shape
    assert h == w and (h * 16) * (w * 16) <= 1.05 * 768 * 512
    assert x.regions[0, :4, :4].min() > 0.5 and x.regions[0, 8:, 8:].max() < 0.2
    assert x.regions[2, 11:13, 16:19].min() > 0.5 and x.regions[2, :8, :8].max() < 0.2
    # Full prompt + 2 meaningless edits + one per tag, at each of three σ.
    assert model.backbone.calls == 3 * 6 and ticks[-1] == (18, 18)


def test_xray_reraises_a_cancel_from_progress():
    class Stop(Exception):
        pass

    def stop(i, n):
        raise Stop
    with pytest.raises(Stop):
        anima_prompt_xray(_stub(), Image.new("RGB", (512, 512)), "moon", progress_callback=stop)


@pytest.mark.parametrize("flag", ["cuda_graphs", "compile"])
def test_xray_refuses_fixed_shape_models(flag):
    with pytest.raises(ValueError, match="Reload the model"):
        anima_prompt_xray(_stub(**{flag: True}), Image.new("RGB", (512, 512)), "moon")


def test_xray_needs_a_prompt():
    with pytest.raises(ValueError, match="needs a prompt"):
        anima_prompt_xray(_stub(), Image.new("RGB", (512, 512)), " , ")
