"""Prompt X-ray: which part of an image each piece of its prompt is responsible for.

The model looks at the noised image once with the full prompt and once per tag or
clause with that piece deleted. Where its x0 estimate moves is what the piece was
holding in place: a causal reading, unlike a cross-attention map, and it only needs
the forward every sampler already uses.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn.functional as F
from PIL import Image

from ..conditioning.emphasis import weighted_groups
from ..runtime import perf_context, staged
from ._anima import _encode_reference, _qwen_encode, _text_context

if TYPE_CHECKING:
    from ..bundle import ModelBundle

# Commas, newlines and sentence ends (not the dot in "1.5").
_BREAK = re.compile(r"[,，、。\n]|[.!?;](?=\s|$)")

# One noise draw per σ. Below 0.6 the image itself pins x0 and the prompt hardly
# matters; near 1 nothing is localised yet.
_SIGMAS = (0.6, 0.75, 0.88)
# Half of 1024x1536 per side: 4x faster than full size, and the regions are as sharp.
_AREA = (768, 512)

# Strengths are multiples of what a meaningless edit does. Two meaningless edits
# compared with each other peak at 1.4-2.3x.
WEAK_STRENGTH = 3.0
_REGION_LO, _REGION_HI = math.log2(1.5), math.log2(6.0)


@dataclass
class PromptXray:
    prompt: str
    tags: list[str]          # the prompt's pieces, in order
    strength: list[float]    # peak effect as a multiple of a meaningless edit's
    regions: torch.Tensor    # (N, h, w) in [0, 1] over the whole image, 32 px cells at 1024x1536

    @property
    def weak(self) -> list[bool]:
        """Pieces whose removal changed nothing worth pointing at."""
        return [s < WEAK_STRENGTH for s in self.strength]

    @property
    def trimmed(self) -> str:
        """The prompt without its weak pieces."""
        prompt = self.prompt
        # Last to first, so the earlier pieces keep their index.
        for i in reversed(range(len(self.tags))):
            if self.weak[i]:
                prompt = _without(prompt, prompt_spans(prompt), i)
        return prompt.strip()


def prompt_spans(prompt: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every tag or clause in ``prompt``. A ``(a, b:1.3)`` group is one
    piece: cutting it in half would undo its weight."""
    groups = weighted_groups(prompt)
    breaks = [m.span() for m in _BREAK.finditer(prompt)
              if not any(g.open < m.start() < g.close for g in groups)]
    spans, start = [], 0
    for end, following in [*breaks, (len(prompt),) * 2]:
        piece = prompt[start:end]
        if piece.strip():
            a = start + len(piece) - len(piece.lstrip())
            spans.append((a, a + len(piece.strip())))
        start = following
    return spans


def _without(prompt: str, spans: list[tuple[int, int]], i: int) -> str:
    """``prompt`` minus piece ``i`` and the separator that goes with it."""
    if i + 1 < len(spans):
        return prompt[:spans[i][0]] + prompt[spans[i + 1][0]:]
    return (prompt[:spans[i - 1][1]] if i else "") + prompt[spans[i][1]:]


def _regions(energy: torch.Tensor, null_energy: torch.Tensor) -> tuple[list[float], torch.Tensor]:
    """Strengths and [0, 1] regions from the squared x0 change ``(N, h, w)`` of each
    piece and of the meaningless edits. Any edit stirs the areas the model is unsure
    about, so each map is divided by the meaningless ones."""
    def smooth(e):
        return F.avg_pool2d(e[:, None], 5, 1, 2)[:, 0]

    base = smooth(null_energy).mean(0).sqrt()
    ratio = smooth(energy).sqrt() / (base + 0.25 * base.mean()).clamp_min(1e-8)
    peak = ratio.flatten(1).quantile(0.995, dim=1)
    hi = peak.log2().clamp_min(_REGION_HI).view(-1, 1, 1)
    level = F.avg_pool2d(ratio[:, None], 2)[:, 0].clamp_min(1e-8).log2()
    return peak.tolist(), ((level - _REGION_LO) / (hi - _REGION_LO)).clamp(0, 1)


def anima_prompt_xray(model: "ModelBundle", image: Image.Image, prompt: str, *,
                      progress_callback: Callable[[int, int], None] | None = None) -> PromptXray:
    """X-ray ``image`` against the ``prompt`` that made it. Costs three half-size
    forwards per piece of the prompt."""
    policy = model.policy
    if policy.cuda_graphs or policy.compile:
        raise ValueError("Prompt X-ray runs at its own size, which CUDA Graphs and torch.compile "
                         "can't switch to. Reload the model without those flags.")
    spans = prompt_spans(prompt)
    if not spans:
        raise ValueError("Prompt X-ray needs a prompt")
    nulls = [prompt + ",", " " + prompt]
    prompts = [prompt, *nulls, *(_without(prompt, spans, i) for i in range(len(spans)))]
    device, dtype = policy.device, policy.compute_dtype
    backbone = model.backbone

    with perf_context(policy):
        with staged([model.text_encoder], device, policy.offload_idle):
            toks = [model.tokenizer(p) for p in prompts]
            hidden = [_qwen_encode(model.text_encoder, t.qwen_ids, t.qwen_mask, device, dtype) for t in toks]
        z, _ = _encode_reference(model, image, *_AREA, None)
        energy = torch.zeros(len(prompts) - 1, *z.shape[-2:], device=device)
        done, total = 0, len(_SIGMAS) * len(prompts)
        # staged() outside inference_mode (see t2i).
        with staged([backbone], device, policy.offload_unet), torch.inference_mode():
            ctxs = [_text_context(backbone, h, t).to(dtype) for h, t in zip(hidden, toks)]
            for n, s in enumerate(_SIGMAS):
                gen = torch.Generator(device=device).manual_seed(n)
                noise = torch.randn(z.shape, generator=gen, device=device, dtype=dtype)
                x = ((1.0 - s) * z + s * noise).unsqueeze(2)
                t = torch.full((1,), s, device=device, dtype=dtype)
                for i, ctx in enumerate(ctxs):
                    v = backbone(x, t, ctx).squeeze(2).float()
                    if i == 0:
                        v_full = v
                    else:
                        energy[i - 1] += (s * (v - v_full)).pow(2).mean(1)[0]
                    done += 1
                    if progress_callback is not None:
                        progress_callback(done, total)
        strength, regions = _regions(energy[len(nulls):], energy[:len(nulls)])
    return PromptXray(prompt, [prompt[a:b] for a, b in spans], strength, regions.cpu())
