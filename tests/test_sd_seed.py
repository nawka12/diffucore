"""SD/SDXL seeding of the sampler's own noise: txt2img, img2img and inpaint on a
stub bundle (CPU, no weights). A stochastic sampler draws from the seeded
generator, so the global RNG between runs must not change the image; a
deterministic sampler gets no generator and runs as before.
"""

from __future__ import annotations

import inspect
import types

import numpy as np
import pytest
import torch
from PIL import Image

from diffucore import ImageToImage, Inpaint, TextToImage
from diffucore.pipelines._base import _GENERATOR_SAMPLERS
from diffucore.runtime import DevicePolicy
from diffucore.sampling import DiscreteSchedule, make_betas
from diffucore.sampling.samplers import SAMPLERS, get_sampler

_SIZE = 64


class _Backbone(torch.nn.Module):
    """An eps predictor that depends on the input, the timestep and the context."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, x, t, context):
        return self.w * x + 1e-3 * t.view(-1, 1, 1, 1) * context.mean()


class _VAE(torch.nn.Module):
    """Decode folds three latent channels into [-1, 1] at a fine scale, so small
    latent changes show in the pixels; encode samples a posterior from
    ``generator`` like the real VAE."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))

    def decode(self, z):
        return torch.sin(10 * self.w * z[:, :3]).repeat_interleave(8, -1).repeat_interleave(8, -2)

    def encode(self, image, generator=None):
        mean = torch.nn.functional.avg_pool2d(image, 8).repeat(1, 2, 1, 1)[:, :4]
        return mean + 0.1 * torch.randn(mean.shape, generator=generator, dtype=mean.dtype)


def _bundle():
    return types.SimpleNamespace(
        spec=types.SimpleNamespace(architecture="sd15", image_size=_SIZE, prediction="eps",
                                   zero_terminal_snr=False),
        backbone=_Backbone(),
        vae=_VAE(),
        schedule=DiscreteSchedule(make_betas("scaled_linear", 1000)),
        policy=DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32),
        cond_cache=None,
    )


def _stub_prompts(pipe):
    def encode(prompt, negative_prompt, width, height, policy):
        del width, height, policy
        return ({"context": torch.full((1, 4, 8), float(len(prompt)))},
                {"context": torch.full((1, 4, 8), float(len(negative_prompt)))})

    pipe._encode_prompts = encode
    return pipe


def _init_image():
    g = np.random.default_rng(0)
    return Image.fromarray(g.integers(0, 256, (_SIZE, _SIZE, 3), dtype=np.uint8))


def _mask_image():
    mask = np.zeros((_SIZE, _SIZE), dtype=np.uint8)
    mask[:, _SIZE // 2:] = 255
    return Image.fromarray(mask)


def _txt2img(sampler, seed):
    pipe = _stub_prompts(TextToImage(_bundle()))
    return pipe("a cat", "blurry", steps=6, cfg_scale=5.0, sampler=sampler, seed=seed)


def _img2img(sampler, seed):
    pipe = _stub_prompts(ImageToImage(_bundle()))
    return pipe("a cat", _init_image(), "blurry", strength=0.7, steps=6, cfg_scale=5.0,
                sampler=sampler, seed=seed)


def _inpaint(sampler, seed):
    pipe = _stub_prompts(Inpaint(_bundle()))
    return pipe("a cat", _init_image(), _mask_image(), "blurry", strength=1.0, steps=6,
                cfg_scale=5.0, sampler=sampler, seed=seed)


_RUNS = {"txt2img": _txt2img, "img2img": _img2img, "inpaint": _inpaint}


@pytest.mark.parametrize("sampler", ["euler_ancestral", "dpmpp_2m_sde"])
@pytest.mark.parametrize("mode", list(_RUNS))
def test_same_seed_same_image_despite_global_rng(mode, sampler):
    run = _RUNS[mode]
    torch.manual_seed(1)
    a = np.asarray(run(sampler, seed=123))
    torch.manual_seed(2)
    torch.randn(1000)
    b = np.asarray(run(sampler, seed=123))
    c = np.asarray(run(sampler, seed=456))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_unseeded_run_keeps_global_rng():
    """``seed=None`` leaves the sampler's noise on the global RNG, as before."""
    torch.manual_seed(5)
    a = np.asarray(_txt2img("euler_ancestral", seed=None))
    torch.manual_seed(6)
    b = np.asarray(_txt2img("euler_ancestral", seed=None))
    torch.manual_seed(5)
    c = np.asarray(_txt2img("euler_ancestral", seed=None))
    assert not np.array_equal(a, b)
    assert np.array_equal(a, c)


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m"])
def test_deterministic_sampler_unchanged(sampler):
    """A deterministic sampler is called exactly as before (no generator)."""
    pipe = _stub_prompts(TextToImage(_bundle()))
    policy = pipe._policy()
    cond, uncond = pipe._encode_prompts("a cat", "blurry", _SIZE, _SIZE, policy)
    sigmas = pipe._sigmas("karras", 6, policy.device, policy.compute_dtype)
    cfg = pipe._denoiser(cond, uncond, 5.0, sigmas=sigmas)
    x = torch.randn(1, 4, _SIZE // 8, _SIZE // 8, generator=torch.Generator().manual_seed(3)) * sigmas[0]
    gen = torch.Generator().manual_seed(4)
    out = pipe._sample(sampler, cfg, x, sigmas, policy, generator=gen)
    with torch.inference_mode():
        ref = get_sampler(sampler)(cfg, x, sigmas)
    assert torch.equal(out, ref)


def test_generator_samplers_cover_every_generator_argument():
    """Every sampler declaring ``generator`` is seeded by the SD/SDXL pipelines,
    and the set names only registered samplers."""
    assert _GENERATOR_SAMPLERS <= set(SAMPLERS)
    takes = {name for name, fn in SAMPLERS.items() if "generator" in inspect.signature(fn).parameters}
    assert takes <= _GENERATOR_SAMPLERS
