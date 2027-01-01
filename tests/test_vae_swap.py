"""Changing one part of a bundle: ``load_vae`` and ``keep`` build what a full load
builds, and ``decode_latent`` / ``anima_reward_pick`` give what a full run on the new
VAE gives."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

import test_flux2_edit
import test_moss_image
import test_sd_seed
import test_z_image
from diffucore import (TextToImage, anima_reward_pick, bundle as bundle_mod, decode_latent, load_flux_checkpoint,
                       load_moss_checkpoint, load_vae, load_zimage_checkpoint)
from diffucore.pipelines._anima import anima_text_to_image
from diffucore.runtime import ConditioningCache, DevicePolicy
from test_cogent3_reward import _Bb


class _QwenVAE(nn.Module):
    """A stand-in for QwenImageVAE whose colours turn with ``w``."""

    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(w)))

    def process_out(self, z):
        return z * 2.0 + 0.1

    def process_in(self, z):
        return (z - 0.1) / 2.0

    def encode(self, pixels):
        return torch.nn.functional.avg_pool2d(pixels, 8).repeat(1, 6, 1, 1)[:, :16]

    def decode(self, z):
        rgb = torch.cos(self.w) * z[:, :3] + torch.sin(self.w) * z[:, 3:6]
        return torch.tanh(rgb).repeat_interleave(8, -1).repeat_interleave(8, -2)


def _anima(w=0.5):
    cache = ConditioningCache()
    cache.put(("p", "n"), {"cond_ctx": torch.ones(1, 4, 8), "uncond_ctx": torch.zeros(1, 4, 8)})
    return SimpleNamespace(
        spec=SimpleNamespace(architecture="anima", image_size=128), backbone=_Bb(), tokenizer=None,
        text_encoder=None, cond_cache=cache, vae=_QwenVAE(w),
        policy=DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32, vae_dtype=torch.float32))


def _pixels(image):
    return np.asarray(image)


def _jitter(vae):
    """A different VAE of the same shape, in place."""
    with torch.no_grad():
        for p in vae.parameters():
            p.mul_(1.3)


_RUNS = {
    "sd15": (test_sd_seed._bundle, dict(prompt="p", steps=3, seed=1, width=64, height=64)),
    "anima": (_anima, dict(prompt="p", negative_prompt="n", steps=4, seed=1, width=128, height=128)),
    "moss_image": (test_moss_image._tiny_bundle, dict(prompt="p", steps=2, seed=1, width=64, height=64)),
    "z_image": (test_z_image._tiny_bundle, dict(prompt="p", steps=2, seed=1, width=64, height=64)),
    "flux2": (test_flux2_edit._tiny_klein,
              dict(prompt="p", steps=2, seed=1, width=64, height=64, cfg_scale=1.0)),
}


@pytest.mark.parametrize("family", sorted(_RUNS))
@pytest.mark.parametrize("sampler", ["euler", "dpmpp_2m"])
def test_decoding_the_latent_on_a_new_vae_equals_a_full_run_on_it(family, sampler):
    build, kwargs = _RUNS[family]
    bundle = build()
    pipe = TextToImage(bundle)
    if family == "sd15":
        test_sd_seed._stub_prompts(pipe)
    run = lambda: pipe(**kwargs, sampler=sampler, return_info=True)
    first, info = run()
    again, mode = decode_latent(bundle, info.latent)
    assert np.array_equal(_pixels(again), _pixels(first)) and mode == info.vae_decode_mode
    _jitter(bundle.vae)
    swapped, _ = decode_latent(bundle, info.latent)
    fresh, _ = run()
    assert np.array_equal(_pixels(swapped), _pixels(fresh))
    assert not np.array_equal(_pixels(swapped), _pixels(first))


def test_no_latent_when_the_vae_fed_the_sampling():
    bundle = test_flux2_edit._tiny_klein()
    ref = Image.new("RGB", (64, 64), (90, 20, 10))
    _, info = TextToImage(bundle)("p", steps=1, seed=1, cfg_scale=1.0, width=64, height=64,
                                  reference_images=[ref], return_info=True)
    assert info.latent is None


@pytest.mark.parametrize("w", [0.5, 0.9, 2.6, 3.5])
def test_the_reward_pick_on_a_new_vae_equals_a_full_run_on_it(w):
    reward = lambda img: img[:, 0].mean(dim=(1, 2)) * 100
    kwargs = dict(steps=12, cfg_scale=3.0, width=128, height=128, seed=5, sampler="secant_onset_reward",
                  scheduler="pump_taper", reward_fn=reward, return_info=True)
    bundle = _anima()
    _, info = anima_text_to_image(bundle, "p", "n", **kwargs)
    assert len(info.reward["looks"]) == info.reward["k"]
    bundle.vae = _QwenVAE(w)
    pick = anima_reward_pick(bundle, info.reward["looks"], reward)
    fresh, fresh_info = anima_text_to_image(bundle, "p", "n", **kwargs)
    assert pick == fresh_info.reward["pick"]
    assert (pick == info.reward["pick"]) == (w < 2)     # a mild swap keeps the pick, a strong one moves it
    if pick == info.reward["pick"]:
        assert np.array_equal(_pixels(decode_latent(bundle, info.latent)[0]), _pixels(fresh))


@pytest.mark.parametrize("suite, load", [(test_moss_image, load_moss_checkpoint),
                                         (test_z_image, load_zimage_checkpoint)])
def test_load_vae_builds_the_vae_a_full_load_builds(tmp_path, suite, load):
    files = suite._tiny_files(tmp_path)
    policy = suite._cpu_policy()
    bundle = load(*files, policy=policy)
    vae = load_vae(files[2], bundle.spec, policy)
    assert _same_weights(bundle.vae, vae)
    assert vae.config == bundle.vae.config and not vae.training


def _same_weights(a, b):
    a, b = a.state_dict(), b.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture
def tiny_flux(tmp_path, monkeypatch):
    """A loader for tiny FLUX.2 files; the text encoder is a stub."""
    dit = test_flux2_edit._tiny_klein().backbone.inner
    save_file({k: v.contiguous() for k, v in dit.state_dict().items()}, str(tmp_path / "flux.safetensors"))
    save_file({bundle_mod._FLUX_MISTRAL_LEAF: torch.zeros(1)}, str(tmp_path / "lm.safetensors"))
    monkeypatch.setattr(bundle_mod, "_build_flux2_text_encoder", lambda sd: (nn.Identity(), "qwen3_4b", False))
    vae = test_moss_image._tiny_files(tmp_path)[2]
    return lambda **kw: load_flux_checkpoint(
        transformer_path=str(tmp_path / "flux.safetensors"), vae_path=vae,
        mistral_path=str(tmp_path / "lm.safetensors"), policy=test_moss_image._cpu_policy(), **kw)


@pytest.mark.parametrize("family", ["moss", "z_image", "flux2"])
@pytest.mark.parametrize("kept", [("text_encoder", "text_encoder_2", "tokenizer", "vae"), ("backbone", "vae"),
                                  ("backbone",)])
def test_a_load_reuses_the_kept_parts_and_reads_the_rest(tmp_path, tiny_flux, family, kept):
    suite, load = {"moss": (test_moss_image, load_moss_checkpoint),
                   "z_image": (test_z_image, load_zimage_checkpoint), "flux2": (None, tiny_flux)}[family]
    args = (suite._tiny_files(tmp_path), dict(policy=suite._cpu_policy())) if suite else ((), {})
    old = load(*args[0], **args[1])
    new = load(*args[0], **args[1], keep={f: getattr(old, f) for f in ("spec", *kept)})
    for field in ("backbone", "text_encoder", "vae"):
        a, b = getattr(old, field), getattr(new, field)
        assert (a is b) == (field in kept) and _same_weights(a, b)
    assert type(new.tokenizer) is type(old.tokenizer)


def test_flux_keeps_nothing_from_the_other_flux_version(tiny_flux):
    old = tiny_flux()
    keep = {"spec": SimpleNamespace(architecture="flux1"), "text_encoder": old.text_encoder, "vae": old.vae}
    new = tiny_flux(keep=keep)
    assert new.text_encoder is not old.text_encoder and new.vae is not old.vae


def test_load_vae_rejects_another_familys_file(tmp_path):
    moss, zimage = tmp_path / "moss", tmp_path / "zimage"
    moss.mkdir(), zimage.mkdir()
    policy = test_moss_image._cpu_policy()
    m, z = test_moss_image._tiny_files(moss), test_z_image._tiny_files(zimage)
    with pytest.raises(ValueError, match="not a FLUX.2 VAE"):
        load_vae(z[2], test_moss_image._tiny_bundle().spec, policy)
    with pytest.raises(ValueError, match="not a FLUX.1 VAE"):
        load_vae(m[2], test_z_image._tiny_bundle().spec, policy)
