"""Reference attention (RefAttention) on a tiny random CosmosDiT."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from diffucore.models.anima_dit import CosmosDiT, CosmosDiTConfig, RefAttention
from diffucore.pipelines import ImageToImage, Inpaint, TextToImage, _anima
from diffucore.pipelines._anima import _reference_backbone, _reference_size
from diffucore.runtime import ConditioningCache, DevicePolicy


def _tiny():
    cfg = CosmosDiTConfig(model_channels=128, num_blocks=3, num_heads=4, head_dim=32)
    torch.manual_seed(0)
    dit = CosmosDiT(cfg).float().eval()
    x = torch.randn(1, cfg.in_channels, 1, 8, 12)
    ctx = torch.randn(1, 16, cfg.crossattn_emb_channels)
    return dit, x, torch.tensor([0.6]), ctx


def test_self_reference_at_same_positions_is_identity():
    """The image as its own reference at the same positions doubles every key:
    softmax weights halve and the output is the plain forward's."""
    dit, x, t, ctx = _tiny()
    with torch.no_grad():
        plain = dit(x, t, ctx)
        for ref in (RefAttention("frame", frame=0), RefAttention("side")):
            dit(x, t, ctx, ref=ref)
            assert len(ref.store) == 3
            ref.mode = "read"
            torch.testing.assert_close(dit(x, t, ctx, ref=ref), plain, rtol=1e-4, atol=1e-5)


def test_reference_changes_output_and_unhooks():
    dit, x, t, ctx = _tiny()
    with torch.no_grad():
        plain = dit(x, t, ctx)
        ref = RefAttention("frame")
        dit(torch.randn(1, x.shape[1], 1, 6, 6), t, ctx, ref=ref)
        ref.mode = "read"
        assert not torch.allclose(dit(x, t, ctx, ref=ref), plain, atol=1e-3)
        assert all(b.self_attn.ref is not None for b in dit.blocks)
        torch.testing.assert_close(dit(x, t, ctx), plain)
        assert all(b.self_attn.ref is None for b in dit.blocks)


def test_frame_placement_shifts_only_time():
    """Frame 1 RoPE rows are frame 0's with only the temporal rotation changed."""
    dit, x, _, _ = _tiny()
    xe = dit._embed(x, None)
    base = dit.pos_embedder(xe)
    shifted = RefAttention("frame").rope(dit.pos_embedder, xe, None)
    nt = dit.pos_embedder.dim_t // 2
    torch.testing.assert_close(shifted[:, nt:], base[:, nt:])
    assert not torch.allclose(shifted[:, :nt], base[:, :nt])


def test_block_subset_reads_only_those_blocks():
    dit, x, t, ctx = _tiny()
    with torch.no_grad():
        ref = RefAttention("frame", blocks=[1])
        dit(x, t, ctx, ref=ref)
        assert set(ref.store) == {1}


def test_wrapper_writes_once_per_sigma_and_skips_plain_ctx():
    calls = []

    def backbone(x, t, ctx, ref=None, **kw):
        calls.append((ref.mode if ref is not None else None, float(t[0]), ctx))
        return x

    ref = RefAttention("frame")
    z = torch.zeros(1, 16, 4, 4)
    cond, uncond, x = object(), object(), torch.zeros(1, 16, 1, 4, 4)
    run = _reference_backbone(backbone, ref, z, torch.ones_like(z), cond, uncond, None)
    run(x, torch.tensor([0.75]), cond)
    run(x, torch.tensor([0.75]), uncond)
    run(x, torch.tensor([0.75]), cond)
    run(x, torch.tensor([0.5]), cond)
    assert calls == [("write", 0.75, cond), ("read", 0.75, cond), (None, 0.75, uncond),
                     ("read", 0.75, cond), ("write", 0.5, cond), ("read", 0.5, cond)]
    calls.clear()
    fixed = _reference_backbone(backbone, ref, z, z, cond, None, 0.25)
    fixed(x, torch.tensor([0.75]), cond)
    fixed(x, torch.tensor([0.5]), uncond)
    assert calls == [("write", 0.25, cond), ("read", 0.75, cond), ("read", 0.5, uncond)]
    calls.clear()
    late = _reference_backbone(backbone, ref, z, z, cond, None, None, sigma_max=0.5)
    late(x, torch.tensor([0.75]), cond)
    late(x, torch.tensor([0.5]), cond)
    assert calls == [(None, 0.75, cond), ("write", 0.5, cond), ("read", 0.5, cond)]


def test_narrow_calls_pool_the_reference_to_their_scale():
    """A half-res call (x half the image's width) writes the reference pooled 2x, with
    the noise rescaled to unit std; a full-res call writes it as is."""
    seen = []

    def backbone(x, t, ctx, ref=None, **kw):
        if ref is not None and ref.mode == "write":
            seen.append((x.shape[-2:], ref.side_offset, x.clone()))
        return x

    torch.manual_seed(0)
    z, noise = torch.randn(1, 16, 8, 12), torch.randn(1, 16, 8, 12)
    run = _reference_backbone(backbone, RefAttention("side"), z, noise, "c", None, None, full_w=16)
    run(torch.zeros(1, 16, 1, 6, 8), torch.tensor([0.5]), "c")
    run(torch.zeros(1, 16, 1, 12, 16), torch.tensor([0.25]), "c")
    (hw_lo, off_lo, x_lo), (hw_hi, off_hi, x_hi) = seen
    assert tuple(hw_lo) == (4, 6) and off_lo == 4 and tuple(hw_hi) == (8, 12) and off_hi == 8
    pool = torch.nn.functional.avg_pool2d
    torch.testing.assert_close(x_lo, (0.5 * pool(z, 2) + 0.5 * 2 * pool(noise, 2)).unsqueeze(2))
    torch.testing.assert_close(x_hi, (0.75 * z + 0.25 * noise).unsqueeze(2))


def test_reference_size_keeps_aspect_within_area():
    from PIL import Image
    assert _reference_size(Image.new("RGB", (512, 512)), 1024, 1536) == (512, 512)
    w, h = _reference_size(Image.new("RGB", (2000, 1000)), 1024, 1024)
    assert w % 16 == 0 and h % 16 == 0 and w * h <= 1024 * 1024 * 1.02 and abs(w / h - 2) < 0.05


class _RefDiT(nn.Module):
    """Records ``(sigma, ref mode or None, placement, x width)`` per forward."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(4))
        self.calls = []

    def forward(self, x, t, ctx, teacache=None, skip_layers=(), prefix=None, ref=None):
        self.calls.append((float(t.flatten()[0]), ref and ref.mode, ref and ref.placement, x.shape[-1]))
        return torch.zeros_like(x)


class _StubVAE(nn.Module):
    def process_out(self, z):
        return z

    def process_in(self, z):
        return z

    def encode(self, pixels):
        return torch.zeros(1, 16, pixels.shape[2] // 8, pixels.shape[3] // 8)


def _bundle(monkeypatch, arch="anima"):
    cache = ConditioningCache()
    cache.put(("p", "n"), {"cond_ctx": torch.ones(1, 4, 8), "uncond_ctx": torch.zeros(1, 4, 8)})
    policy = DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32, vae_dtype=torch.float32)
    model = SimpleNamespace(spec=SimpleNamespace(architecture=arch, image_size=64), backbone=_RefDiT(),
                            vae=_StubVAE(), tokenizer=None, text_encoder=None, policy=policy, cond_cache=cache)
    monkeypatch.setattr(_anima, "vae_decode_safe", lambda vae, z, policy: (z, "full"))
    monkeypatch.setattr(_anima, "_to_pil", lambda image: Image.new("RGB", (64, 64)))
    return model


_ENTRY = [
    (TextToImage, ("p", "n"), {}),
    (ImageToImage, ("p", Image.new("RGB", (64, 64)), "n"), {"strength": 0.5}),
    (Inpaint, ("p", Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 255), "n"), {"strength": 0.5}),
]


@pytest.mark.parametrize("cls, args, kw", _ENTRY)
def test_every_entry_point_writes_then_reads_the_reference(monkeypatch, cls, args, kw):
    model = _bundle(monkeypatch)
    ref_img = Image.new("RGB", (32, 48))
    cls(model)(*args, steps=2, cfg_scale=3.0, width=64, height=64, seed=5, sampler="euler",
               scheduler="flow", reference_image=ref_img, **kw)
    calls = model.backbone.calls
    # Per step: a reference write at the step's sigma (the 32x48 ref is 4 latent px wide),
    # then cond and uncond both reading it.
    assert [c[1] for c in calls] == ["write", "read", "read"] * 2
    assert {c[2] for c in calls} == {"side"}
    assert [c[3] for c in calls if c[1] == "write"] == [4, 4]
    assert calls[0][0] == calls[1][0] == calls[2][0]


@pytest.mark.parametrize("cls, args, kw", _ENTRY)
def test_no_reference_runs_plain(monkeypatch, cls, args, kw):
    model = _bundle(monkeypatch)
    cls(model)(*args, steps=2, cfg_scale=3.0, width=64, height=64, seed=5, sampler="euler",
               scheduler="flow", **kw)
    assert [c[1] for c in model.backbone.calls] == [None] * 4


@pytest.mark.parametrize("cls, args, kw", _ENTRY)
def test_reference_is_refused_off_anima_and_with_teacache(monkeypatch, cls, args, kw):
    with pytest.raises(ValueError, match="only supported for Anima"):
        cls(_bundle(monkeypatch, arch="sdxl"))(*args, steps=2, reference_image=Image.new("RGB", (32, 32)), **kw)
    with pytest.raises(ValueError, match="TeaCache"):
        cls(_bundle(monkeypatch))(*args, steps=2, width=64, height=64, sampler="euler", scheduler="flow",
                                  teacache_thresh=0.1, reference_image=Image.new("RGB", (32, 32)), **kw)


@pytest.mark.parametrize("cls, args, kw", _ENTRY)
def test_half_res_layout_steps_get_a_pooled_reference(monkeypatch, cls, args, kw):
    model = _bundle(monkeypatch)
    cls(model)(*args, steps=4, cfg_scale=1.0, width=64, height=64, seed=5, sampler="euler",
               scheduler="flow", lowres_sigma=0.8, reference_image=Image.new("RGB", (64, 64)),
               **{**kw, "strength": 1.0} if kw else {})
    # Steps at σ 1 and 0.9 run half-res (image 4 latent px wide), 0.75 and 0.5 full res (8).
    calls = model.backbone.calls
    assert [w for _, mode, _, w in calls if mode == "write"] == [4, 4, 8, 8]
    assert [w for _, mode, _, w in calls if mode == "read"] == [4, 4, 8, 8]


@pytest.mark.parametrize("cls, args, kw", _ENTRY)
def test_frame_reads_the_reference_only_in_the_layout_steps(monkeypatch, cls, args, kw):
    model = _bundle(monkeypatch)
    cls(model)(*args, steps=4, cfg_scale=1.0, width=64, height=64, seed=5, sampler="euler",
               scheduler="flow", reference_image=Image.new("RGB", (64, 64)), reference_placement="frame",
               **{**kw, "strength": 1.0} if kw else {})
    # σ 1, 0.9 read the reference; 0.75 and 0.5 are below the frame floor and run plain.
    assert [(round(s, 2), mode) for s, mode, _, _ in model.backbone.calls] == [
        (1.0, "write"), (1.0, "read"), (0.9, "write"), (0.9, "read"), (0.75, None), (0.5, None)]
