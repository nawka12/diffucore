"""The shared EWMA forecast (``diffucore.sampling.EwmaForecaster``). Covers the plan, the
property validation, the SD/SDXL noise-level mapping, the per-family factory, and the
hooks in the SD/SDXL, FLUX, Krea 2, MOSS-Image and Z-Image pipelines (Anima's are in
``test_anima_forecast.py``). Offline, CPU, fake backbones."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from diffucore.pipelines import ImageToImage, Inpaint, TextToImage, _base, _flux, _krea2, _moss, _zimage
from diffucore.pipelines.inpaint import preprocess_mask
from diffucore.runtime import ConditioningCache, DevicePolicy
from diffucore.sampling import DiscreteSchedule, EwmaForecaster, FlowForecaster, UNetForecaster, get_sampler, make_betas

BETA = 0.8
PLANNED = {2, 4, 6, 8}      # 10 steps, ratio 0.4, every step 1..8 eligible


def _plan(cls, sigmas, ratio, limit=0.75):
    f = cls(ratio, limit)
    f.plan(sigmas)
    return "".join("F" if i in f.steps else "M" for i in range(len(sigmas) - 1))


# --- the plan ------------------------------------------------------------------

def test_plan_spreads_the_budget_evenly_over_the_eligible_steps():
    assert _plan(FlowForecaster, torch.linspace(0.7, 0.0, 11), 0.4) == "MMFMFMFMFM"
    fifteen = torch.tensor([0.95, 0.9, 0.85, 0.8, 0.75] + [0.7 - 0.05 * k for k in range(10)] + [0.0])
    assert _plan(FlowForecaster, fifteen, 0.4) == "MMMMMMFFMFFMFFM"


def test_first_and_last_step_always_run_and_the_budget_is_clamped():
    assert _plan(FlowForecaster, torch.linspace(0.7, 0.0, 11), 0.99) == "MFFFFFFFFM"
    assert _plan(FlowForecaster, torch.linspace(0.7, 0.0, 3), 0.9) == "MM"
    assert _plan(FlowForecaster, torch.linspace(0.7, 0.0, 11), 0.4, limit=0.1) == "M" * 10
    assert _plan(FlowForecaster, torch.linspace(0.7, 0.0, 11), 0.1).count("F") == 1


def test_off_is_a_no_op():
    f = FlowForecaster(0.0)
    f.plan(torch.linspace(1.0, 0.0, 11))

    def denoise(x, sigma):
        return x

    assert not f.enabled and not f.steps and f.wrap(denoise) is denoise
    f.observe(torch.ones(2))
    assert f.level is None and not any(f.skips(i) for i in range(10)) and f.used == 0


def test_replanning_clears_the_average_and_the_count(capsys):
    sigmas = torch.linspace(0.7, 0.0, 11)
    f = FlowForecaster(0.4)
    f.plan(sigmas)
    f.observe(torch.ones(2))
    assert f.skips(2) and f.used == 1
    f.report()
    f.plan(sigmas)
    assert f.level is None and f.used == 0 and not f.skips(2)
    assert capsys.readouterr().out == "[forecast] 1/10 steps forecast\n"


# --- properties ----------------------------------------------------------------

def test_setters_validate_and_getters_read_back():
    f = FlowForecaster(0.25, 0.5, beta=0.6)
    assert (f.ratio, f.sigma_limit, f.beta, f.enabled) == (0.25, 0.5, 0.6, True)
    f.ratio = None
    assert f.ratio == 0.0 and not f.enabled
    for name, bad in (("ratio", -0.1), ("ratio", 1.0), ("sigma_limit", 0.0), ("sigma_limit", 1.5),
                      ("beta", 0.0), ("beta", 1.2), ("ratio", float("nan"))):
        label = {"ratio": "forecast_ratio", "sigma_limit": "forecast_sigma", "beta": "beta"}[name]
        with pytest.raises(ValueError, match=label):
            setattr(f, name, bad)
    for name in ("level", "used", "steps", "enabled"):
        with pytest.raises(AttributeError):
            setattr(f, name, 1)
    with pytest.raises(TypeError):
        EwmaForecaster(0.4)                                   # abstract


def test_ewma_weights_the_newest_estimate_by_beta():
    f = FlowForecaster(0.4, beta=0.5)
    f.plan(torch.linspace(0.7, 0.0, 11))
    a, b, c = torch.ones(2), torch.full((2,), 3.0), torch.full((2,), 7.0)
    for x0 in (a, b, c):
        f.observe(x0)
    assert torch.allclose(f.level, 0.5 * c + 0.5 * (0.5 * b + 0.5 * a))


def test_velocity_points_at_the_level_in_the_input_dtype():
    f = FlowForecaster(0.4)
    f.plan(torch.linspace(0.7, 0.0, 11))
    f.observe(torch.full((2,), 0.25))
    x = torch.ones(2, dtype=torch.float64)
    v = f.velocity(x, torch.tensor(0.5))
    assert v.dtype == torch.float64 and torch.allclose(v, torch.full((2,), 1.5, dtype=torch.float64))


# --- families ------------------------------------------------------------------

def test_unet_forecaster_reads_ve_sigma_as_a_flow_noise_level():
    # 0.75 is VE σ 3.0, so 2.99 is below the limit and 3.0 and 3.01 are not.
    sigmas = torch.tensor([14.6, 3.01, 3.0, 2.99, 1.0, 0.5, 0.1, 0.0])
    assert _plan(UNetForecaster, sigmas, 0.9) == "MMMFFFM"
    assert _plan(FlowForecaster, sigmas, 0.9) == "MMMMMFM"       # the same numbers as flow σ
    assert _plan(UNetForecaster, sigmas, 0.9, limit=1.0) == "MFFFFFM"


@pytest.mark.parametrize("arch,cls", [("sd15", UNetForecaster), ("sdxl", UNetForecaster),
                                      ("anima", FlowForecaster), ("flux1", FlowForecaster),
                                      ("flux2", FlowForecaster), ("krea2", FlowForecaster),
                                      ("moss_image", FlowForecaster), ("z_image", FlowForecaster)])
def test_factory_picks_the_family(arch, cls):
    f = EwmaForecaster.for_architecture(arch, 0.3, 0.6)
    assert type(f) is cls and (f.ratio, f.sigma_limit, f.beta) == (0.3, 0.6, 0.8)


def test_factory_refuses_an_unknown_family_and_bad_values():
    with pytest.raises(ValueError, match="architecture"):
        EwmaForecaster.for_architecture("sd3", 0.4, 0.75)
    with pytest.raises(ValueError, match="forecast_sigma"):
        EwmaForecaster.for_architecture("sdxl", 0.4, 3.0)


# --- a registry sampler driven through wrap() ------------------------------------

def test_wrap_skips_the_planned_calls_of_a_registry_sampler():
    sigmas = torch.linspace(1.0, 0.0, 11)
    calls = []

    def denoise(x, sigma):
        calls.append(float(sigma.max()))
        return 0.5 * x

    for name in ("euler", "dpmpp_2m"):
        calls.clear()
        f = FlowForecaster(0.4, 1.0)
        f.plan(sigmas)
        get_sampler(name)(f.wrap(denoise), torch.ones(1, 2, 2, 2), sigmas)
        assert calls == pytest.approx([float(sigmas[i]) for i in range(10) if i not in PLANNED])
        assert f.used == len(PLANNED)


# --- pipelines -----------------------------------------------------------------

class _Net(nn.Module):
    """A stand-in for every family's backbone: counts its forwards, and its output
    depends on ``x`` so a skipped forward changes the result."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()          # MOSS-Image reads the depth
        self.calls = 0

    def forward(self, x, *args, **kwargs):
        self.calls += 1
        return 0.3 * x + 0.1

    def time_vectors(self, t):                 # MOSS-Image
        return t, t


def _policy():
    return DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32, vae_dtype=torch.float32)


def _model(monkeypatch, arch):
    """A fake bundle for ``arch`` with its conditioning cached, plus the list each run's
    final latent lands in."""
    out, net, cache = [], _Net(), ConditioningCache()
    vae = SimpleNamespace(encode=lambda pixels, **kw: torch.full((1, 16, 8, 8), 0.5), process_in=lambda z: z)
    spec = SimpleNamespace(architecture=arch, image_size=64)
    model = SimpleNamespace(spec=spec, backbone=net, policy=_policy(), cond_cache=cache, vae=vae)
    ctx = {"cond_ctx": torch.ones(1, 4, 8), "uncond_ctx": torch.zeros(1, 4, 8)}

    def decode(m, z):
        out.append(z.clone())
        return Image.new("RGB", (64, 64)), "full"

    def decode_safe(vae, latent, policy):
        out.append(latent.clone())
        return torch.zeros(1, 3, latent.shape[-2] * 8, latent.shape[-1] * 8), "full"

    if arch in ("sd15", "sdxl"):
        spec.zero_terminal_snr, spec.prediction = False, "eps"
        model.schedule = DiscreteSchedule(make_betas("scaled_linear", 1000))
        model.vae = SimpleNamespace(encode=lambda image, generator=None: torch.full((1, 4, 8, 8), 0.5))
        enc = {"ctx_c": torch.ones(1, 77, 8), "ctx_u": torch.zeros(1, 77, 8)}
        if arch == "sdxl":
            enc.update(pooled_c=torch.ones(1, 1280), pooled_u=torch.zeros(1, 1280))
        cache.put(("p", "n"), enc)
        monkeypatch.setattr(_base, "vae_decode_safe", decode_safe)
    elif arch == "flux1":
        spec.latent_channels, spec.guidance_distilled = 16, False
        cache.put(("p",), {"context": torch.zeros(1, 4, 8), "pooled": torch.zeros(1, 8)})
        monkeypatch.setattr(_flux, "vae_decode_safe", decode_safe)
    else:
        spec.variant = {"krea2": "raw", "z_image": "base"}.get(arch)
        spec.latent_channels = 16
        key, module = {"krea2": ("krea2", _krea2), "moss_image": ("moss", _moss), "z_image": ("z_image", _zimage)}[arch]
        cache.put((key, "p", "n"), ctx)
        monkeypatch.setattr(module, "_decode", decode)
    return model, out


_FAMILIES = ["sd15", "sdxl", "flux1", "krea2", "moss_image", "z_image"]
_ARGS = dict(steps=10, cfg_scale=1.0, width=64, height=64, seed=1)


def _t2i(monkeypatch, arch, sampler, **kw):
    model, out = _model(monkeypatch, arch)
    TextToImage(model)("p", "n", sampler=sampler, **_ARGS, **kw)
    return model.backbone.calls, out[0]


@pytest.mark.parametrize("sampler", ["euler", "dpmpp_2m"])
@pytest.mark.parametrize("arch", _FAMILIES)
def test_ratio_zero_is_bit_identical_to_not_passing_the_kwargs(monkeypatch, capsys, arch, sampler):
    calls0, x0 = _t2i(monkeypatch, arch, sampler)
    calls1, x1 = _t2i(monkeypatch, arch, sampler, forecast_ratio=0.0, forecast_sigma=0.5)
    assert calls0 == calls1 == 10 and torch.equal(x0, x1)
    assert "[forecast]" not in capsys.readouterr().out


@pytest.mark.parametrize("sampler", ["euler", "dpmpp_2m"])
@pytest.mark.parametrize("arch", _FAMILIES)
def test_forecast_steps_skip_the_model(monkeypatch, capsys, arch, sampler):
    _, x0 = _t2i(monkeypatch, arch, sampler)
    calls, x = _t2i(monkeypatch, arch, sampler, forecast_ratio=0.4, forecast_sigma=1.0)
    assert calls == 10 - len(PLANNED) and not torch.equal(x0, x)
    assert "[forecast] 4/10 steps forecast" in capsys.readouterr().out


@pytest.mark.parametrize("arch", ["sd15", "flux1", "krea2", "z_image"])
def test_img2img_forwards_the_forecast(monkeypatch, arch):
    model, _ = _model(monkeypatch, arch)
    ImageToImage(model)("p", Image.new("RGB", (64, 64)), "n", strength=1.0, forecast_ratio=0.4,
                        forecast_sigma=1.0, **_ARGS)
    assert model.backbone.calls == 10 - len(PLANNED)


def test_sd_forecast_sigma_is_a_flow_level(monkeypatch):
    """At the default 0.75 only the karras steps below VE σ 3.0 are eligible."""
    model, _ = _model(monkeypatch, "sd15")
    sigmas = _base._Pipeline(model)._sigmas("karras", 10, torch.device("cpu"), torch.float32)
    eligible = sum(1 for s in sigmas[1:-2] if float(s) < 3.0)
    TextToImage(model)("p", "n", sampler="euler", forecast_ratio=0.9, **_ARGS)
    assert 0 < eligible < 8 and model.backbone.calls == 10 - eligible


def test_sd_denoiser_without_a_forecast_calls_the_model_every_step(monkeypatch):
    """Callers that pass no ``forecast`` get the plain CFG denoiser, as before the forecast."""
    model, _ = _model(monkeypatch, "sd15")
    pipe = _base._Pipeline(model)
    sigmas = pipe._sigmas("karras", 10, torch.device("cpu"), torch.float32)
    cond, uncond = {"context": torch.ones(1, 77, 8)}, {"context": torch.zeros(1, 77, 8)}
    plain = pipe._denoiser(cond, uncond, 1.0, sigmas=sigmas)
    off = pipe._denoiser(cond, uncond, 1.0, sigmas=sigmas, forecast=UNetForecaster())
    assert type(plain).__name__ == "CFGDenoiser" and type(off) is type(plain)
    x = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0)) * sigmas[0]
    assert torch.equal(get_sampler("euler")(plain, x, sigmas), get_sampler("euler")(off, x, sigmas))


def _ewma(previews, region):
    """Replay the average over the model steps' x0 and return the level each step saw."""
    level, levels = None, []
    for i, d in enumerate(previews):
        d = d[region]
        levels.append(level)
        if i not in PLANNED:
            level = d if level is None else BETA * d + (1 - BETA) * level
    return levels


@pytest.mark.parametrize("arch", ["sd15", "krea2"])
def test_inpaint_pins_the_forecast_x0_like_any_other(monkeypatch, arch):
    model, _ = _model(monkeypatch, arch)
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (0, 0, 32, 64))                            # left half repaints
    previews = []
    Inpaint(model)("p", Image.new("RGB", (64, 64)), mask, "n", strength=1.0, sampler="euler",
                   forecast_ratio=0.4, forecast_sigma=1.0, preview_callback=lambda d: previews.append(d.clone()),
                   **_ARGS)
    assert model.backbone.calls == 10 - len(PLANNED) and len(previews) == 10
    m = preprocess_mask(mask, 64, 64).expand_as(previews[0])
    keep, repaint = m == 0, m == 1
    assert all(torch.equal(d[keep], torch.full_like(d[keep], 0.5)) for d in previews)
    for i, (d, level) in enumerate(zip(previews, _ewma(previews, repaint))):
        if i in PLANNED:
            assert torch.allclose(d[repaint], level, atol=1e-6)
