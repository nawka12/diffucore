"""RSI (Recursive Self-Improvement) sampler: deterministic self-tuning 2M."""

from __future__ import annotations

import math

import pytest
import torch

from diffucore.sampling import samplers as K
from diffucore.sampling import schedules as S


def _uniform_lambda_sigmas(n: int = 16, lo: float = -1.5, hi: float = 1.5) -> torch.Tensor:
    """Descending σ schedule uniform in flow half-logSNR λ = log((1-σ)/σ)."""
    lam = torch.linspace(lo, hi, n, dtype=torch.float32)
    return S.append_zero(torch.sigmoid(-lam))


def _model(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Smooth nonlinear x0 predictor with a σ-dependent slope."""
    return 0.4 * x + 0.1 * torch.sin(sigma.view(-1, 1, 1, 1)) * x + 0.05 * x.square()


def test_rsi_deterministic_and_one_eval_per_step():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(12)
    calls = []

    def model(x_in, sigma):
        calls.append(float(sigma))
        return _model(x_in, sigma)

    out1 = K.sample_rsi(model, x.clone(), sigmas, model_type="flow")
    out2 = K.sample_rsi(model, x.clone(), sigmas, model_type="flow")
    assert torch.equal(out1, out2)
    assert len(calls) == 2 * (len(sigmas) - 1)


def test_rsi_callback_counts_every_step():
    x = torch.zeros(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(8)
    seen = []
    K.sample_rsi(lambda x_in, s: x_in, x, sigmas, model_type="flow",
                 callback=lambda i, sigma, x_in, denoised: seen.append(i))
    assert seen == list(range(len(sigmas) - 1))


def test_rsi_constant_x0_returns_target():
    torch.manual_seed(1)
    target = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(10)
    x = torch.randn_like(target)
    out = K.sample_rsi(lambda x_in, s: target.clone(), x, sigmas, model_type="flow")
    assert torch.allclose(out, target)


def test_rsi_frozen_matches_dpmpp_2m_on_small_h():
    torch.manual_seed(2)
    x = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(60, lo=0.8, hi=2.0)
    out_rsi = K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                           rsi_rate=0.0, rsi_gate=False)
    out_dpm = K.sample_dpmpp_2m_sde(_model, x.clone(), sigmas, eta=0.0,
                                    solver_type="midpoint", model_type="flow")
    # c_lin = 1/2 + O(h) vs DPM++'s hardcoded 1/2; small h makes the gap tiny.
    assert torch.allclose(out_rsi, out_dpm, atol=2e-3, rtol=2e-3)


def test_rsi_zero_trust_matches_manual_base_step():
    torch.manual_seed(3)
    x = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(10)
    info = {}
    out = K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                       rsi_trust=0.0, info=info)

    # Base exponential integrator with no correction.
    s_in = x.new_ones([x.shape[0]])
    manual = x.clone()
    for i in range(len(sigmas) - 1):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = _model(manual, sigma * s_in)
        if bool(sigma_next == 0):
            manual = denoised
        else:
            lam_s = sigma.logit().neg()
            lam_t = sigma_next.logit().neg()
            h = lam_t - lam_s
            alpha_t = sigma_next * lam_t.exp()
            manual = sigma_next / sigma * manual + alpha_t * (-h).expm1().neg() * denoised
    assert torch.allclose(out, manual, atol=1e-6)
    assert info["c_min"] == 0.0
    assert info["c_max"] == 0.0
    assert info["c_mean"] == 0.0
    assert info["steps"] == len(sigmas) - 3


def test_rsi_info_stats_and_frozen_gain():
    torch.manual_seed(4)
    x = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(12)

    info = {}
    K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                 rsi_rate=0.25, rsi_trust=0.75, rsi_gate=True, info=info)
    assert set(info) == {"c_min", "c_max", "c_mean", "g", "steps"}
    assert info["steps"] == len(sigmas) - 3
    assert -0.75 <= info["c_min"] <= info["c_max"] <= 0.75
    assert info["c_min"] <= info["c_mean"] <= info["c_max"]
    assert math.isfinite(info["g"])

    info0 = {}
    K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                 rsi_rate=0.0, info=info0)
    assert info0["g"] == pytest.approx(1.0)


def test_rsi_gate_changes_output_but_not_bounds():
    torch.manual_seed(5)
    x = torch.randn(1, 4, 8, 8)
    sigmas = _uniform_lambda_sigmas(12)
    info_on, info_off = {}, {}
    out_on = K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                          rsi_gate=True, info=info_on)
    out_off = K.sample_rsi(_model, x.clone(), sigmas, model_type="flow",
                           rsi_gate=False, info=info_off)
    assert not torch.allclose(out_on, out_off)
    for info in (info_on, info_off):
        assert -1.0 <= info["c_min"] <= info["c_max"] <= 1.0


def test_rsi_gain_is_per_image():
    torch.manual_seed(6)
    x = torch.randn(3, 4, 8, 8)
    x[1] *= 3.0
    x[2] = x[2].abs()
    sigmas = _uniform_lambda_sigmas(16)
    out = K.sample_rsi(_model, x.clone(), sigmas, model_type="flow")
    for b in range(3):
        alone = K.sample_rsi(_model, x[b:b + 1].clone(), sigmas, model_type="flow")
        assert torch.allclose(out[b:b + 1], alone, atol=1e-5, rtol=1e-5)


def test_rsi_gain_ignores_offset_first_interval():
    torch.manual_seed(7)
    x = torch.randn(1, 4, 8, 8)
    # Four steps: the only gain update would compare against the offset σ=1 interval.
    info = {}
    K.sample_rsi(_model, x.clone(), S.append_zero(torch.tensor([1.0, 0.9, 0.7, 0.5])),
                 model_type="flow", info=info)
    assert info["g"] == 1.0
    # Below σ=1 nothing is offset, so the first interval still feeds the gain.
    info = {}
    K.sample_rsi(_model, x.clone(), S.append_zero(torch.tensor([0.95, 0.9, 0.7, 0.5])),
                 model_type="flow", info=info)
    assert info["g"] != pytest.approx(1.0)


def test_rsi_reversing_slopes_cannot_flip_the_gain():
    torch.manual_seed(9)
    target = torch.randn(1, 4, 8, 8)
    calls = []

    def flipping(x_in, sigma):
        """x0 reverses every step, as an unflagged jump does to the slope."""
        calls.append(1)
        return target * (-1.0) ** len(calls)

    info = {}
    K.sample_rsi(flipping, torch.randn(1, 4, 8, 8),
                 S.append_zero(torch.tensor([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])),
                 model_type="flow", info=info)
    assert 0.0 <= info["g"] < 1.0
    assert info["c_min"] >= 0.0


def test_rsi_breaks_stop_learning_across_the_jump():
    torch.manual_seed(8)
    x = torch.randn(1, 4, 8, 8)
    sigmas = S.append_zero(torch.tensor([0.95, 0.9, 0.7, 0.5, 0.3]))
    info, info_b = {}, {}
    K.sample_rsi(_model, x.clone(), sigmas, model_type="flow", info=info)
    K.sample_rsi(_model, x.clone(), sigmas, model_type="flow", breaks=(2,), info=info_b)
    assert info["g"] != pytest.approx(1.0)
    # Both gain updates (steps 2 and 3) would read the slope into step 2.
    assert info_b["g"] == 1.0


def test_rsi_breaks_take_the_plain_base_step():
    torch.manual_seed(10)
    x, jump = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    sigmas = S.append_zero(torch.tensor([0.95, 0.9, 0.7, 0.5, 0.3]))
    x0 = lambda x_in, s: _model(x_in, s) + (jump if float(s) < 0.8 else 0.0)   # jumps at step 2
    seen = []
    record = lambda i, sigma, x_in, denoised: seen.append((x_in.clone(), denoised.clone()))
    info = {}
    K.sample_rsi(x0, x.clone(), sigmas, model_type="flow", breaks=(2,), info=info, callback=record)
    (x2, d2), (x3, _) = seen[2], seen[3]
    s, t = sigmas[2], sigmas[3]
    h = t.logit().neg() - s.logit().neg()
    assert torch.allclose(x3, t / s * x2 + (1 - t) * (-h).expm1().neg() * d2, atol=1e-6)
    assert info["steps"] == 2                                  # steps 1 and 3


def test_cfg_breaks_are_the_steps_where_cfg_switches():
    from diffucore.pipelines._anima import _cfg_breaks
    from diffucore.sampling import guidance_interval_bounds

    sigmas = S.append_zero(torch.linspace(1.0, 0.1, 10))
    lo, hi = guidance_interval_bounds(sigmas, 0.2, 0.7)       # CFG on for steps 2..6
    assert _cfg_breaks(sigmas, 4.5, lo, hi, 1.0) == (2, 7)
    assert _cfg_breaks(sigmas, 1.0, lo, hi, 1.0) == ()
    assert _cfg_breaks(sigmas, 4.5, *guidance_interval_bounds(sigmas, 0.0, 1.0), 1.0) == ()


def test_cfg_breaks_include_the_frequency_guidance_onset():
    from diffucore.pipelines._anima import _cfg_breaks
    from diffucore.sampling.samplers import ONSET_SIGMA

    assert ONSET_SIGMA == 0.90
    sigmas = S.append_zero(torch.tensor([1.0, 0.95, 0.85, 0.7, 0.5, 0.3]))
    lo, at_095, at_085 = (float(sigmas[k]) for k in (4, 1, 2))   # bounds are schedule sigmas
    # CFG on for σ in (0.5, 0.95]: plain at 0.95, frequency-decoupled from 0.85.
    assert _cfg_breaks(sigmas, 4.5, lo, at_095, 0.45) == (1, 2, 4)
    assert _cfg_breaks(sigmas, 4.5, lo, at_095, 1.0) == (1, 4)
    # CFG switching on inside the band is one jump, not two.
    assert _cfg_breaks(sigmas, 4.5, lo, at_085, 0.45) == (2, 4)
    assert _cfg_breaks(sigmas, 4.5, -math.inf, math.inf, 0.45) == (2,)
    assert _cfg_breaks(sigmas, 1.0, -math.inf, math.inf, 0.45) == ()


def test_cfg_breaks_include_the_skip_window():
    from diffucore.pipelines._anima import _cfg_breaks

    sigmas = S.append_zero(torch.linspace(1.0, 0.1, 10))
    window = (0.45, 0.75)                                      # steps 3..5
    everywhere = (-math.inf, math.inf)
    assert _cfg_breaks(sigmas, 4.5, *everywhere, 1.0, (14,), (), *window) == (3, 6)
    assert _cfg_breaks(sigmas, 1.0, *everywhere, 1.0, (14,), (), *window) == (3, 6)
    assert _cfg_breaks(sigmas, 4.5, *everywhere, 1.0, (), (), *window) == ()
    # Uncond skip changes nothing where there is no uncond pass.
    assert _cfg_breaks(sigmas, 4.5, *everywhere, 1.0, (), (14,), *window) == (3, 6)
    assert _cfg_breaks(sigmas, 1.0, *everywhere, 1.0, (), (14,), *window) == ()
    assert _cfg_breaks(sigmas, 4.5, 0.55, math.inf, 1.0, (), (14,), *window) == (3, 5)


def _anima_rsi_kwargs(monkeypatch, path, **kw):
    """The kwargs the Anima pipeline hands the rsi sampler."""
    from PIL import Image
    from test_anima_slg import _bundle  # test helper

    from diffucore.pipelines import _anima

    seen = {}

    def sample(denoise, x, sigmas, callback=None, **kwargs):
        seen.update(kwargs)
        return x

    monkeypatch.setattr(_anima, "get_sampler", lambda name: sample)
    model, _ = _bundle(monkeypatch)
    kw = dict(cfg_scale=3.0, width=64, height=64, seed=5, sampler="rsi", **kw)
    if path == "t2i":
        _anima.anima_text_to_image(model, "p", "n", **kw)
    else:
        _anima.anima_img2img(model, "p", Image.new("RGB", (64, 64)), "n", strength=0.5, **kw)
    return seen


@pytest.mark.parametrize("path", ["t2i", "i2i"])
def test_anima_passes_cfg_breaks_to_rsi(monkeypatch, path):
    seen = _anima_rsi_kwargs(monkeypatch, path, steps=4, cfg_interval_start=0.25, cfg_interval_end=0.75)
    assert seen["breaks"] == (1, 3)                            # CFG on for steps 1..2


@pytest.mark.parametrize("path", ["t2i", "i2i"])
@pytest.mark.parametrize("skip", [{"slg_layers": (1,), "slg_scale": 1.5}, {"uncond_skip_layers": (1,)}])
def test_anima_passes_skip_window_breaks_to_rsi(monkeypatch, path, skip):
    seen = _anima_rsi_kwargs(monkeypatch, path, steps=4, slg_start=0.25, slg_stop=0.75, **skip)
    assert seen["breaks"] == (1, 3)                            # window covers steps 1..2


@pytest.mark.parametrize("fdg_low, breaks", [(1.0, ()), (0.45, (2,))])
def test_anima_passes_frequency_guidance_break_to_rsi(monkeypatch, fdg_low, breaks):
    # σ = 1.0, 0.9375, 0.8571, ...: frequency guidance takes over at step 2.
    seen = _anima_rsi_kwargs(monkeypatch, "t2i", steps=6, fdg_low=fdg_low)
    assert seen["breaks"] == breaks


@pytest.mark.parametrize("kw", [
    {"rsi_rate": -0.1},
    {"rsi_rate": 1.1},
    {"rsi_rate": float("nan")},
    {"rsi_trust": -0.01},
])
def test_rsi_validation(kw):
    x = torch.zeros(1, 4, 4, 4)
    with pytest.raises(ValueError):
        K.sample_rsi(lambda x_in, s: x_in, x, _uniform_lambda_sigmas(4), **kw)


def test_rsi_single_sigma_returns_x_and_zero_info():
    x = torch.randn(1, 4, 4, 4)
    info = {}
    out = K.sample_rsi(lambda x_in, s: x_in, x, torch.tensor([1.0]), info=info)
    assert out is x
    assert info == {"c_min": 0.0, "c_max": 0.0, "c_mean": 0.0, "g": 1.0, "steps": 0}


def test_rsi_c_lin_limit_and_formula():
    assert float(K._rsi_c_lin(torch.tensor(1e-6))) == pytest.approx(0.5, abs=1e-7)
    h = 0.4
    expected = (h - 1.0 + math.exp(-h)) / (h * (1.0 - math.exp(-h)))
    assert float(K._rsi_c_lin(torch.tensor(h))) == pytest.approx(expected, rel=1e-6)


def test_rsi_registered():
    assert K.SAMPLERS["rsi"] is K.sample_rsi
    assert K.get_sampler("rsi") is K.sample_rsi
    assert "sample_rsi" in K.__all__
