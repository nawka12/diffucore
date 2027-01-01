"""Anima text-to-image, img2img/inpaint and calibration pipelines.

prompt → AnimaTokenizer (Qwen2 + T5) → Qwen3 hidden states → LLM-Adapter (once
per generation) → AnimaDiT each step on a flow-matching σ schedule →
QwenImageVAE decode.

CFG runs as two sequential batch-1 forwards per step rather than one batch-2
pass: batch-2 is no faster on a compute-bound GPU (2149 ms vs 2×1066 ms on an
RTX 2060), sequential halves peak activations, and the guidance interval and
per-branch TeaCache can then skip the uncond forward entirely.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..models.anima_dit import BlockPrefix, RefAttention, TeaCache
from ..runtime import (fp32_accumulation, no_cudnn_autotune, perf_context, staged, vae_decode_safe,
                       vae_fallback_to_fp32)
from ._base import PipelineInfo, _step_progress, img2img_start, preprocess_image
from ..sampling import (
    EwmaForecaster,
    append_zero,
    calibrate_oss_schedule,
    flow_matching_schedule,
    flow_matching_dynamic_shift,
    flow_table_schedule,
    get_sampler,
    guidance_interval_bounds,
    slg_window_bounds,
    validate_sigma_window,
    validate_slg,
)
from ..sampling.samplers import ONSET_SIGMA, REWARD_SAMPLERS, best_particle, reward_score_index

# Samplers Anima can drive through a CONST x0 denoiser closure; the stochastic,
# flow-aware ones also take ``model_type``/``shift``.
_ANIMA_SAMPLERS = {
    "euler", "heun", "heunpp2", "euler_ancestral", "euler_ancestral_anneal", "er_sde",
    "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde",
    "dpmpp_2m_sde_heun", "dpmpp_3m_sde", "ipndm", "ipndm_v", "res_multistep",
    "res_multistep_ancestral", "gradient_estimation", "stork2", "stork4", "infinity",
    "infinity_realism", "infinity_omega", "infinity_aether",
    "lms", "lcm",
    "sa_solver", "sa_solver_pece",
    "secant", "secant_anneal", "secant_onset",
    "exp_heun_2_x0", "uni_pc", "uni_pc_bh2", "seeds_2", "seeds_3",
    "cogent", "cogent3", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
    "cogent3_reward", "secant_anneal_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward",
    "secant_onset_reward",
    "rsi",
}
_FLOW_AWARE_SAMPLERS = {
    "er_sde", "dpm_2_ancestral", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m_sde_heun",
    "dpmpp_3m_sde", "euler_ancestral", "euler_ancestral_anneal", "secant_anneal",
    "dpmpp_2s_ancestral", "res_multistep_ancestral", "lcm",
    "cogent", "cogent3", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
    "secant_onset", "sa_solver", "sa_solver_pece", "seeds_2", "seeds_3",
    "cogent3_reward", "secant_anneal_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward",
    "secant_onset_reward",
    "rsi",
}
# "ddim_uniform" is omitted: it starts below σ_max, but the init here is pure
# noise at σ_max == 1.
_ANIMA_SCHEDULERS = (
    "flow", "flow_dyn", "oss", "sgm_uniform", "simple",
    "normal", "infinity", "infinity_htds", "kl_optimal", "linear_quadratic",
    "smoothstep", "beta", "beta_mix", "pump_dual", "pump_taper", "secant_tilt",
    "relay_tilt", "trifocal",
)

if TYPE_CHECKING:
    from ..bundle import ModelBundle


def _qwen_encode(qwen3, ids, mask, device, dtype):
    """Run the Qwen text encoder and return its last hidden state in ``dtype``,
    under ``no_grad`` (the Qwen3.5 encoder's unrolled SSM scan would otherwise
    retain enough per-step state to OOM by itself) and fp32 accumulation."""
    ids = ids.to(device)
    if mask is not None:
        mask = mask.to(device)
    with torch.no_grad(), fp32_accumulation():
        out = qwen3(ids, attention_mask=None)   # causal-only; padding handles the mask
    return out.to(dtype)


def _text_context(backbone, hidden: torch.Tensor, tok) -> torch.Tensor:
    """The DiT's text context for one tokenized prompt, its emphasis applied (as ComfyUI:
    each token's adapter output is scaled by its weight)."""
    weights = tok.t5_weights
    return backbone.preprocess_text_embeds(
        hidden, tok.t5_ids.to(hidden.device),
        t5xxl_weights=None if weights is None else weights.to(hidden))


def _to_pil(img: torch.Tensor) -> Image.Image:
    img = ((img.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return Image.fromarray(img[0].permute(1, 2, 0).cpu().numpy())


# EasyCache warm-up calls that always compute (the paper uses 5-10 of 50 steps;
# 3 is ~10% of a 28-32 step run).
_EASY_WARMUP = 3


def _make_teacache(thresh: float, coeffs: "Sequence[float] | None", cfg_scale: float,
                   forecast: str = "hermite", rule: str = "drift",
                   uncond_scale: float = 1.0, sigma_floor: float = 0.0):
    """Build the per-CFG-branch TeaCache streams, or ``(None, None)`` when off;
    no uncond stream without CFG.

    ``forecast`` is ``"hermite"`` (HiCache, order 2, σ=0.5) or ``"taylor"``
    (order 1). ``rule`` is ``"drift"`` (optionally calibrated by ``coeffs``) or
    ``"easy"`` (EasyCache; ``thresh`` is its τ and ``coeffs`` are dropped).
    ``uncond_scale`` > 1 loosens the uncond stream's threshold. That is a knob
    to measure, not a free win: at CFG s an uncond error enters the guided
    velocity with weight |1 − s| (3.5 at s = 4.5). Applies under both rules.
    ``sigma_floor`` > 0 makes both streams compute every step below that σ."""
    if thresh <= 0:
        return None, None
    if rule not in ("drift", "easy"):
        raise ValueError(f"teacache_rule must be 'drift' or 'easy'; got {rule!r}")
    kwargs: dict = {} if coeffs is None or rule == "easy" else {"coefficients": coeffs}
    kwargs["sigma_floor"] = sigma_floor
    if rule == "easy":
        kwargs.update(rule="easy", warmup=_EASY_WARMUP)
    if forecast == "hermite":
        kwargs.update(basis="hermite", max_order=2, sigma=0.5)
    elif forecast != "taylor":
        raise ValueError(f"teacache_forecast must be 'taylor' or 'hermite'; got {forecast!r}")
    cond = TeaCache(thresh, **kwargs)
    uncond = TeaCache(thresh * uncond_scale, **kwargs) if cfg_scale != 1.0 else None
    return cond, uncond


def _note_follow_miss(tc_cond, tc_uncond) -> None:
    """Count a step where the cond stream skipped but the uncond one computed
    (instrumentation; call after each uncond forward)."""
    if tc_cond is not None and tc_uncond is not None \
            and not tc_cond.last_computed and tc_uncond.last_computed:
        tc_uncond.follow_misses += 1


def _report_teacache(tc_cond, tc_uncond) -> None:
    if tc_cond is None:
        return
    msg = f"[teacache] cached {tc_cond.skips}/{tc_cond.calls} steps"
    if tc_uncond is not None:
        msg += (f" (cond), {tc_uncond.skips}/{tc_uncond.calls} (uncond); "
                f"{tc_uncond.follow_misses} follow misses")
    print(msg, flush=True)


def _slg_share(layers: tuple[int, ...], sigma: float, lo: float, hi: float) -> dict:
    """Backbone kwargs for the cond and skipped passes of an SLG step, so the skipped
    one resumes where it first differs. Empty outside the window."""
    return {"prefix": BlockPrefix(layers[0])} if layers and lo < sigma <= hi else {}


def _uncond_skip(layers: tuple[int, ...], sigma: float, lo: float, hi: float) -> dict:
    """Backbone kwargs for the uncond pass: skip ``layers`` inside the window."""
    return {"skip_layers": layers} if layers and lo < sigma <= hi else {}


_LOWRES_K = 2          # layout-band downsample factor (and the latent grid it needs: k * patch)
_LOWRES_GRID = _LOWRES_K * 2


# Calibrated half-res conditioning (NoiseShift, arXiv 2510.02307, re-fit for the pooled band):
# the backbone is told σ_c with λ(σ_c) = λ(σ) + γ(σ)·log k, λ = log((1 − σ)/σ); γ = 1 is the
# pooled σ'. γ minimised the half-res x0's distance to the full-res model's pooled x0 on
# AnimaFranken v1.3, 6 images x 2 noises per σ (9-26% lower error than γ = 1).
_LOWRES_CAL_SIGMA = (0.90, 0.97, 0.98, 0.99, 0.997)
_LOWRES_CAL_GAMMA = (1.2, 1.2, 1.3, 1.6, 2.0)


def _lowres_cond_sigma(s: float, k: int) -> float:
    """The calibrated conditioning σ for a half-res call at σ = ``s``."""
    if s >= 1.0:
        return 1.0
    xs, gs = _LOWRES_CAL_SIGMA, _LOWRES_CAL_GAMMA
    if s <= xs[0]:
        gamma = gs[0]
    elif s >= xs[-1]:
        gamma = gs[-1]
    else:
        j = next(i for i in range(1, len(xs)) if s <= xs[i])
        gamma = gs[j - 1] + (gs[j] - gs[j - 1]) * (s - xs[j - 1]) / (xs[j] - xs[j - 1])
    return 1.0 / (1.0 + math.exp(math.log((1.0 - s) / s) + gamma * math.log(k)))


def _lowres_backbone(backbone, lowres_sigma: float, calibrated: bool = False):
    """Wrap ``backbone`` so every call at σ >= ``lowres_sigma`` (the layout band) runs on a
    2x-downsampled latent and returns a full-res velocity; the sampler itself stays full res.

    x_σ = (1-σ)·x0 + σ·ε averaged over k x k pixels keeps the signal and cuts the noise std
    by k, so pool(x_σ)/a with a = (1-σ) + σ/k is a flow sample at σ' = (σ/k)/a. The backbone
    predicts x0 there, which is upsampled and turned back into the velocity at (x, σ).
    ``lowres_sigma`` <= 0 returns ``backbone`` itself: the call path is unchanged. Low-res calls
    drop ``teacache`` (its state is shape-bound); other kwargs, e.g. SLG's ``prefix`` and
    ``skip_layers``, pass through (one σ per step, so one resolution per step). ``calibrated``
    tells the backbone :func:`_lowres_cond_sigma` instead of σ' and reads its x0 at that σ."""
    if lowres_sigma <= 0:
        return backbone
    k = _LOWRES_K

    def call(x, t, ctx, *a, **kw):
        s = float(t.flatten()[0])
        if s < lowres_sigma:
            return backbone(x, t, ctx, *a, **kw)
        if "teacache" in kw:
            kw["teacache"] = None
        xf = x.squeeze(2).float()
        h, w = xf.shape[-2:]
        ph, pw = -h % _LOWRES_GRID, -w % _LOWRES_GRID
        xp = F.pad(xf, (0, pw, 0, ph), mode="replicate") if ph or pw else xf
        amp = (1.0 - s) + s / k
        s2 = (s / k) / amp
        xl = F.avg_pool2d(xp, k) / amp
        if calibrated:
            s2 = _lowres_cond_sigma(s, k)
        vl = backbone(xl.to(x.dtype).unsqueeze(2), torch.full_like(t, s2), ctx, *a, **kw).squeeze(2).float()
        x0 = F.interpolate(xl - s2 * vl, scale_factor=k, mode="bilinear", align_corners=False)
        if ph or pw:
            x0 = x0[..., :h, :w]
        return ((xf - x0) / s).to(x.dtype).unsqueeze(2)

    return call


def _anima_lowres(model: "ModelBundle", lowres_sigma: float) -> float:
    """Validated half-res layout threshold (0 = off). A CUDA Graph records one input shape
    and a compiled forward would recompile for the second one."""
    lowres_sigma = float(lowres_sigma or 0.0)
    if not 0.0 <= lowres_sigma <= 1.0:
        raise ValueError(f"lowres_sigma must be in [0, 1]; got {lowres_sigma}")
    if lowres_sigma > 0:
        if model.policy.cuda_graphs:
            raise ValueError("Half-res layout is incompatible with CUDA Graphs. Set lowres_sigma to 0 "
                             "or reload the model without the CUDA Graphs flag.")
        if model.policy.compile:
            raise ValueError("Half-res layout is incompatible with torch.compile. Set lowres_sigma to 0 "
                             "or reload the model without the compile flag.")
    return lowres_sigma


_ONSET_SAMPLERS = ("cogent3_pump_onset", "secant_onset", "cogent3_pump_onset_reward", "secant_onset_reward")


def _onset_lowres_sigma(sampler: str, lowres_sigma: float, reward: bool = False) -> float:
    """``cogent3_pump_onset``, ``secant_onset`` and their ``_reward`` versions run their
    sub-stepped band at half res: on
    when the caller left it off, and never below the band it sub-steps. The reward samplers
    do the same, but only with a ``reward`` function (without one they are plain cogent3).
    Out-of-range values pass on to validation."""
    lowres_sigma = float(lowres_sigma or 0.0)
    if (sampler not in _ONSET_SAMPLERS and not (reward and sampler in REWARD_SAMPLERS)
            or not 0.0 <= lowres_sigma <= 1.0):
        return lowres_sigma
    return ONSET_SIGMA if lowres_sigma == 0.0 else min(lowres_sigma, ONSET_SIGMA)


def _fdg_lowpass(d: torch.Tensor) -> torch.Tensor:
    """The coarse part of ``d``: one Laplacian-pyramid level (5-tap binomial blur, half-size
    resample and back, blur)."""
    c, (h, w) = d.shape[1], d.shape[-2:]
    k1 = d.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    k = (k1[:, None] * k1[None, :]).expand(c, 1, 5, 5)

    def blur(z):
        return F.conv2d(F.pad(z, (2, 2, 2, 2), mode="reflect"), k, groups=c)

    lo = F.interpolate(blur(d), size=(h // 2, w // 2), mode="bilinear", align_corners=False)
    return blur(F.interpolate(lo, size=(h, w), mode="bilinear", align_corners=False))


def _cfg_combine(v_cond, v_uncond, scale: float, fdg_low: float, sigma: float):
    """CFG, or below the layout band (σ < ``ONSET_SIGMA``) frequency-decoupled guidance
    (Sadat et al. 2025): the coarse part of the guidance delta gets ``scale·fdg_low``, the
    fine part keeps ``scale``. The split is linear, so doing it on the velocity equals doing
    it on x0. Above the band the coarse guidance stays whole: it decides the layout."""
    d = v_cond - v_uncond
    v = v_uncond + scale * d
    if fdg_low >= 1.0 or sigma >= ONSET_SIGMA:
        return v
    return v - (scale * (1.0 - fdg_low)) * _fdg_lowpass(d.float()).to(d.dtype)


def _cfg_breaks(sigmas, cfg_scale: float, lo: float, hi: float, fdg_low: float,
                slg_layers: tuple[int, ...] = (), uncond_skip: tuple[int, ...] = (),
                skip_lo: float = 0.0, skip_hi: float = 0.0) -> tuple[int, ...]:
    """Steps whose x0 jumps because the guidance formula changed since the previous step:
    CFG switching on or off (the ``lo < σ <= hi`` test the denoise closures use),
    frequency-decoupled guidance taking over below ``ONSET_SIGMA`` (:func:`_cfg_combine`),
    or SLG / uncond skip entering or leaving its window ``(skip_lo, skip_hi]``."""
    def mode(s: float) -> tuple[int, bool]:
        if cfg_scale == 1.0 or not lo < s <= hi:
            cfg = 0
        else:
            cfg = 1 if fdg_low >= 1.0 or s >= ONSET_SIGMA else 2
        return cfg, skip_lo < s <= skip_hi and bool(slg_layers or (uncond_skip and cfg))

    modes = [mode(float(s)) for s in sigmas[:-1]]
    return tuple(i for i in range(1, len(modes)) if modes[i] != modes[i - 1])


def _anima_fdg(fdg_low: float) -> float:
    """Validated coarse-guidance factor (1 = plain CFG)."""
    fdg_low = float(fdg_low)
    if not 0.0 <= fdg_low <= 1.0:
        raise ValueError(f"fdg_low must be in [0, 1]; got {fdg_low}")
    return fdg_low


_REWARD_LOOKAHEAD_EVALS = 6


def _dpmpp_2m_lookahead(denoise, x: torch.Tensor, sigma: float, evals: int, shift: float) -> torch.Tensor:
    """Deterministic DPM-Solver++(2M) (flow, eta 0) from ``(x, sigma)`` to 0 in ``evals``
    model calls, on a shift-``shift`` grid even in the shifted timestep; returns the final x0."""
    u0 = sigma / (shift - (shift - 1.0) * sigma)
    sig = [shift * u / (1.0 + (shift - 1.0) * u) for u in np.linspace(u0, 0.0, evals + 1)]
    sig[0] = sigma
    ones = x.new_ones([x.shape[0]])
    lam = lambda s: math.log((1.0 - s) / s)
    d_prev = h_prev = None
    for i in range(evals):
        s, sn = sig[i], sig[i + 1]
        d = denoise(x, s * ones)
        if sn <= 0:
            return d
        h = lam(sn) - lam(s)
        if d_prev is None:
            dd = d
        else:
            r = h_prev / h
            dd = (1.0 + 1.0 / (2.0 * r)) * d - (1.0 / (2.0 * r)) * d_prev
        x = (sn / s) * (x - (1.0 - s) * dd) + (1.0 - sn) * dd
        d_prev, h_prev = d, h
    return x


def _reward_score_fn(model: "ModelBundle", reward_fn, cond_ctx, uncond_ctx, cfg_scale: float,
                     cfg_lo: float, cfg_hi: float, shift: float, tick: Callable[[], None],
                     evals: int = _REWARD_LOOKAHEAD_EVALS, looks: "list | None" = None):
    """``score_fn(x, sigma)`` for the reward samplers (:data:`~diffucore.sampling.samplers.REWARD_SAMPLERS`):
    a cheap look at where particle ``x`` is heading. An ``evals``-call deterministic DPM++(2M)
    lookahead to x0 with every call at half res (same CFG band, no SLG, no TeaCache), the
    x0 2x average-pooled, VAE-decoded and handed to ``reward_fn`` (``[B, 3, H, W]`` in
    [-1, 1] to ``Tensor[B]``). ``tick`` runs before each model call (cancel point). ``looks``
    collects the pooled latents on the CPU, for :func:`anima_reward_pick`."""
    policy = model.policy
    dtype = policy.compute_dtype
    backbone = model.backbone
    run = _lowres_backbone(backbone, 1e-4)

    def denoise(x_in, sigma_b):
        tick()
        s = float(sigma_b.max())
        x_5d, t = x_in.to(dtype).unsqueeze(2), sigma_b.to(dtype)
        v = run(x_5d, t, cond_ctx).squeeze(2)
        if cfg_scale != 1.0 and cfg_lo < s <= cfg_hi:
            v = _cfg_combine(v, run(x_5d, t, uncond_ctx).squeeze(2), cfg_scale, 1.0, s)
        return x_in.float() - sigma_b.float().view(-1, 1, 1, 1) * v.float()

    def score_fn(x, sigma):
        x0 = _dpmpp_2m_lookahead(denoise, x.float(), sigma, evals, shift)
        z = F.avg_pool2d(x0, 2)
        if looks is not None:
            looks.append(z.cpu())
        return _score_look(model, z, reward_fn)

    return score_fn


def _score_look(model: "ModelBundle", z: torch.Tensor, reward_fn) -> float:
    """``reward_fn`` on one lookahead latent, decoded with the model's VAE."""
    policy = model.policy
    with torch.no_grad():
        image, _ = vae_decode_safe(model.vae, model.vae.process_out(z.to(policy.vae_dtype)), policy)
    return float(reward_fn(image.float())[0])


def anima_reward_pick(model: "ModelBundle", looks: "list[torch.Tensor]", reward_fn) -> int:
    """The particle a reward run would finish on the model's current VAE, from the lookahead
    latents of an earlier run (``PipelineInfo.reward["looks"]``). When it is still that
    run's pick, its latent is also what a new run would sample."""
    policy = model.policy
    with (perf_context(policy), staged([model.vae], policy.device, policy.offload_idle),
          torch.inference_mode()):
        return best_particle([_score_look(model, z.to(policy.device), reward_fn) for z in looks])


def _decode(model: "ModelBundle", x: torch.Tensor):
    policy = model.policy
    with torch.no_grad(), staged([model.vae], policy.device, policy.offload_idle):
        z = model.vae.process_out(x.to(policy.vae_dtype))
        image, decode_mode = vae_decode_safe(model.vae, z, policy)
    return _to_pil(image), decode_mode


def _counting(callback, counter: list):
    """``callback`` that also counts its calls in ``counter[0]``."""
    def wrapped(*args):
        counter[0] += 1
        callback(*args)
    return wrapped


def _refuse_skip(model: "ModelBundle", teacache_thresh: float, what: str, off: str) -> None:
    """TeaCache could reuse a residual cached from an unskipped pass, a CUDA Graph
    records one block list, and a compiled forward ignores ``skip_layers``, which
    would silently turn the skip off."""
    if teacache_thresh > 0:
        raise ValueError(f"{what} is incompatible with TeaCache. {off} or disable TeaCache.")
    if model.policy.cuda_graphs:
        raise ValueError(f"{what} is incompatible with CUDA Graphs. {off} or reload "
                         "the model without the CUDA Graphs flag.")
    if model.policy.compile:
        raise ValueError(f"{what} is incompatible with torch.compile. {off} or reload "
                         "the model without the compile flag.")


def _anima_slg(model: "ModelBundle", layers, scale: float, start: float, stop: float,
               teacache_thresh: float) -> tuple[int, ...]:
    """Validated SLG blocks."""
    layers = validate_slg(layers, scale, start, stop, len(model.backbone.blocks))
    if layers:
        _refuse_skip(model, teacache_thresh, "SLG", "Set the SLG scale to 0")
    return layers


def _anima_uncond_skip(model: "ModelBundle", layers, teacache_thresh: float) -> tuple[int, ...]:
    """Validated blocks for the uncond pass to skip (none by default)."""
    depth = len(model.backbone.blocks)
    layers = tuple(sorted({int(i) for i in layers or ()}))
    if any(not 0 <= i < depth for i in layers):
        raise ValueError(f"uncond_skip_layers must be block indices in [0, {depth}); got {list(layers)}")
    if layers:
        _refuse_skip(model, teacache_thresh, "Uncond skip", "Clear the uncond skip blocks")
    return layers


# Frame places the reference on the image's own grid, one untrained time step away, so the
# model blends co-located tokens into see-through ghosts. Reading it only in the layout
# steps keeps its pose and framing, and the later steps clear the ghosts.
_FRAME_SIGMA_MIN = 0.8


def _reference_sigma_min(placement: str, sigma_min: "float | None") -> float:
    if sigma_min is not None:
        return sigma_min
    return _FRAME_SIGMA_MIN if placement == "frame" else 0.0


def _reference_size(image: Image.Image, width: int, height: int) -> tuple[int, int]:
    """The reference's own aspect at no more than the image's area (and never
    upscaled), on the 16 px grid."""
    iw, ih = image.size
    scale = min(1.0, math.sqrt(width * height / (iw * ih)))
    return max(16, round(iw * scale / 16) * 16), max(16, round(ih * scale / 16) * 16)


def _encode_reference(model: "ModelBundle", image: Image.Image, width: int, height: int,
                      seed: "int | None") -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's DiT-space latent and the fixed noise it is noised with (seed + 1)."""
    policy = model.policy
    device, dtype = policy.device, policy.compute_dtype
    rw, rh = _reference_size(image, width, height)
    pixels = preprocess_image(image, rw, rh).to(device, policy.vae_dtype)
    with torch.no_grad(), no_cudnn_autotune(), staged([model.vae], device, policy.offload_idle):
        z = model.vae.encode(pixels)
        if z.dtype == torch.float16 and not torch.isfinite(z).all():
            vae_fallback_to_fp32(model.vae, policy)
            z = model.vae.encode(pixels.float())
        z = model.vae.process_in(z).to(dtype)
    gen = torch.Generator(device=device).manual_seed(seed + 1) if seed is not None else None
    return z, torch.randn(z.shape, generator=gen, device=device, dtype=dtype)


def _reference_backbone(backbone, ref: RefAttention, z_ref: torch.Tensor, noise_ref: torch.Tensor,
                        write_ctx: torch.Tensor, plain_ctx, ref_sigma: "float | None",
                        sigma_max: float = 1.0, full_w: "int | None" = None, sigma_min: float = 0.0):
    """Wrap ``backbone`` so each call reads the reference keys/values in ``ref``. They are
    written by a reference forward on ``write_ctx`` at the call's own σ (``z_ref`` noised
    with the fixed ``noise_ref``) when ``ref_sigma`` is None, else once at ``ref_sigma``.
    Calls on ``plain_ctx`` (the uncond context for a cond-only reference) or outside
    [``sigma_min``, ``sigma_max``] run without it. A call narrower than ``full_w`` (the image's latent width,
    e.g. a half-res layout call) gets the reference pooled by the same factor."""
    written = [None]

    def call(x, t, ctx, *a, **kw):
        s = float(t.flatten()[0])
        if ctx is plain_ctx or s > sigma_max or s < sigma_min:
            return backbone(x, t, ctx, *a, **kw)
        if ref_sigma is not None:
            s = ref_sigma
        if written[0] != (s, x.shape):
            zr, nr = z_ref, noise_ref
            k = round(full_w / x.shape[-1]) if full_w and x.shape[-1] < full_w else 1
            if k > 1:
                # Unpooled, the reference outnumbers the image's tokens k² to 1 at k x its scale.
                zr = F.avg_pool2d(z_ref.float(), k).to(z_ref.dtype)
                nr = (F.avg_pool2d(noise_ref.float(), k) * k).to(noise_ref.dtype)
            ref.mode = "write"
            ref.side_offset = x.shape[-1] // 2
            xr = ((1.0 - s) * zr + s * nr).unsqueeze(2)
            backbone(xr, torch.full((1,), s, device=t.device, dtype=t.dtype), write_ctx, ref=ref)
            written[0] = (s, x.shape)
        ref.mode = "read"
        return backbone(x, t, ctx, *a, ref=ref, **kw)

    return call


def anima_text_to_image(
    model: "ModelBundle",
    prompt: str,
    negative_prompt: str = "",
    *,
    steps: int = 20,
    cfg_scale: float = 4.0,
    cfg_interval_start: float = 0.0,
    cfg_interval_end: float = 1.0,
    slg_layers: "tuple[int, ...] | list[int] | None" = None,
    slg_scale: float = 0.0,
    slg_start: float = 0.0,
    slg_stop: float = 1.0,
    cfg_sigmas: "tuple[float, float] | None" = None,
    slg_sigmas: "tuple[float, float] | None" = None,
    uncond_skip_layers: "tuple[int, ...] | list[int] | None" = None,
    shift: float = 3.0,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    sampler: str = "euler",
    scheduler: str = "flow",
    curvature: float = 0.25,
    eta_max: float = 1.0,
    rsi_rate: float = 0.25,
    rsi_trust: float = 1.0,
    rsi_gate: bool = True,
    gate_reduce: str = "all",
    beta_alpha: float = 0.6,
    beta_beta: float = 0.6,
    lq_threshold: float = 0.025,
    bm_weight: float = 0.5,
    bm_alpha1: float = 0.8, bm_beta1: float = 2.0,
    bm_alpha2: float = 3.0, bm_beta2: float = 0.7,
    oss_sigmas: "torch.Tensor | list[float] | None" = None,
    teacache_thresh: float = 0.0,
    teacache_coefficients: "Sequence[float] | None" = None,
    teacache_forecast: str = "hermite",
    teacache_rule: str = "drift",
    teacache_uncond_scale: float = 1.0,
    teacache_sigma_floor: float = 0.0,
    lowres_sigma: float = 0.0,
    lowres_calibrated: bool = False,
    fdg_low: float = 1.0,
    forecast_ratio: float = 0.0,
    forecast_sigma: float = 0.75,
    reward_fn: "Callable[[torch.Tensor], torch.Tensor] | None" = None,
    reward_evals: int = _REWARD_LOOKAHEAD_EVALS,
    reference_image: "Image.Image | None" = None,
    reference_placement: str = "side",
    reference_sigma: "float | None" = None,
    reference_uncond: bool = True,
    reference_blocks: "Sequence[int] | None" = None,
    reference_sigma_max: float = 1.0,
    reference_sigma_min: "float | None" = None,
    progress_callback: Callable[[int, int], None] | None = None,
    preview_callback: Callable[[object], None] | None = None,
    return_info: bool = False,
) -> Image.Image:
    """Drive Anima's text-to-image path end-to-end.

    ``shift`` sets the rectified-flow schedule (Anima trains at 3.0).
    ``cfg_interval_start``/``cfg_interval_end`` restrict CFG to that fraction of
    the run (Kynkäänniemi et al., 2024), skipping the uncond forward outside it.
    ``sampler`` is any of :data:`_ANIMA_SAMPLERS` (``"euler"`` is the exact
    closed-form flow step). ``scheduler`` is ``"flow"``, ``"flow_dyn"``
    (resolution-aware shift, ignoring ``shift``), ``"oss"`` (needs
    ``oss_sigmas``) or any flow table scheduler.

    ``teacache_thresh`` > 0 enables TeaCache (arXiv:2411.19108); see
    :func:`_make_teacache` for ``teacache_forecast``, ``teacache_rule``,
    ``teacache_uncond_scale`` and ``teacache_sigma_floor``.

    ``slg_layers`` with ``slg_scale`` > 0 adds Skip Layer Guidance: a third forward,
    the cond branch with those blocks skipped, adding ``slg_scale·(cond − skipped)``
    on steps ``slg_start <= i / n < slg_stop``. At CFG 1 it builds on the skipped
    branch, so scale 1 is plain cond. Not with TeaCache or CUDA Graphs.

    ``cfg_sigmas`` and ``slg_sigmas``, each ``(lo, hi)``, give those two windows in σ
    instead (on while ``lo < σ <= hi``), so they stay put when the scheduler, step count
    or strength changes. They replace ``cfg_interval_*`` and ``slg_start``/``slg_stop``.

    ``uncond_skip_layers`` skips those blocks in the uncond forward on the same
    steps (ComfyUI's SkipLayerGuidanceDiTSimple): no extra forward, independent of
    ``slg_scale``. Same restrictions as SLG.

    ``lowres_sigma`` > 0 runs every backbone call at σ >= that value on a 2x-downsampled
    latent (see :func:`_lowres_backbone`): faster, but changes the image for a given seed.
    ``lowres_calibrated`` makes those calls condition on a calibrated σ instead of the
    pooled σ' (no effect while the half-res band is off).
    ``fdg_low`` < 1 scales the coarse part of the CFG delta by that factor below σ 0.90
    (see :func:`_cfg_combine`).
    Not with CUDA Graphs or torch.compile.

    ``forecast_ratio`` > 0 skips the model on that share of the steps below σ ``forecast_sigma``
    and feeds the sampler an EWMA of earlier x0 estimates instead (see
    :class:`~diffucore.sampling.EwmaForecaster`); it changes the image for a given seed.

    ``reward_fn`` (images ``[B, 3, H, W]`` in [-1, 1] to ``Tensor[B]``) switches the
    reward samplers (:data:`~diffucore.sampling.samplers.REWARD_SAMPLERS`) from their plain sampler to a
    best-of-k layout pick: it scores a half-res lookahead of each particle (see
    :func:`_reward_score_fn`) and forces the half-res layout band. Each particle keeps its own EWMA forecast state.
    ``reward_evals`` is the number of model calls in each particle's lookahead (fewer is faster
    and changes which particle some seeds pick).

    ``reference_image`` turns on reference attention (:class:`RefAttention`): every DiT call
    also attends to that image's keys/values, placed per ``reference_placement``. They come
    from a reference forward at each call's σ (``reference_sigma`` None) or once at
    ``reference_sigma``. ``reference_uncond`` False keeps the uncond pass plain, so CFG
    amplifies the reference. ``reference_blocks`` limits it to those blocks and
    ``reference_sigma_max`` / ``reference_sigma_min`` to calls at σ in that range
    (``reference_sigma_min`` None = 0.8 for ``"frame"``, else 0). Not with
    TeaCache, CUDA Graphs or torch.compile; the reward lookahead runs without it.
    """
    if sampler not in _ANIMA_SAMPLERS:
        raise ValueError(f"Anima sampler must be one of {sorted(_ANIMA_SAMPLERS)}; got {sampler!r}")
    if reference_image is not None:
        _refuse_skip(model, teacache_thresh, "Reference attention", "Remove the reference image")
    reward = reward_fn is not None and sampler in REWARD_SAMPLERS
    if reward_evals < 1:
        raise ValueError(f"reward_evals must be >= 1; got {reward_evals}")
    forecast = EwmaForecaster.for_architecture(model.spec.architecture, forecast_ratio, forecast_sigma)
    if scheduler not in _ANIMA_SCHEDULERS:
        raise ValueError(f"Anima scheduler must be one of {_ANIMA_SCHEDULERS}; got {scheduler!r}")
    policy = model.policy
    device, dtype = policy.device, policy.compute_dtype

    # Spatial dims must be divisible by VAE-stride·patch = 8·2 = 16.
    if width % 16 or height % 16:
        raise ValueError(f"width/height must be divisible by 16; got {width}x{height}")
    if cfg_sigmas is not None:
        cfg_sigmas = validate_sigma_window(cfg_sigmas, "cfg_sigmas")
    if slg_sigmas is not None:
        slg_sigmas = validate_sigma_window(slg_sigmas, "slg_sigmas")
    slg_layers = _anima_slg(model, slg_layers, slg_scale, slg_start, slg_stop, teacache_thresh)
    uncond_skip = _anima_uncond_skip(model, uncond_skip_layers, teacache_thresh)
    lowres_sigma = _anima_lowres(model, _onset_lowres_sigma(sampler, lowres_sigma, reward))
    fdg_low = _anima_fdg(fdg_low)

    with perf_context(policy):
        # The post-adapter context depends only on the prompt pair, so a repeat
        # skips tokenize + encode + adapter (and the encoder's offload round
        # trip). Checked before staged() so a hit never stages the encoder.
        cache = model.cond_cache
        cache_key = (prompt, negative_prompt)
        cached_ctx = cache.get(cache_key) if cache is not None else None

        if cached_ctx is None:
            # 1. tokenize cond + uncond
            cond_tok = model.tokenizer(prompt)
            uncond_tok = model.tokenizer(negative_prompt)

            # 2. encode with Qwen3 (staged onto device when offloading)
            with staged([model.text_encoder], device, policy.offload_idle):
                qwen_dtype = next(model.text_encoder.parameters()).dtype
                cond_hidden = _qwen_encode(model.text_encoder, cond_tok.qwen_ids, cond_tok.qwen_mask, device, dtype)
                uncond_hidden = _qwen_encode(model.text_encoder, uncond_tok.qwen_ids, uncond_tok.qwen_mask, device, dtype)
                del qwen_dtype

        # 3. σ schedule, init noise
        sched_shift = shift
        if scheduler == "flow":
            sigmas = flow_matching_schedule(steps, shift=shift, device=device, dtype=torch.float32)
        elif scheduler == "flow_dyn":
            sched_shift = flow_matching_dynamic_shift((height // 16) * (width // 16))
            sigmas = flow_matching_schedule(steps, shift=sched_shift, device=device, dtype=torch.float32)
        elif scheduler == "oss":
            if oss_sigmas is None:
                raise ValueError(
                    "scheduler='oss' needs a pre-calibrated schedule. Run "
                    "diffucore.sampling.calibrate_oss_schedule on this model/resolution "
                    "and pass the result as oss_sigmas."
                )
            s = torch.as_tensor(oss_sigmas, device=device, dtype=torch.float32)
            sigmas = s if float(s[-1]) == 0.0 else append_zero(s)
        else:
            sigmas = flow_table_schedule(scheduler, shift, steps, alpha=beta_alpha,
                                         beta=beta_beta, threshold_noise=lq_threshold,
                                         bm_weight=bm_weight, bm_alpha1=bm_alpha1,
                                         bm_beta1=bm_beta1, bm_alpha2=bm_alpha2,
                                         bm_beta2=bm_beta2,
                                         device=device, dtype=torch.float32)
        h_lat, w_lat = height // 8, width // 8
        gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        x = torch.randn(1, 16, h_lat, w_lat, generator=gen, device=device, dtype=dtype)
        # σ_max == 1, so the initial state is exactly pure noise.
        if reference_image is not None:
            z_ref, noise_ref = _encode_reference(model, reference_image, width, height, seed)

        # CFG only while σ in (lo, hi]. (0, 1) = always.
        cfg_lo, cfg_hi = cfg_sigmas or guidance_interval_bounds(sigmas, cfg_interval_start, cfg_interval_end)
        skip_lo, skip_hi = slg_sigmas or slg_window_bounds(sigmas, slg_start, slg_stop)
        forecast.plan(sigmas)

        # 4. integrate the rectified-flow ODE/SDE
        backbone = model.backbone
        run = backbone
        # One TeaCache stream per CFG branch; their modulated inputs coincide.
        tc_cond, tc_uncond = _make_teacache(teacache_thresh, teacache_coefficients, cfg_scale,
                                            teacache_forecast, teacache_rule,
                                            teacache_uncond_scale, teacache_sigma_floor)
        # The reward samplers decode their lookaheads, so the VAE is on the device for the run.
        i_score = reward_score_index(sigmas) if reward else None
        vae_stage = staged([model.vae], device, policy.offload_idle) if i_score is not None else nullcontext()
        # staged() outside inference_mode: weights moved under inference mode
        # become inference tensors that break later in-place LoRA.
        with vae_stage, staged([backbone], device, policy.offload_unet), torch.inference_mode():
            # Run the LLM-Adapter once per generation (both contexts come off the
            # cache on a hit) and feed the DiT the prepared context.
            if cached_ctx is None:
                with fp32_accumulation():
                    cond_ctx = _text_context(backbone, cond_hidden, cond_tok)
                    uncond_ctx = _text_context(backbone, uncond_hidden, uncond_tok)
                if cache is not None:
                    cache.put(cache_key, {"cond_ctx": cond_ctx.detach().to("cpu"),
                                          "uncond_ctx": uncond_ctx.detach().to("cpu")})
            else:
                cond_ctx = cached_ctx["cond_ctx"].to(device)
                uncond_ctx = cached_ctx["uncond_ctx"].to(device)
            if reference_image is not None:
                ref = RefAttention(reference_placement, blocks=reference_blocks)
                run = _reference_backbone(backbone, ref, z_ref, noise_ref, cond_ctx,
                                          None if reference_uncond else uncond_ctx, reference_sigma,
                                          reference_sigma_max, full_w=width // 8,
                                          sigma_min=_reference_sigma_min(reference_placement,
                                                                         reference_sigma_min))
            run = _lowres_backbone(run, lowres_sigma, lowres_calibrated)
            reward_info = None
            rsi_info = None
            if sampler == "euler":
                total = len(sigmas) - 1
                with _step_progress(total, progress_callback, preview_callback) as on_step:
                    for i in range(total):
                        sigma, sigma_next = sigmas[i], sigmas[i + 1]
                        x_5d = x.unsqueeze(2)                     # (B, C, 1, H, W)
                        t = torch.full((1,), sigma.item(), device=device, dtype=dtype)

                        if forecast.skips(i):
                            v = forecast.velocity(x, sigma)
                            denoised = forecast.level.to(dtype)
                        else:
                            share = _slg_share(slg_layers, float(sigma), skip_lo, skip_hi)
                            v_cond = run(x_5d, t, cond_ctx, teacache=tc_cond, **share).squeeze(2)
                            if cfg_scale == 1.0 or not (cfg_lo < float(sigma) <= cfg_hi):
                                v = v_cond
                            else:
                                # CUDA Graphs returns a view of the static output
                                # buffer, which the uncond replay overwrites: clone
                                # the cond output first.
                                if policy.cuda_graphs:
                                    v_cond = v_cond.clone()
                                v_uncond = run(x_5d, t, uncond_ctx, teacache=tc_uncond,
                                                    **_uncond_skip(uncond_skip, float(sigma), skip_lo, skip_hi)).squeeze(2)
                                _note_follow_miss(tc_cond, tc_uncond)
                                v = _cfg_combine(v_cond, v_uncond, cfg_scale, fdg_low, float(sigma))
                            if share:
                                v_skip = run(x_5d, t, cond_ctx, skip_layers=slg_layers, **share).squeeze(2)
                                v = (v if cfg_scale != 1.0 else v_skip) + slg_scale * (v_cond - v_skip)

                            # CONST flow: denoised = x − σ·v; the Euler step
                            # x + (σ_next − σ)·v is exact for a constant x0.
                            denoised = x - sigma.to(dtype) * v
                            forecast.observe(denoised)
                        x = x + (sigma_next - sigma).to(dtype) * v
                        on_step(i, sigma, x, denoised)
            else:  # registry samplers: CONST x0 estimate, fp32 solver math like ComfyUI
                def denoise(x_in, sigma_b):
                    """``model(x, σ) -> x0``: CFG velocity, returned as the CONST
                    x0 estimate ``x − σ·v`` in fp32."""
                    x_5d = x_in.to(dtype).unsqueeze(2)
                    t = sigma_b.to(dtype)
                    share = _slg_share(slg_layers, float(sigma_b.max()), skip_lo, skip_hi)
                    v_cond = run(x_5d, t, cond_ctx, teacache=tc_cond, **share).squeeze(2)
                    if cfg_scale == 1.0 or not (cfg_lo < float(sigma_b.max()) <= cfg_hi):
                        v = v_cond
                    else:
                        if policy.cuda_graphs:  # the uncond replay overwrites v_cond's buffer
                            v_cond = v_cond.clone()
                        v_uncond = run(x_5d, t, uncond_ctx, teacache=tc_uncond,
                                            **_uncond_skip(uncond_skip, float(sigma_b.max()), skip_lo, skip_hi)).squeeze(2)
                        _note_follow_miss(tc_cond, tc_uncond)
                        v = _cfg_combine(v_cond, v_uncond, cfg_scale, fdg_low, float(sigma_b.max()))
                    if share:
                        v_skip = run(x_5d, t, cond_ctx, skip_layers=slg_layers, **share).squeeze(2)
                        v = (v if cfg_scale != 1.0 else v_skip) + slg_scale * (v_cond - v_skip)
                    sig = sigma_b.float().view(-1, 1, 1, 1)
                    return x_in.float() - sig * v.float()

                denoise = forecast.wrap(denoise)
                kwargs = {}
                if sampler in _FLOW_AWARE_SAMPLERS:
                    kwargs = dict(generator=gen, model_type="flow", shift=sched_shift)
                elif sampler in ("exp_heun_2_x0", "uni_pc", "uni_pc_bh2"):  # deterministic, flow-aware
                    kwargs = dict(model_type="flow", shift=sched_shift)
                if sampler in ("secant", "secant_anneal", "secant_onset", "secant_anneal_reward",
                               "secant_onset_reward"):
                    kwargs.setdefault("generator", gen)
                    kwargs["curvature"] = curvature
                # aether is stochastic but takes no model_type/shift.
                if sampler == "infinity_aether":
                    kwargs["generator"] = gen
                if sampler in ("euler_ancestral_anneal", "secant_anneal", "secant_onset", "cogent", "cogent3",
                               "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
                               "cogent3_reward", "secant_anneal_reward", "cogent3_pump_onset_reward",
                               "cogent3_pump_rate_reward", "secant_onset_reward"):
                    kwargs["eta_max"] = eta_max
                if sampler in ("cogent", "cogent3", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
                               "cogent3_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward"):
                    kwargs["gate_reduce"] = gate_reduce
                if sampler == "rsi":
                    rsi_info = kwargs["info"] = {}
                    kwargs["rsi_rate"] = rsi_rate
                    kwargs["rsi_trust"] = rsi_trust
                    kwargs["rsi_gate"] = rsi_gate
                    kwargs["breaks"] = _cfg_breaks(sigmas, cfg_scale, cfg_lo, cfg_hi, fdg_low,
                                                   slg_layers, uncond_skip, skip_lo, skip_hi)
                total, done = len(sigmas) - 1, [0]
                if sampler in REWARD_SAMPLERS:
                    # Progress counts every particle step plus the winner's remaining ones, so it
                    # only moves forward; the lookahead calls re-send the current count, which is
                    # where a cancel lands between particle steps.
                    reward_info = kwargs["info"] = {}
                    if i_score is not None:
                        total += (REWARD_SAMPLERS[sampler] - 1) * i_score
                        reward_info["looks"] = []
                        kwargs["score_fn"] = _reward_score_fn(
                            model, reward_fn, cond_ctx, uncond_ctx, cfg_scale, cfg_lo, cfg_hi, sched_shift,
                            lambda: progress_callback(done[0], total) if progress_callback else None,
                            reward_evals, reward_info["looks"])
                        kwargs["particle_state"] = (forecast.snapshot, forecast.restore)
                with _step_progress(total, progress_callback, preview_callback) as on_step:
                    if "score_fn" in kwargs:
                        on_step = _counting(on_step, done)
                    x = get_sampler(sampler)(denoise, x.float(), sigmas, callback=on_step, **kwargs)

        _report_teacache(tc_cond, tc_uncond)
        forecast.report()

        # 5. process_out then decode, tiled when requested or when free VRAM
        # can't host an untiled decode.
        image, decode_mode = _decode(model, x)
        info = PipelineInfo(vae_decode_mode=decode_mode, reward=reward_info or None, rsi=rsi_info,
                            latent=x.cpu() if reference_image is None else None)
        return (image, info) if return_info else image


def anima_img2img(
    model: "ModelBundle",
    prompt: str,
    init_image: Image.Image,
    negative_prompt: str = "",
    *,
    mask_image: "Image.Image | None" = None,
    strength: float = 0.75,
    steps: int = 20,
    cfg_scale: float = 4.0,
    cfg_interval_start: float = 0.0,
    cfg_interval_end: float = 1.0,
    slg_layers: "tuple[int, ...] | list[int] | None" = None,
    slg_scale: float = 0.0,
    slg_start: float = 0.0,
    slg_stop: float = 1.0,
    cfg_sigmas: "tuple[float, float] | None" = None,
    slg_sigmas: "tuple[float, float] | None" = None,
    uncond_skip_layers: "tuple[int, ...] | list[int] | None" = None,
    shift: float = 3.0,
    width: int = 1024,
    height: int = 1024,
    sampler: str = "euler",
    scheduler: str = "flow",
    seed: int | None = None,
    curvature: float = 0.25,
    eta_max: float = 1.0,
    rsi_rate: float = 0.25,
    rsi_trust: float = 1.0,
    rsi_gate: bool = True,
    gate_reduce: str = "all",
    beta_alpha: float = 0.6,
    beta_beta: float = 0.6,
    lq_threshold: float = 0.025,
    bm_weight: float = 0.5,
    bm_alpha1: float = 0.8, bm_beta1: float = 2.0,
    bm_alpha2: float = 3.0, bm_beta2: float = 0.7,
    oss_sigmas: "torch.Tensor | list[float] | None" = None,
    teacache_thresh: float = 0.0,
    teacache_coefficients: "Sequence[float] | None" = None,
    teacache_forecast: str = "hermite",
    teacache_rule: str = "drift",
    teacache_uncond_scale: float = 1.0,
    teacache_sigma_floor: float = 0.0,
    lowres_sigma: float = 0.0,
    lowres_calibrated: bool = False,
    fdg_low: float = 1.0,
    forecast_ratio: float = 0.0,
    forecast_sigma: float = 0.75,
    reference_image: "Image.Image | None" = None,
    reference_placement: str = "side",
    progress_callback: Callable[[int, int], None] | None = None,
    preview_callback: Callable[[object], None] | None = None,
    return_info: bool = False,
) -> Image.Image:
    """Anima image-to-image, or inpaint when ``mask_image`` is given (white =
    repaint). ``reference_image`` / ``reference_placement`` add reference
    attention as in :func:`anima_text_to_image`.

    Starts from the strength-noised init ``x_σ = (1-σ)·z0 + σ·ε``. For inpaint
    the keep region is pinned to ``z0`` at the x0 estimate each step (as SD's
    ``MaskedDenoiser`` does) and the original pixels are composited back after
    decode. SD-style sampler/scheduler names fall back to ``euler`` / ``flow``.
    """
    if sampler not in _ANIMA_SAMPLERS:
        sampler = "euler"
    if scheduler not in _ANIMA_SCHEDULERS:
        scheduler = "flow"
    if not 0.0 < strength <= 1.0:
        raise ValueError(f"strength must be in (0, 1], got {strength}")
    if width % 16 or height % 16:
        raise ValueError(f"width/height must be divisible by 16; got {width}x{height}")
    if cfg_sigmas is not None:
        cfg_sigmas = validate_sigma_window(cfg_sigmas, "cfg_sigmas")
    if slg_sigmas is not None:
        slg_sigmas = validate_sigma_window(slg_sigmas, "slg_sigmas")
    slg_layers = _anima_slg(model, slg_layers, slg_scale, slg_start, slg_stop, teacache_thresh)
    uncond_skip = _anima_uncond_skip(model, uncond_skip_layers, teacache_thresh)
    if reference_image is not None:
        _refuse_skip(model, teacache_thresh, "Reference attention", "Remove the reference image")
    lowres_sigma = _anima_lowres(model, _onset_lowres_sigma(sampler, lowres_sigma))
    fdg_low = _anima_fdg(fdg_low)
    forecast = EwmaForecaster.for_architecture(model.spec.architecture, forecast_ratio, forecast_sigma)
    policy = model.policy
    device, dtype = policy.device, policy.compute_dtype

    with perf_context(policy):
        # 1. tokenize + encode (shares t2i's resolution-independent cache)
        cache = model.cond_cache
        cache_key = (prompt, negative_prompt)
        cached_ctx = cache.get(cache_key) if cache is not None else None
        if cached_ctx is None:
            cond_tok = model.tokenizer(prompt)
            uncond_tok = model.tokenizer(negative_prompt)
            with staged([model.text_encoder], device, policy.offload_idle):
                cond_hidden = _qwen_encode(model.text_encoder, cond_tok.qwen_ids, cond_tok.qwen_mask, device, dtype)
                uncond_hidden = _qwen_encode(model.text_encoder, uncond_tok.qwen_ids, uncond_tok.qwen_mask, device, dtype)

        # 2. σ schedule, ComfyUI's denoise convention (Anima's reference): build
        # at int(steps/strength) and keep the last steps + 1, so strength < 1
        # still runs all `steps` (unlike SD/SDXL's A1111 convention).
        sched_shift = shift
        sched_steps = int(steps / strength)
        if scheduler == "flow":
            sigmas = flow_matching_schedule(sched_steps, shift=shift, device=device, dtype=torch.float32)
        elif scheduler == "flow_dyn":
            sched_shift = flow_matching_dynamic_shift((height // 16) * (width // 16))
            sigmas = flow_matching_schedule(sched_steps, shift=sched_shift, device=device, dtype=torch.float32)
        elif scheduler == "oss":
            if oss_sigmas is None:
                raise ValueError("scheduler='oss' needs a pre-calibrated schedule (oss_sigmas).")
            s = torch.as_tensor(oss_sigmas, device=device, dtype=torch.float32)
            sigmas = s if float(s[-1]) == 0.0 else append_zero(s)
        else:
            sigmas = flow_table_schedule(scheduler, shift, sched_steps, alpha=beta_alpha,
                                         beta=beta_beta, threshold_noise=lq_threshold,
                                         bm_weight=bm_weight, bm_alpha1=bm_alpha1,
                                         bm_beta1=bm_beta1, bm_alpha2=bm_alpha2,
                                         bm_beta2=bm_beta2,
                                         device=device, dtype=torch.float32)

        # 3. encode init → DiT-space latent z0; build the strength-noised start
        gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        pixels = preprocess_image(init_image, width, height).to(device, policy.vae_dtype)
        with torch.no_grad(), no_cudnn_autotune(), staged([model.vae], device, policy.offload_idle):
            z_vae = model.vae.encode(pixels)
            if z_vae.dtype == torch.float16 and not torch.isfinite(z_vae).all():
                # An fp16 encode overflow poisons the run; retry in fp32.
                vae_fallback_to_fp32(model.vae, policy)
                z_vae = model.vae.encode(pixels.float())
            z0 = model.vae.process_in(z_vae).to(dtype)
        # Keep the last steps + 1 σ. OSS is a fixed calibrated trajectory, so it
        # uses the A1111 start index instead.
        sigmas = sigmas[img2img_start(steps, strength):] if scheduler == "oss" \
            else sigmas[-(steps + 1):]
        sigma0 = sigmas[0].to(dtype)
        noise = torch.randn(z0.shape, generator=gen, device=device, dtype=dtype)
        x = (1.0 - sigma0) * z0 + sigma0 * noise            # x_σ = (1-σ)·z0 + σ·ε
        if reference_image is not None:
            z_ref, noise_ref = _encode_reference(model, reference_image, width, height, seed)

        mask_lat = None
        if mask_image is not None:
            m = mask_image.convert("L").resize((width // 8, height // 8), Image.BILINEAR)
            mask_lat = torch.from_numpy(np.asarray(m, dtype=np.float32) / 255.0)[None, None].to(device)
        z0_f = z0.float()

        # Guidance interval over the sliced schedule. (0, 1) = always.
        cfg_lo, cfg_hi = cfg_sigmas or guidance_interval_bounds(sigmas, cfg_interval_start, cfg_interval_end)
        skip_lo, skip_hi = slg_sigmas or slg_window_bounds(sigmas, slg_start, slg_stop)
        forecast.plan(sigmas)

        # 4. integrate against a CONST x0 closure (keep region pinned for inpaint)
        backbone = model.backbone
        # One TeaCache stream per CFG branch.
        tc_cond, tc_uncond = _make_teacache(teacache_thresh, teacache_coefficients, cfg_scale,
                                            teacache_forecast, teacache_rule,
                                            teacache_uncond_scale, teacache_sigma_floor)
        # staged() outside inference_mode (see t2i).
        with staged([backbone], device, policy.offload_unet), torch.inference_mode():
            # Adapter once per generation, cached across repeats (shared with t2i).
            if cached_ctx is None:
                with fp32_accumulation():
                    cond_ctx = _text_context(backbone, cond_hidden, cond_tok)
                    uncond_ctx = _text_context(backbone, uncond_hidden, uncond_tok)
                if cache is not None:
                    cache.put(cache_key, {"cond_ctx": cond_ctx.detach().to("cpu"),
                                          "uncond_ctx": uncond_ctx.detach().to("cpu")})
            else:
                cond_ctx = cached_ctx["cond_ctx"].to(device)
                uncond_ctx = cached_ctx["uncond_ctx"].to(device)
            run = backbone
            if reference_image is not None:
                run = _reference_backbone(backbone, RefAttention(reference_placement), z_ref, noise_ref,
                                          cond_ctx, None, None, full_w=width // 8,
                                          sigma_min=_reference_sigma_min(reference_placement, None))
            run = _lowres_backbone(run, lowres_sigma, lowres_calibrated)

            def predict_x0(x_in, sigma_b):
                x_5d = x_in.to(dtype).unsqueeze(2)
                t = sigma_b.to(dtype)
                share = _slg_share(slg_layers, float(sigma_b.max()), skip_lo, skip_hi)
                v_cond = run(x_5d, t, cond_ctx, teacache=tc_cond, **share).squeeze(2)
                if cfg_scale == 1.0 or not (cfg_lo < float(sigma_b.max()) <= cfg_hi):
                    v = v_cond
                else:
                    if policy.cuda_graphs:  # the uncond replay overwrites v_cond's buffer
                        v_cond = v_cond.clone()
                    v_uncond = run(x_5d, t, uncond_ctx, teacache=tc_uncond,
                                        **_uncond_skip(uncond_skip, float(sigma_b.max()), skip_lo, skip_hi)).squeeze(2)
                    _note_follow_miss(tc_cond, tc_uncond)
                    v = _cfg_combine(v_cond, v_uncond, cfg_scale, fdg_low, float(sigma_b.max()))
                if share:
                    v_skip = run(x_5d, t, cond_ctx, skip_layers=slg_layers, **share).squeeze(2)
                    v = (v if cfg_scale != 1.0 else v_skip) + slg_scale * (v_cond - v_skip)
                sig = sigma_b.float().view(-1, 1, 1, 1)
                return x_in.float() - sig * v.float()

            # The forecast stands in for the model's x0, so the keep region is pinned after it.
            forecast_x0 = forecast.wrap(predict_x0)

            def denoise(x_in, sigma_b):
                x0 = forecast_x0(x_in, sigma_b)
                if mask_lat is not None:
                    x0 = x0 * mask_lat + z0_f * (1.0 - mask_lat)
                return x0

            kwargs = {}
            if sampler in _FLOW_AWARE_SAMPLERS:
                kwargs = dict(generator=gen, model_type="flow", shift=sched_shift)
            elif sampler in ("exp_heun_2_x0", "uni_pc", "uni_pc_bh2"):  # deterministic, flow-aware
                kwargs = dict(model_type="flow", shift=sched_shift)
            if sampler in ("secant", "secant_anneal", "secant_onset", "secant_anneal_reward",
                           "secant_onset_reward"):
                kwargs.setdefault("generator", gen)
                kwargs["curvature"] = curvature
            # aether is stochastic but takes no model_type/shift.
            if sampler == "infinity_aether":
                kwargs["generator"] = gen
            if sampler in ("euler_ancestral_anneal", "secant_anneal", "secant_onset", "cogent", "cogent3",
                           "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
                           "cogent3_reward", "secant_anneal_reward", "cogent3_pump_onset_reward",
                           "cogent3_pump_rate_reward", "secant_onset_reward"):
                kwargs["eta_max"] = eta_max
            if sampler in ("cogent", "cogent3", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
                           "cogent3_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward"):
                kwargs["gate_reduce"] = gate_reduce
            rsi_info = None
            if sampler == "rsi":
                rsi_info = kwargs["info"] = {}
                kwargs["rsi_rate"] = rsi_rate
                kwargs["rsi_trust"] = rsi_trust
                kwargs["rsi_gate"] = rsi_gate
                kwargs["breaks"] = _cfg_breaks(sigmas, cfg_scale, cfg_lo, cfg_hi, fdg_low,
                                               slg_layers, uncond_skip, skip_lo, skip_hi)
            with _step_progress(len(sigmas) - 1, progress_callback, preview_callback) as on_step:
                x = get_sampler(sampler)(denoise, x.float(), sigmas, callback=on_step, **kwargs)

        _report_teacache(tc_cond, tc_uncond)
        forecast.report()

        # 5. decode
        with torch.no_grad(), staged([model.vae], device, policy.offload_idle):
            z = model.vae.process_out(x.to(policy.vae_dtype))
            image, decode_mode = vae_decode_safe(model.vae, z, policy)
        image = _to_pil(image)

        # inpaint: paste the original pixels back into the keep region
        if mask_image is not None:
            keep = np.asarray(mask_image.convert("L").resize((width, height), Image.NEAREST)) < 128
            original = np.asarray(init_image.convert("RGB").resize((width, height), Image.LANCZOS))
            out = np.where(keep[..., None], original, np.asarray(image))
            image = Image.fromarray(out.astype(np.uint8))

        info = PipelineInfo(vae_decode_mode=decode_mode, rsi=rsi_info)
        return (image, info) if return_info else image


def anima_calibrate_oss(
    model: "ModelBundle",
    prompt: str,
    negative_prompt: str = "",
    *,
    steps: int,
    width: int = 1024,
    height: int = 1024,
    shift: float = 3.0,
    cfg_scale: float = 4.0,
    grid: int = 80,
    seed: int = 0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[float]:
    """Calibrate an OSS (optimal-stepsize) schedule for this model/config: one
    dense ``grid``-point teacher trajectory, then a DP over single-step
    candidates for the ``steps``-step schedule with the least truncation error
    (:func:`diffucore.sampling.calibrate_oss_schedule`). Returns the descending
    σ list with a trailing 0; cache it and pass it back as ``oss_sigmas``.
    """
    if width % 16 or height % 16:
        raise ValueError(f"width/height must be divisible by 16; got {width}x{height}")
    if grid < steps:
        raise ValueError(f"grid ({grid}) must be >= steps ({steps})")
    policy = model.policy
    device, dtype = policy.device, policy.compute_dtype

    with perf_context(policy):
        cond_tok = model.tokenizer(prompt)
        uncond_tok = model.tokenizer(negative_prompt)
        with staged([model.text_encoder], device, policy.offload_idle):
            cond_hidden = _qwen_encode(model.text_encoder, cond_tok.qwen_ids, cond_tok.qwen_mask, device, dtype)
            uncond_hidden = _qwen_encode(model.text_encoder, uncond_tok.qwen_ids, uncond_tok.qwen_mask, device, dtype)

        h_lat, w_lat = height // 8, width // 8
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(1, 16, h_lat, w_lat, generator=gen, device=device, dtype=dtype)
        # Dense descending candidate grid (no trailing 0), same σ(t) map as "flow".
        candidate = flow_matching_schedule(grid, shift=shift, device=device, dtype=torch.float32)[:-1]

        backbone = model.backbone
        # staged() outside inference_mode (see t2i).
        with staged([backbone], device, policy.offload_unet), torch.inference_mode():
            # Adapter once per calibration.
            with fp32_accumulation():
                cond_ctx = _text_context(backbone, cond_hidden, cond_tok)
                uncond_ctx = _text_context(backbone, uncond_hidden, uncond_tok)

            def denoise(x_in, sigma_b):
                x_5d = x_in.to(dtype).unsqueeze(2)
                t = sigma_b.to(dtype)
                v_cond = backbone(x_5d, t, cond_ctx).squeeze(2)
                if cfg_scale == 1.0:
                    v = v_cond
                else:
                    if policy.cuda_graphs:  # the uncond replay overwrites v_cond's buffer
                        v_cond = v_cond.clone()
                    v_uncond = backbone(x_5d, t, uncond_ctx).squeeze(2)
                    v = v_uncond + cfg_scale * (v_cond - v_uncond)
                sig = sigma_b.float().view(-1, 1, 1, 1)
                return x_in.float() - sig * v.float()

            sigmas = calibrate_oss_schedule(
                denoise, x.float(), candidate, num_steps=steps,
                progress_callback=progress_callback,
            )

    return [float(s) for s in sigmas.tolist()]


def anima_calibrate_teacache(
    model: "ModelBundle",
    prompt: str,
    negative_prompt: str = "",
    *,
    steps: int = 50,
    width: int = 1024,
    height: int = 1024,
    shift: float = 3.0,
    cfg_scale: float = 4.0,
    seed: int = 0,
    degree: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[float]:
    """Fit TeaCache rescaling coefficients (arXiv:2411.19108): record, per step
    of one euler trajectory, the rel-L1 drift of the block-0 modulated input
    (x) and of the cond velocity output (y), then fit a degree-``degree``
    polynomial ``y ≈ f(x)``. It is a property of the architecture, so one fit
    serves every Anima checkpoint; use many ``steps``. Returns coefficients
    highest-degree first (``poly1d`` order).
    """
    if width % 16 or height % 16:
        raise ValueError(f"width/height must be divisible by 16; got {width}x{height}")
    if steps < degree + 2:
        raise ValueError(f"steps ({steps}) too small to fit degree {degree}; use >= {degree + 2}")
    policy = model.policy
    device, dtype = policy.device, policy.compute_dtype

    with perf_context(policy):
        cond_tok = model.tokenizer(prompt)
        uncond_tok = model.tokenizer(negative_prompt)
        with staged([model.text_encoder], device, policy.offload_idle):
            cond_hidden = _qwen_encode(model.text_encoder, cond_tok.qwen_ids, cond_tok.qwen_mask, device, dtype)
            uncond_hidden = _qwen_encode(model.text_encoder, uncond_tok.qwen_ids, uncond_tok.qwen_mask, device, dtype)

        sigmas = flow_matching_schedule(steps, shift=shift, device=device, dtype=torch.float32)
        h_lat, w_lat = height // 8, width // 8
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(1, 16, h_lat, w_lat, generator=gen, device=device, dtype=dtype)

        # Recording stream on the cond branch: never skips, logs raw input rel-L1.
        tc_cond = TeaCache(0.0, record=True)
        out_rel: list[float] = []   # y: rel-L1 drift of the cond velocity output
        prev_v = None

        backbone = model.backbone
        with staged([backbone], device, policy.offload_unet), torch.inference_mode():
            # Adapter once per calibration.
            with fp32_accumulation():
                cond_ctx = _text_context(backbone, cond_hidden, cond_tok)
                uncond_ctx = _text_context(backbone, uncond_hidden, uncond_tok)
            total = len(sigmas) - 1
            with _step_progress(total, progress_callback) as on_step:
                for i in range(total):
                    sigma, sigma_next = sigmas[i], sigmas[i + 1]
                    x_5d = x.unsqueeze(2)
                    t = torch.full((1,), sigma.item(), device=device, dtype=dtype)
                    v_cond = backbone(x_5d, t, cond_ctx, teacache=tc_cond).squeeze(2)
                    if policy.cuda_graphs:
                        # prev_v is read next step, after later replays overwrite
                        # the static output buffer: clone it now.
                        v_cond = v_cond.clone()
                    if prev_v is not None:
                        denom = prev_v.abs().mean().clamp_min(1e-8)
                        out_rel.append(((v_cond - prev_v).abs().mean() / denom).item())
                    prev_v = v_cond
                    if cfg_scale == 1.0:
                        v = v_cond
                    else:
                        v_uncond = backbone(x_5d, t, uncond_ctx).squeeze(2)
                        v = v_uncond + cfg_scale * (v_cond - v_uncond)
                    x = x + (sigma_next - sigma).to(dtype) * v
                    on_step(i, sigma, x, None)

    # tc_cond.rel_history and out_rel are both step-2..N, so already aligned.
    xs = np.asarray(tc_cond.rel_history, dtype=np.float64)
    ys = np.asarray(out_rel, dtype=np.float64)
    coeffs = np.polyfit(xs, ys, degree)
    return [float(c) for c in coeffs]
