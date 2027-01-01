"""Text-to-image pipeline: a thin wrapper over :class:`._base._Pipeline`. Anima,
Krea 2, MOSS-Image, Z-Image and FLUX dispatch to their own drivers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
from PIL import Image

from ..runtime import perf_context
from ..sampling import EwmaForecaster
from . import _anima, _flux, _krea2, _moss, _zimage
from ._anima import anima_text_to_image, _ANIMA_SCHEDULERS
from ._flux import flux_text_to_image, _FLUX_SCHEDULERS
from ._krea2 import krea2_text_to_image, _KREA2_SCHEDULERS
from ._moss import moss_text_to_image, _MOSS_SCHEDULERS
from ._zimage import zimage_text_to_image, _ZIMAGE_SCHEDULERS
from ._base import PipelineInfo, _Pipeline

if TYPE_CHECKING:  # avoid importing the bundle (and torch-heavy models) eagerly
    from ..bundle import ModelBundle


_DECODERS = {"anima": _anima._decode, "krea2": _krea2._decode, "moss_image": _moss._decode,
             "z_image": _zimage._decode, "flux1": _flux._decode, "flux2": _flux._decode}


def decode_latent(model: "ModelBundle", latent: torch.Tensor) -> tuple[Image.Image, str]:
    """``(image, decode mode)`` of a text-to-image run's ``PipelineInfo.latent``, decoded
    with the model's current VAE: what the whole run gives on that VAE, without sampling."""
    pipe = _Pipeline(model)
    policy = pipe._policy()
    with perf_context(policy):
        x = latent.to(policy.device)
        decode = _DECODERS.get(model.spec.architecture)
        return decode(model, x) if decode else pipe._decode(x, policy, None, None)


class TextToImage(_Pipeline):
    def __call__(
        self,
        prompt: str,
        negative_prompt: str = "",
        *,
        steps: int = 20,
        cfg_scale: float = 7.0,
        cfg_rescale: float | None = None,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        uncond_skip_layers: "tuple[int, ...] | list[int] | None" = None,
        slg_layers: "tuple[int, ...] | list[int] | None" = None,
        slg_scale: float = 0.0,
        slg_start: float = 0.0,
        slg_stop: float = 1.0,
        cfg_sigmas: "tuple[float, float] | None" = None,
        slg_sigmas: "tuple[float, float] | None" = None,
        width: int | None = None,
        height: int | None = None,
        sampler: str = "euler",
        scheduler: str = "karras",
        seed: int | None = None,
        shift: float = 3.0,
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
        teacache_coefficients: "list[float] | None" = None,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        lowres_sigma: float = 0.0,
        lowres_calibrated: bool = False,
        fdg_low: float = 1.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        reward_fn: "Callable[[object], object] | None" = None,
        reward_evals: int = 6,
        deepcache_interval: int = 1,
        reference_images: "list[Image.Image] | None" = None,
        reference_image: "Image.Image | None" = None,
        reference_placement: str = "side",
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[object], None] | None = None,
        return_info: bool = False,
    ) -> Image.Image:
        if reference_images and self.model.spec.architecture != "flux2":
            raise ValueError("reference_images is only supported for FLUX.2 models")
        if reference_image is not None and self.model.spec.architecture != "anima":
            raise ValueError("reference_image (reference attention) is only supported for Anima models")
        if (cfg_sigmas or slg_sigmas) and self.model.spec.architecture != "anima":
            raise ValueError("cfg_sigmas / slg_sigmas are only supported for Anima models")
        if self.model.spec.architecture == "anima":
            # The default scheduler ("karras") and other SD-only schedules don't
            # apply to a flow model; fall back to the rectified-flow schedule.
            anima_scheduler = scheduler if scheduler in _ANIMA_SCHEDULERS else "flow"
            return anima_text_to_image(
                self.model, prompt, negative_prompt,
                steps=steps, cfg_scale=cfg_scale, shift=shift,
                width=width if width is not None else self.model.spec.image_size,
                height=height if height is not None else self.model.spec.image_size,
                seed=seed, sampler=sampler, scheduler=anima_scheduler,
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop,
                cfg_sigmas=cfg_sigmas, slg_sigmas=slg_sigmas,
                uncond_skip_layers=uncond_skip_layers,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
                beta_alpha=beta_alpha,
                beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                oss_sigmas=oss_sigmas, teacache_thresh=teacache_thresh,
                teacache_coefficients=teacache_coefficients,
                teacache_forecast=teacache_forecast,
                teacache_rule=teacache_rule,
                teacache_uncond_scale=teacache_uncond_scale,
                teacache_sigma_floor=teacache_sigma_floor,
                lowres_sigma=lowres_sigma,
                lowres_calibrated=lowres_calibrated,
                fdg_low=fdg_low,
                forecast_ratio=forecast_ratio,
                forecast_sigma=forecast_sigma,
                reward_fn=reward_fn,
                reward_evals=reward_evals,
                reference_image=reference_image,
                reference_placement=reference_placement,
                progress_callback=progress_callback,
                preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "krea2":
            return krea2_text_to_image(
                self.model, prompt, negative_prompt,
                steps=steps, cfg_scale=cfg_scale, shift=shift,
                width=width if width is not None else self.model.spec.image_size,
                height=height if height is not None else self.model.spec.image_size,
                seed=seed, sampler=sampler,
                scheduler=scheduler if scheduler in _KREA2_SCHEDULERS else "krea2",
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback,
                preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "moss_image":
            return moss_text_to_image(
                self.model, prompt, negative_prompt,
                steps=steps, cfg_scale=cfg_scale, shift=shift,
                width=width if width is not None else self.model.spec.image_size,
                height=height if height is not None else self.model.spec.image_size,
                seed=seed, sampler=sampler,
                scheduler=scheduler if scheduler in _MOSS_SCHEDULERS else "moss",
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                uncond_skip_layers=uncond_skip_layers,
                slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback,
                preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "z_image":
            return zimage_text_to_image(
                self.model, prompt, negative_prompt,
                steps=steps, cfg_scale=cfg_scale, shift=shift,
                width=width if width is not None else self.model.spec.image_size,
                height=height if height is not None else self.model.spec.image_size,
                seed=seed, sampler=sampler,
                scheduler=scheduler if scheduler in _ZIMAGE_SCHEDULERS else "zimage",
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback,
                preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture in ("flux1", "flux2"):
            # FLUX is flow-matching + guidance-distilled: cfg_scale is the distilled
            # guidance, and SD schedulers don't apply (fall back to "flux").
            flux_scheduler = scheduler if scheduler in _FLUX_SCHEDULERS else "flux"
            # With references, an unset size follows the first reference.
            default_size = None if reference_images else self.model.spec.image_size
            return flux_text_to_image(
                self.model, prompt, negative_prompt,
                steps=steps, guidance=cfg_scale, shift=shift,
                width=width if width is not None else default_size,
                height=height if height is not None else default_size,
                seed=seed, sampler=sampler, scheduler=flux_scheduler,
                reference_images=reference_images,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback,
                preview_callback=preview_callback,
                return_info=return_info,
            )
        """Return a ``PIL.Image`` for ``prompt``. ``width``/``height`` default to
        the model's native resolution (512 for SD1.5, 1024 for SDXL). ``cfg_rescale``
        defaults to 0.7 for ZTSNR checkpoints, 0 otherwise (see ``CFGDenoiser``)."""
        model = self.model
        forecast = EwmaForecaster.for_architecture(model.spec.architecture, forecast_ratio, forecast_sigma)
        policy = self._policy()
        device, compute_dtype = policy.device, policy.compute_dtype
        if width is None:
            width = model.spec.image_size
        if height is None:
            height = model.spec.image_size

        with perf_context(policy):
            cond, uncond = self._encode_prompts(prompt, negative_prompt, width, height, policy)
            sigmas = self._sigmas(scheduler, steps, device, compute_dtype)
            cfg = self._denoiser(cond, uncond, cfg_scale, cfg_rescale, sigmas=sigmas,
                                 cfg_interval=(cfg_interval_start, cfg_interval_end), forecast=forecast)

            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(seed)
            x = torch.randn(
                1, 4, height // 8, width // 8,
                generator=generator, device=device, dtype=compute_dtype,
            ) * sigmas[0]

            x0 = self._sample(sampler, cfg, x, sigmas, policy, progress_callback,
                              preview_callback, deepcache_interval,
                              generator=generator if seed is not None else None)
            forecast.report()
            image, vae_decode_mode = self._decode(x0, policy, width, height)
            info = PipelineInfo(vae_decode_mode=vae_decode_mode, latent=x0.cpu())
            return (image, info) if return_info else image
