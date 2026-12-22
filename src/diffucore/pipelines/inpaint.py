"""Inpainting pipeline: img2img with a :class:`~diffucore.sampling.MaskedDenoiser`
pinning the keep region, then the original pixels composited back so untouched
areas are byte-exact. Mask: white (255) = repaint, black (0) = keep (A1111 /
diffusers).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image

from ..runtime import perf_context
from ..sampling import EwmaForecaster, MaskedDenoiser
from ._base import PipelineInfo, _Pipeline, img2img_start, preprocess_image  # noqa: F401  (re-export)


def preprocess_mask(mask: Image.Image, width: int, height: int) -> torch.Tensor:
    """PIL mask -> ``FloatTensor[1, 1, height//8, width//8]`` in ``[0, 1]`` (white=1
    repaint, black=0 keep), downsampled to latent resolution for the masked
    denoiser. Bilinear so the latent-space boundary blends over the 8 px grid."""
    mask = mask.convert("L").resize((width // 8, height // 8), Image.BILINEAR)
    arr = np.asarray(mask, dtype=np.float32) / 255.0  # [h, w]
    return torch.from_numpy(arr)[None, None]  # [1, 1, h, w]


class Inpaint(_Pipeline):
    def __call__(
        self,
        prompt: str,
        init_image: Image.Image,
        mask_image: Image.Image,
        negative_prompt: str = "",
        *,
        strength: float = 1.0,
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
        deepcache_interval: int = 1,
        reference_image: "Image.Image | None" = None,
        reference_placement: str = "side",
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[object], None] | None = None,
        return_info: bool = False,
    ) -> Image.Image:
        """Repaint the white region of ``mask_image`` in ``init_image`` to match
        ``prompt``; the black region is preserved exactly. ``width``/``height``
        default to the model's native resolution (inputs are resized to fit).
        ``strength`` in ``(0, 1]`` sets how far the masked region is renoised
        (1.0 = fully regenerated)."""
        if not 0.0 < strength <= 1.0:
            raise ValueError(f"strength must be in (0, 1], got {strength}")
        if reference_image is not None and self.model.spec.architecture != "anima":
            raise ValueError("reference_image (reference attention) is only supported for Anima models")
        if (cfg_sigmas or slg_sigmas) and self.model.spec.architecture != "anima":
            raise ValueError("cfg_sigmas / slg_sigmas are only supported for Anima models")
        if self.model.spec.architecture == "anima":
            from ._anima import anima_img2img
            return anima_img2img(
                self.model, prompt, init_image, negative_prompt,
                mask_image=mask_image,
                strength=strength, steps=steps, cfg_scale=cfg_scale,
                width=width or self.model.spec.image_size,
                height=height or self.model.spec.image_size,
                sampler=sampler, scheduler=scheduler, seed=seed,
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
                teacache_thresh=teacache_thresh, teacache_coefficients=teacache_coefficients,
                teacache_forecast=teacache_forecast,
                teacache_rule=teacache_rule,
                teacache_uncond_scale=teacache_uncond_scale,
                teacache_sigma_floor=teacache_sigma_floor,
                lowres_sigma=lowres_sigma,
                lowres_calibrated=lowres_calibrated,
                fdg_low=fdg_low,
                forecast_ratio=forecast_ratio,
                forecast_sigma=forecast_sigma,
                reference_image=reference_image, reference_placement=reference_placement,
                progress_callback=progress_callback, preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "krea2":
            from ._krea2 import krea2_img2img
            return krea2_img2img(
                self.model, prompt, init_image, negative_prompt,
                mask_image=mask_image,
                strength=strength, steps=steps, cfg_scale=cfg_scale,
                width=width or self.model.spec.image_size,
                height=height or self.model.spec.image_size,
                sampler=sampler, scheduler=scheduler, seed=seed,
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback, preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "moss_image":
            from ._moss import moss_img2img
            return moss_img2img(
                self.model, prompt, init_image, negative_prompt,
                mask_image=mask_image,
                strength=strength, steps=steps, cfg_scale=cfg_scale,
                width=width or self.model.spec.image_size,
                height=height or self.model.spec.image_size,
                sampler=sampler, scheduler=scheduler, seed=seed,
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                uncond_skip_layers=uncond_skip_layers,
                slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback, preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture == "z_image":
            from ._zimage import zimage_img2img
            return zimage_img2img(
                self.model, prompt, init_image, negative_prompt,
                mask_image=mask_image,
                strength=strength, steps=steps, cfg_scale=cfg_scale,
                width=width or self.model.spec.image_size,
                height=height or self.model.spec.image_size,
                sampler=sampler, scheduler=scheduler, seed=seed,
                cfg_interval_start=cfg_interval_start, cfg_interval_end=cfg_interval_end,
                curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                beta_alpha=beta_alpha, beta_beta=beta_beta, lq_threshold=lq_threshold,
                bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
                bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback, preview_callback=preview_callback,
                return_info=return_info,
            )
        if self.model.spec.architecture in ("flux1", "flux2"):
            # FLUX is guidance-distilled: cfg_scale is the distilled guidance.
            from ._flux import flux_img2img
            return flux_img2img(
                self.model, prompt, init_image, negative_prompt,
                mask_image=mask_image,
                strength=strength, steps=steps, guidance=cfg_scale,
                width=width or self.model.spec.image_size,
                height=height or self.model.spec.image_size,
                sampler=sampler, scheduler=scheduler, seed=seed,
                forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma,
                progress_callback=progress_callback, preview_callback=preview_callback,
                return_info=return_info,
            )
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
            sigmas = sigmas[img2img_start(steps, strength):]
            # Denoiser built after the strength slice so the guidance-interval
            # fractions span the steps that actually run.
            cfg = self._denoiser(cond, uncond, cfg_scale, cfg_rescale, sigmas=sigmas,
                                 cfg_interval=(cfg_interval_start, cfg_interval_end), forecast=forecast)

            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(seed)
            z0 = self._encode_image(init_image, width, height, policy, generator)
            noise = torch.randn(z0.shape, generator=generator, device=device, dtype=compute_dtype)
            x = z0 + noise * sigmas[0]

            mask = preprocess_mask(mask_image, width, height).to(device, compute_dtype)
            masked = MaskedDenoiser(cfg, z0, mask)

            x0 = self._sample(sampler, masked, x, sigmas, policy, progress_callback,
                              preview_callback, deepcache_interval,
                              generator=generator if seed is not None else None)
            forecast.report()
            image, vae_decode_mode = self._decode(x0, policy, width, height)
            image = self._composite(image, init_image, mask_image, width, height)
            info = PipelineInfo(vae_decode_mode=vae_decode_mode)
            return (image, info) if return_info else image

    @staticmethod
    def _composite(generated, init_image, mask_image, width, height) -> Image.Image:
        """Paste the original pixels back into the keep region (hard mask edge) so
        untouched areas are byte-exact, independent of the VAE round-trip."""
        keep = np.asarray(mask_image.convert("L").resize((width, height), Image.NEAREST)) < 128
        original = np.asarray(init_image.convert("RGB").resize((width, height), Image.LANCZOS))
        out = np.where(keep[..., None], original, np.asarray(generated))
        return Image.fromarray(out.astype(np.uint8))
