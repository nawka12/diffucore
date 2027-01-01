"""Diffucore: a clean, from-scratch diffusion inference engine.

End-to-end text-to-image, image-to-image, and inpainting for Stable Diffusion
1.5 and SDXL (epsilon / v-prediction, optional zero-terminal-SNR), plus Anima
(the first DiT family) via flow matching. ``load_checkpoint`` /
``load_anima_checkpoint`` build a ``ModelBundle``; ``TextToImage`` /
``ImageToImage`` / ``Inpaint`` drive generation; ``apply_lora`` fuses
LoRA / LoKr adapters. See ``docs/ARCHITECTURE.md`` and ``docs/ROADMAP.md``.
"""

__version__ = "0.3.1"

from .bundle import (ModelBundle, load_anima_checkpoint, load_checkpoint, load_flux_checkpoint,
                     load_krea2_checkpoint, load_moss_checkpoint, load_vae, load_zimage_checkpoint)
from .lora import LoraReport, apply_lora, clear_loras, remove_lora
from .models._attention import fa2_turing_available, int8_turing_available
from .models._fused import fused_glue_available
from .models._int8 import int8_fast_available
from .runtime import ConditioningCache
from .pipelines import (
    ImageToImage, Inpaint, PipelineInfo, PromptEnhancer, PromptXray, TagSuggester, TextToImage,
    anima_calibrate_oss, anima_calibrate_teacache, anima_prompt_xray, anima_reward_pick,
    decode_latent, load_prompt_enhancer, load_tag_suggester,
)

__all__ = [
    "__version__", "ModelBundle", "ConditioningCache",
    "fa2_turing_available",
    "int8_turing_available",
    "fused_glue_available",
    "int8_fast_available",
    "load_checkpoint", "load_anima_checkpoint", "load_flux_checkpoint", "load_krea2_checkpoint",
    "load_moss_checkpoint", "load_vae", "load_zimage_checkpoint",
    "apply_lora", "remove_lora", "clear_loras", "LoraReport",
    "ImageToImage", "Inpaint", "PipelineInfo", "PromptEnhancer", "PromptXray", "TagSuggester", "TextToImage",
    "anima_calibrate_oss", "anima_calibrate_teacache", "anima_prompt_xray", "anima_reward_pick",
    "decode_latent", "load_prompt_enhancer", "load_tag_suggester",
]
