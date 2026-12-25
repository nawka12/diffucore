# Diffucore usage & examples

The full feature list, code examples, the complete sampler/scheduler set,
supported models, and performance numbers. For install and status, see the
[README](../README.md).

## Highlights

- **One API across architectures**: Stable Diffusion 1.5, SDXL, **Anima**
  (a 2 B DiT built on Cosmos-Predict2 with Qwen3-0.6B + Qwen-Image VAE), and the
  **FLUX** family (FLUX.1 dev/schnell, FLUX.2 Klein/Dev). Load any of them, drive
  them all the same way. (FLUX.1 schnell and FLUX.2 Klein-4B run on real weights;
  the dev / Dev variants are build-to-spec; see [Status](../README.md#status).)
- **Text-to-image, image-to-image, and inpainting**: all four architectures do
  all three. Anima and FLUX use soft, latent-mask inpainting (no dedicated
  inpaint model), so masked edits follow the base model's denoise.
- **Long prompt weighting (LPW) on SDXL**: A1111-style attention syntax
  (`(word:1.3)`, `(word)`, `[word]`) and prompts beyond CLIP's 77-token limit.
- **Prompt syntax on the DiT families**: `\(` and `\)` are read as plain parens, as
  the danbooru tag was trained (type `\\(` to keep a literal backslash). Anima also
  takes `(tag:1.3)`, which scales that tag's rows of the text context; bare parens
  never mean emphasis there.
- **Checkpoint types auto-detected**: epsilon and v-prediction, with
  zero-terminal-SNR (ZTSNR) + CFG-rescale handled for you.
- **LoRA & LoKr** adapters fuse into the weights at load time (kohya/A1111,
  PEFT, and Anima naming conventions).
- **35+ samplers, multiple schedulers**: Euler/Heun, the DPM++ family, ER-SDE,
  SECANT, and more (full list under [Usage](#choosing-samplers--schedulers)). The
  DPM++, ER-SDE, and SECANT samplers are flow-aware, so they drive Anima too.
- **Runs on modest GPUs**: sequential CPU offload + tiled VAE fit SDXL into
  ~6.6 GB; block streaming (`offload="stream"`) drops it further so SDXL or Anima
  fit a ~4 GB card, and FLUX.1's ~23 GB transformer fits a 24 GB card.
- **Seed-reproducible**: same seed, same image, every run.
- **From scratch**: every backbone is implemented from the original papers and
  verified against reference implementations (text encoders and the SD1.5 UNet
  match bit-for-bit in fp32). No `diffusers`/ComfyUI at runtime.

## Usage

### Choosing samplers & schedulers

```python
image = TextToImage(model)(
    prompt, negative_prompt,
    steps=30, cfg_scale=5.0,
    sampler="dpmpp_2m", scheduler="sgm_uniform", seed=0,
)
```

- **Samplers**: `euler`, `euler_ancestral`, `heun`, `heunpp2`, `dpm_2`,
  `dpm_2_ancestral`, `dpmpp_2s_ancestral`, `dpmpp_2m`, `dpmpp_2m_sde`,
  `dpmpp_2m_sde_heun`, `dpmpp_sde`, `dpmpp_3m_sde`, `ipndm`, `ipndm_v`,
  `res_multistep`, `res_multistep_ancestral`, `gradient_estimation`, `lms`,
  `er_sde`, `lcm`, `sa_solver`, `sa_solver_pece`, `secant`, plus `ddpm`
  (SD/SDXL only, a VP/VE sampler) and
  `secant_anneal` (Anima only: σ-annealed ancestral burn-in at high σ handing
  off to `secant`'s 2nd-order x0 refinement as σ→0; spans `euler_ancestral_anneal`
  at `curvature=0` and deterministic `secant` at `eta_max=0`), and
  `cogent` (all families: `euler_ancestral_anneal`'s σ-annealed burn-in on a
  DPM++(2M) exponential core, with the 2nd-order correction scaled by a *measured*
  weight `psi = max((1 + 2·rho)/3, 1 − e^−h)` instead of a hardcoded σ heuristic:
  `rho` is the coherence of consecutive x0 differences, giving a Wiener shrinkage
  that damps itself on an imperfect model and stays undamped on a clean one, and
  `1 − e^−h` is the integrator's own phi-weight as a step-size floor. `eta_max=0`
  is deterministic. Prefer 24+ steps),
  and `cogent3` (all families: cogent's measured 2nd-order gate plus a second
  gate `psi_2 = (2 + 3·rho_2)/5` on the 3rd-order DPM-Solver++(3M) term, where
  `rho_2` is the coherence of consecutive *second* differences of the x0
  history; with both gates pinned to 1 and `eta_max=0` it is bit-for-bit the
  deterministic 3M core, and under a rough/merged model the 3rd-order term
  damps itself back to cogent's 2nd-order behaviour instead of amplifying the
  error. `psi_2` has no floor; the term is never load-bearing. Prefer 24+
  steps).
  `sa_solver` (all families: a stochastic Adams predictor-corrector multistep
  in half-logSNR space, Xue et al., NeurIPS 2023, arXiv:2309.05019: each step
  re-derives the current latent from the x0 history, then predicts the next
  with exponential-integrator coefficients; Gaussian noise is re-injected on a
  middle 20–80% band of the schedule, `eta=0` is the deterministic ODE.
  Strong at low step counts). `sa_solver_pece` is the same solver with the
  final "E", a re-evaluation of the corrected state, for a few extra NFEs of
  accuracy.
  Ancestral samplers are rectified-flow-aware on Anima/FLUX.
- **Schedulers**: `karras`, `exponential`, `polyexponential`, `kl_optimal`,
  `align_your_steps`, `sgm_uniform`, `simple`, `normal`, `ddim_uniform`,
  `linear_quadratic` (SD/SDXL); `flow` (default), `flow_dyn`, `oss`,
  `sgm_uniform`, `simple`,
  `normal`, `kl_optimal`, `linear_quadratic`, `smoothstep`, `beta`,
  `beta_mix`, `secant_tilt`, `relay_tilt`, `trifocal` (Anima);
  `flux` (default), `flow`,
  `sgm_uniform`, `simple`, `normal`, `kl_optimal`, `linear_quadratic` (FLUX).
  `ddim_uniform` is SD/SDXL-only (it starts below σ_max, which the flow
  pipelines' σ_max = 1 init assumes).
  `align_your_steps` (SD/SDXL) is the AYS schedule (Sabour et al., ICML 2024,
  arXiv:2404.14507): the paper's per-family optimized 10-step noise tables,
  extended to any step count by log-linear interpolation. Best in the few-step
  regime (~10–20 steps); zero-terminal-SNR models fall back to `karras`.
  `flow_dyn` is `flow` with a Flux-style resolution-aware shift (auto-derived
  from the image's token count; the `shift` value is ignored). `oss` is a
  pre-calibrated optimal-stepsize schedule; calibrate it from the UI's OSS
  panel (or headless via `calibrate_oss.py`), once per steps/resolution/shift.
  `smoothstep` (Anima) is U-shaped (dense near σ = 1 *and* σ = 0), designed
  to pair with `euler_ancestral_anneal` on rectified-flow merges.
  `beta` (Anima) places timesteps at Beta(0.6, 0.6) quantiles before the flow
  shift map: a tunable U-shape (the ComfyUI `beta` schedule, pure-torch) that
  the community favors with DPM++-family samplers.
  `beta_mix` (Anima) generalizes `beta` to a two-Beta mixture
  `w·Beta(α₁,β₁) + (1−w)·Beta(α₂,β₂)` so the two endpoint peaks can differ in
  shape (the symmetric `beta` forces them to match). Defaults `(w, α₁, β₁, α₂,
  β₂) = (0.5, 0.8, 2.0, 3.0, 0.7)` follow Lee et al. (2024, arXiv:2407.12173
  Fig. 2d)'s finding that LDMs want an *asymmetric* curve (more steps at the
  high-freq detail, low-σ end than at the high-noise end) but are tuned for
  Anima's flow shift map rather than transcribed literally: the paper's raw
  `Beta(0.5,2.0)+Beta(3.0,0.5)` come out near-*symmetric* once mapped through
  σ(t), over-pack the pure-noise σ≈1 end, and collide steps at the σ floor for
  step counts ≳40. Pair with a 2nd-order solver (`dpmpp_2m`, `heunpp2`) for
  best effect.
  `secant_tilt` (Anima) is the pairing for `secant_anneal`: after `σ_max` it
  spaces steps by the λ-density `0.6·exp(−0.4·λ) + 0.4·uniform` from σ 0.985
  to 0.01, so steps gather where CFG shapes the layout (σ 0.98 to 0.9) and the
  tail keeps a constant step ratio. It ignores `shift`.
  `relay_tilt` (Anima) pairs with `cogent3_pump_rate`: after `σ_max`, steps
  from below σ 0.985 to the pump cutoff 0.45 follow the λ-density
  `0.8·exp(−0.4·λ) + 0.2·uniform`, then 28% of the steps run uniform in λ to
  σ 0.01. Under a 0.1–0.75 step-fraction CFG interval, CFG stays on down to
  σ ≈ 0.24 (like `secant_tilt`; `pump_taper` stops it at ≈ 0.67), σ 0.985–0.89,
  where anatomy forms, keeps as many steps as `pump_taper`, and σ 0.89–0.45,
  where fine detail settles, as many as `secant_tilt`. It ignores `shift`.
  `trifocal` (Anima) gives Layout (σ ≥ 0.95), Shapes (0.95 to 0.3) and Detail
  (below 0.3) their own step spacing: 10 / 13 / 9 of 32 steps at shift 3
  (`beta_mix`: 6 / 18 / 8). Layout is densest at σ 1, Shapes at its two edges and
  Detail at the last stop (`density_schedule`: a piecewise-linear step density over
  model time, placed by inverse CDF like `beta_mix`). Two of the steps then halve the
  two widest λ steps inside Shapes, near σ 0.80 and 0.72. Needs 9+ steps.
  `cogent3_pump_onset` (Anima) is `cogent3_pump_rate` with every interval wholly at
  σ >= 0.90 split in two (uniform in λ) and that band run at half resolution
  (`lowres_sigma` defaults to 0.90 for it). Same step count, faster, aimed at
  prompt coherence and hands/anatomy.
  `secant_onset` (Anima) is `secant_anneal` with the same onset treatment: every interval wholly at σ >= 0.90 split in two and run at half resolution. Below 0.90 it is secant_anneal on your grid, so the CFG/SLG windows stay put. Pairs with `beta_mix`.
  `cogent3_reward` (Anima) is cogent3 with a best-of-6 layout pick: 6 particles run the half-res layout band (σ >= 0.90) one after another, each on its own generator; at σ <= 0.90 a 6-call half-res DPM++(2M) lookahead of each is 2x-pooled, decoded and scored by `reward_fn` (images `[B, 3, H, W]` in [-1, 1] to `Tensor[B]`, passed to `anima_text_to_image`), and the best one continues at full res (ties to the lowest index, so its image equals that particle run alone). Without `reward_fn` they are plain cogent3. Not with `forecast_ratio`; TeaCache is unaffected (the particle phase is all half res). `sample_cogent3_reward(..., info={})` reports `pick` and `scores`.
  `secant_anneal_reward` (Anima) is `secant_anneal` with the same best-of-6 layout pick (`sample_secant_anneal_reward`, same `reward_fn`, ties, `forecast_ratio` rule and `info`).
  `cogent3_pump_onset_reward` (Anima) is `cogent3_pump_onset` with the same best-of-k layout pick (`sample_cogent3_onset_reward`; scoring runs on an original grid point, callbacks stay per original step; without `reward_fn` it is plain `cogent3_pump_onset`).
  `secant_onset_reward` (Anima) is `secant_onset` with the same best-of-6 layout pick (`sample_secant_onset_reward`, same grid and callback rules as `cogent3_pump_onset_reward`; without `reward_fn` it is plain `secant_onset`).
  `cogent3_pump_rate_reward` (Anima) is `cogent3_pump_rate` with the same best-of-6 layout pick (`sample_cogent3_reward` with the `cogent3_pump_rate` pump; without `reward_fn` it is plain `cogent3_pump_rate`).
  `rsi` (Anima): deterministic self-tuning 2M multistep (`sample_rsi`, one eval per step) with an online EMA-learned per-image gain, coherence gate and clamp (`rsi_rate`, `rsi_trust`, `rsi_gate`; `breaks` lists steps where the denoiser changed, which take the plain base step; `info` gives `c_min`, `c_max`, `c_mean`, `g`, `steps`). Use 24+ steps.
  `lowres_calibrated` (Anima, default False): half-res calls condition the DiT on a calibrated σ (NoiseShift-style table, `_lowres_cond_sigma`) instead of the pooled σ'. No effect while the half-res band is off.
  `fdg_low` (Anima, 1 = off) scales the coarse part of the CFG delta by that factor below σ 0.90 (frequency-decoupled guidance); fine detail keeps the full CFG scale.
  `forecast_ratio` (all families, txt2img, img2img and inpaint; 0 = off) skips the model on that share of the steps below the noise level `forecast_sigma` (default 0.75) and uses an EWMA (β 0.8) of the earlier x0 estimates instead; the plan is spread evenly over the eligible steps and the first and last step always run. On inpaint the keep region is still pinned on a forecast step. Changes the image for a given seed.
  `forecast_sigma` is a flow-equivalent noise level in (0, 1], so one value means the same point of the trajectory on every family. The flow models (Anima, FLUX, Krea 2, MOSS-Image, Z-Image) compare it with σ directly, and SD/SDXL with σ/(1+σ). An SD/SDXL σ limit is therefore `s/(1-s)`, so the default 0.75 is σ 3.0. Shifted flow schedules spend most of their steps above 0.75. FLUX.2 klein forecasts none of its 4 default steps and 1 of 12 at 12 steps, so these need a higher `forecast_sigma` to see a speedup. The measured 1.6x is for SDXL. See `diffucore.sampling.EwmaForecaster`.

### Anima (DiT)

```python
from diffucore import load_anima_checkpoint, TextToImage

model = load_anima_checkpoint(
    "anima/dit.safetensors", "anima/qwen_image_vae.safetensors", "anima/qwen3_te.safetensors",
    device="cuda", dtype=torch.float16,
)
image = TextToImage(model)(
    prompt, negative_prompt,
    steps=32, cfg_scale=4.5, width=832, height=1216,
    sampler="er_sde", shift=3.0, seed=0,
)
```

### Krea 2 (DiT)

Raw and Turbo share one network; the variant (read off the filename, or passed
as `variant=`) picks the sampling setup. The `krea2` scheduler is each
checkpoint's own shift. `cfg_scale` is the usual CFG scale: Krea's documented
guidance g equals `cfg_scale = g + 1` (Krea's 4.5 is 5.5 here). Turbo runs
without CFG (`cfg_scale=1.0`).

```python
from diffucore import load_krea2_checkpoint, TextToImage
from diffucore.runtime import DevicePolicy
import torch

policy = DevicePolicy(device=torch.device("cuda"), offload="stream", stream_prefetch=True)
model = load_krea2_checkpoint(
    "krea2/krea2_turbo_int8_convrot.safetensors", "krea2/qwen3vl_4b_bf16.safetensors",
    "krea2/qwen_image_vae.safetensors", policy=policy,
)
image = TextToImage(model)(prompt, steps=8, cfg_scale=1.0, scheduler="krea2", seed=0)
# Raw: steps=28, cfg_scale=5.5
```

### MOSS-Image (DiT)

MOSS-Image is a 5 B DiT with the Qwen3.5-9B text encoder and the FLUX.2 small
VAE (`flux2-vae_small.safetensors`). Its defaults are 50 steps and CFG 3.

```python
from diffucore import TextToImage
from diffucore.bundle import load_moss_checkpoint
import torch

model = load_moss_checkpoint(
    "moss_image_sft_int8_convrot.safetensors", "qwen3.5_9b_int8_convrot.safetensors",
    "flux2-vae_small.safetensors", device="cuda", dtype=torch.float16,
)
image = TextToImage(model)(prompt, steps=50, cfg_scale=3.0, seed=0)
```

### Z-Image (DiT)

Z-Image is a 6 B single-stream DiT with the Qwen3-4B text encoder and the FLUX.1
VAE (`ae.safetensors`). The variant comes from the DiT filename: "turbo" in the
name means Turbo. Turbo runs 8 steps at CFG 1 with no negative prompt; Base runs
50 steps at CFG 5. ComfyUI bf16 and INT8 files load as-is (Turbo from
`Comfy-Org/Z-Image-Turbo`, Base from `Comfy-Org/Z-Image`).

```python
from diffucore import TextToImage
from diffucore.bundle import load_zimage_checkpoint

model = load_zimage_checkpoint(
    "z_image_turbo_int8_convrot.safetensors", "qwen_3_4b.safetensors",
    "ae.safetensors", device="cuda",
)
image = TextToImage(model)(prompt, steps=8, cfg_scale=1.0, seed=0)
# Base (z_image_int8_convrot.safetensors): steps=50, cfg_scale=5.0
```

### FLUX (DiT)

FLUX is a guidance-distilled rectified-flow MMDiT, so there's no negative-prompt
CFG pass: `cfg_scale` is the *distilled guidance* scale. Load an all-in-one
checkpoint (`load_checkpoint` auto-detects it) or the official split files
(`load_flux_checkpoint`):

```python
from diffucore import load_flux_checkpoint, TextToImage

# FLUX.1: transformer + VAE + T5-XXL + CLIP-L
model = load_flux_checkpoint(
    transformer_path="flux/flux1-dev.safetensors",
    vae_path="flux/ae.safetensors",
    t5_path="flux/t5xxl.safetensors",
    clip_path="flux/clip_l.safetensors",
    device="cuda", dtype=torch.bfloat16,
)
image = TextToImage(model)(
    "a watercolor fox", steps=20, cfg_scale=3.5, width=1024, height=1024, seed=0,
)

# FLUX.2 Klein: transformer + VAE + a single Qwen3 (4B/8B) text encoder
model = load_flux_checkpoint(
    transformer_path="flux2/flux2-klein.safetensors",
    vae_path="flux2/ae.safetensors",
    mistral_path="flux2/qwen3_4b.safetensors",   # Qwen3 or Mistral-3; auto-detected
    device="cuda", dtype=torch.bfloat16,
)
```

For FLUX.2, use the **ComfyUI-format single files** for the VAE and text encoder
(e.g. `flux2-vae.safetensors`, `qwen_3_4b.safetensors`). The official BFL repo
ships those two in diffusers layout, which this loader's single-file path doesn't
consume; the transformer single-file loads as-is.

**Fitting a big backbone on a small GPU (`offload="stream"`).** When the backbone
can't share the GPU with its own activations, stream its blocks: the small
modules stay resident and each block is shuttled onto the GPU just for its own
forward, the ComfyUI `--lowvram` analog. Works for every backbone:
- **FLUX.1** (~23 GB transformer): peak VRAM drops to ~22 GB, so a 1024² schnell
  image fits a 24 GB card (whole-module staging OOMs).
- **SD/SDXL** (UNet, `("input_blocks", "middle_block", "output_blocks")`) and
  **Anima** (DiT, `("blocks",)`): fit a ~4 GB card where `offload="full"`
  (whole-UNet staging) OOMs once 1024² activations land on top.

It's the slowest mode (weights cross PCIe each step), so reserve it for cards
that can't fit the backbone otherwise. The example below is FLUX.1; SD/SDXL and
Anima take the same `offload="stream"` policy through `load_checkpoint` /
`load_anima_checkpoint`.

```python
from diffucore import load_flux_checkpoint, TextToImage
from diffucore.runtime import DevicePolicy
import torch

policy = DevicePolicy(device=torch.device("cuda"), offload="stream", compute_dtype=torch.bfloat16)
model = load_flux_checkpoint(
    transformer_path="flux/flux1-schnell.safetensors", vae_path="flux/ae.safetensors",
    t5_path="flux/t5xxl_fp16.safetensors", clip_path="flux/clip_l.safetensors",
    dtype=torch.bfloat16, policy=policy,
)
image = TextToImage(model)("a watercolor fox", steps=4, width=1024, height=1024, seed=0)
```

### Image-to-image & inpainting

```python
from PIL import Image
from diffucore import ImageToImage, Inpaint

edit = ImageToImage(model)(prompt, Image.open("input.png"), strength=0.6, seed=0)
fill = Inpaint(model)(prompt, Image.open("input.png"), Image.open("mask.png"), seed=0)
```

### Progress and runtime info

Pipelines return a `PIL.Image` by default. UIs can opt into step callbacks and
structured runtime info without changing the default API:

```python
from diffucore import PipelineInfo, TextToImage

steps_seen = []
image, info = TextToImage(model)(
    prompt,
    steps=25,
    progress_callback=lambda step, total: steps_seen.append((step, total)),
    return_info=True,
)
assert isinstance(info, PipelineInfo)
print(info.vae_decode_mode)  # "tiled" or "untiled"
```

### LoRA / LoKr

```python
from diffucore import apply_lora, remove_lora, clear_loras

report = apply_lora(model, "loras/style.safetensors", multiplier=0.8)
print(report)  # matched / unmatched module counts

# LoRAs stack; remove one (or all) without reloading the checkpoint
apply_lora(model, "loras/character.safetensors", multiplier=0.6)
remove_lora(model, "loras/style.safetensors")  # re-fuses the rest, exact
clear_loras(model)                             # back to base weights
```

### Fitting bigger models on smaller GPUs

```python
import torch
from diffucore import load_checkpoint
from diffucore.runtime import DevicePolicy

policy = DevicePolicy(device=torch.device("cuda"), offload=True, vae_tile=True)
model = load_checkpoint("models/sdxl.safetensors", policy=policy)
```

### Going faster

Five perf flags on `DevicePolicy`. `cudnn_benchmark` defaults **on** (bit-exact,
3-17 % free win); the rest default off:

```python
policy = DevicePolicy(
    device=torch.device("cuda"),
    # cudnn_benchmark=True,  # default on; set False to disable
    tf32=True,              # TF32 for fp32 matmul/cuDNN on Ampere+
    channels_last=True,     # NHWC for the SD/SDXL UNet + AutoencoderKL
    compile=True,           # torch.compile the backbone (~30-60s warmup)
    cuda_graphs=True,       # capture per-step graph via reduce-overhead mode
)
```

Constraints: `compile=True` is incompatible with backbone-moving offload
(`offload=True` / `"full"`); pair it with `offload=False` or `"encoders"`.
`cuda_graphs=True` requires `compile=True` and stable input shapes (each new
resolution / LPW chunk count re-records once). **On Anima above 1024² on 12 GB
cards, skip `cuda_graphs`**: CFG runs cond/uncond as two different-shape
forwards, so each step captures two graph pools and DiT attention scales
O(tokens²), blowing the budget; use `compile=True` alone. `channels_last` /
`compile` help most on Ampere+; on Turing the cuDNN NCHW path is already
near-optimal. See [Performance](#performance).

**TeaCache (Anima, opt-in).** Pass `teacache_thresh > 0` to any Anima pipeline
(`TextToImage` / `ImageToImage` / `Inpaint`) to skip the 28-block transformer on
steps whose timestep-modulated input drifts little from the last computed step,
reusing the cached block residual (Liu et al., 2024). The threshold directly
bounds the accumulated per-step change between recomputes; higher = more skipping
= faster but lower fidelity; `0` (default) is off and bit-exact to a plain run.
The safe value depends on sampler and step count: high step counts with
single-step / secant-family samplers stay near-lossless to ~0.3–0.5, while
few-step multistep samplers (`dpmpp_2m`) need ≤0.01. Tune by eye, starting low.

## Supported models

| Family | Native res | Modes | Notes |
|---|---|---|---|
| Stable Diffusion 1.5 | 512² | t2i · img2img · inpaint | eps + v-pred, ZTSNR |
| SDXL | 1024² | t2i · img2img · inpaint | dual text encoders, eps + v-pred, ZTSNR |
| Anima (Cosmos-Predict2 2 B DiT) | 1024² | t2i · img2img · inpaint ‡ | flow-matching, Qwen3 + Qwen-Image VAE |
| FLUX.1 (dev / schnell) | 1024² | t2i · img2img · inpaint ‡ | flow-matching MMDiT, T5-XXL + CLIP-L † |
| FLUX.2 (Klein / Dev) | 1024² | t2i · img2img · inpaint ‡ | global-mod MMDiT, Qwen3 (Klein) / Mistral-3 (Dev) † |
| Krea 2 (Raw / Turbo) | 1024² | t2i · img2img · inpaint ‡ | 12.8 B single-stream DiT, Qwen3-VL-4B + Qwen-Image VAE, bf16 / ComfyUI INT8 files § |
| MOSS-Image | 1024² | t2i · img2img · inpaint ‡ | 5 B DiT, Qwen3.5-9B text encoder + FLUX.2 small VAE |
| Z-Image (Turbo / Base) | 1024² | t2i · img2img · inpaint ‡ | 6 B single-stream DiT, Qwen3-4B text encoder + FLUX.1 VAE, bf16 / ComfyUI INT8 files |

‡ Soft, latent-mask inpaint (no dedicated inpaint model).

LoRA / LoKr adapters are supported on SD1.5 / SDXL / Anima. Krea 2 takes LoRA
(ComfyUI or diffusers keys, not LoKr) as forward hooks instead of fused weights,
so it works on streamed, file-backed and INT8 weights with no RAM snapshot.
Diffusers-format Krea 2 transformers load from the `transformer/` folder, its
repo root or its `*.index.json`. MOSS-Image and Z-Image also take LoRA.

§ **Krea 2** is checked against the diffusers reference on real weights:
tokenizer ids exact, text-encoder and DiT outputs within the bf16 reference's own
rounding noise (fp16 here lands closer to an fp32 run than the reference does),
and full Raw/Turbo images from the reference's initial noise match it visually.
fp16 carries the residual stream at 1/4 scale (exact; the bf16-trained stream
peaks at a third of fp16's range).

† **FLUX.1 (schnell) and FLUX.2 (Klein-4B) load and run on the official real
weights**: coherent, prompt-faithful, deterministic. Bit-exact parity against
the reference is still pending, and the FLUX.1-dev / FLUX.2-Dev (Mistral-3) paths
are implemented to spec but not yet hardware-verified. See [Status](../README.md#status).

## Performance

Measured on an RTX 2060 (12 GB, Turing sm_75), fp16, 20 steps.

**Default behavior** (`cudnn_benchmark=True`, the rest off):

| Model | Resolution | Time | Peak VRAM |
|---|---|---|---|
| SD 1.5 | 512² | ~2.83 s | ~3.2 GB |
| SDXL | 1024² | ~16.89 s | ~10.7 GB (≈6.6 GB with offload) |
| Anima | 1024² | ~46.33 s | ~8.6 GB |

**With additional opt-in flags** stacked on top (same card, same prompt/seed;
speedup is vs all flags off):

| Model | Best time | Speedup | Winning flags (over the default) |
|---|---|---|---|
| SD 1.5 | ~2.78 s | 1.08× | `+ channels_last` |
| SDXL | ~16.89 s | 1.17× | (none: default is the winner) |
| Anima | ~35.55 s | **1.47×** | `+ compile + cuda_graphs` |

Findings:

- `cudnn_benchmark=True` is a free, bit-exact win on every model (3-17 %) and is
  the default. Set `cudnn_benchmark=False` to restore the old path (e.g. for
  diffusers byte-equivalence comparisons).
- `compile=True` is the headline win on Anima (~33-41 % on Turing, more on
  Ampere+), for a one-time ~30-180 s warmup paid at load.
- `cuda_graphs=True` (requires `compile=True`) adds a small extra speedup and
  *more deterministic* output, but skip it on Anima above 1024² on 12 GB cards
  (two shape-specific graph pools blow the VRAM budget).
- `channels_last` / `compile` are hardware-sensitive (help more on Ampere+, can
  regress on Turing SDXL); `tf32` only touches the fp32 VAE, one call per image.
