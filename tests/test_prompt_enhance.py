"""Prompt enhancer: the KV-cached decode matches a full recompute through
``Qwen3TextEncoder`` with the tied head, sampling filters behave, and
``parked_on_cpu`` round-trips a module's CUDA tensors."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from diffucore.models import Qwen3Config, Qwen3TextEncoder
from diffucore.models._int8 import Int8Embedding, Int8Linear, quantize_weight
from diffucore.models.qwen35_text import Qwen35Config, Qwen35TextEncoder
from diffucore.pipelines.prompt_enhance import _VRAM_MARGIN, PromptEnhancer, _sample, load_prompt_enhancer, read_edits
from diffucore.runtime import DevicePolicy, parked_on_cpu

_TINY = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=5_000_000.0)


def _enhancer() -> PromptEnhancer:
    torch.manual_seed(0)
    lm = Qwen3TextEncoder(_TINY).float().eval()
    # Fp32 RoPE tables in the reference too, matching the enhancer's.
    lm.rotary_emb.inv_freq = 1.0 / (_TINY.rope_theta ** (
        torch.arange(0, _TINY.head_dim, 2, dtype=torch.float64) / _TINY.head_dim)).float()
    return PromptEnhancer(lm, DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32))


def _full_logits(lm: Qwen3TextEncoder, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        h = lm(torch.tensor([ids]))
    return F.linear(h[0, -1], lm.model.embed_tokens.weight)


def test_kv_cache_decode_matches_full_recompute():
    enh = _enhancer()
    prompt = [151644, 8948, 198, 13048, 151645, 198, 151644, 77091, 198]
    greedy = [t for t in enh._generate(prompt, 6, 0.0, 0.8, 20, torch.Generator(), None) if t not in enh._stop]
    ids = list(prompt)
    for tok in greedy:
        assert tok == int(_full_logits(enh.lm, ids).argmax())
        ids.append(tok)
    # Logits too, not just the argmax, at the last step.
    total = len(ids) + 1
    inv = 1.0 / (_TINY.rope_theta ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16))
    ang = torch.arange(total, dtype=torch.float64)[:, None] * inv
    ang = torch.cat([ang, ang], -1)
    kv = torch.empty(3, 2, 1, 2, total, 16)
    with torch.no_grad():
        enh._forward(torch.tensor([ids[:-1]]), 0, ang.cos().float(), ang.sin().float(), kv)
        step = enh._forward(torch.tensor([ids[-1:]]), len(ids) - 1, ang.cos().float(), ang.sin().float(), kv)
    torch.testing.assert_close(step, _full_logits(enh.lm, ids), rtol=1e-4, atol=1e-4)


def test_generation_stops_at_im_end():
    enh = _enhancer()
    with torch.no_grad():
        enh.lm.model.embed_tokens.weight[151645] *= 50   # make <|im_end|> the argmax
    assert enh._generate([151644, 8948, 198], 10, 0.0, 0.8, 20, torch.Generator(), None) == [151645]


def test_sample_filters():
    logits = torch.tensor([5.0, 4.0, 1.0, 0.0])
    assert _sample(logits, 0.0, 0.8, 20, torch.Generator()) == 0
    g = torch.Generator().manual_seed(0)
    # top_k 2 never leaves the first two.
    assert {_sample(logits, 1.0, 1.0, 2, g) for _ in range(200)} <= {0, 1}
    # top_p small keeps only the head token.
    assert {_sample(logits, 1.0, 0.1, 0, g) for _ in range(50)} == {0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_parked_on_cpu_round_trip():
    lin = torch.nn.Linear(4, 4).cuda()
    w = lin.weight.detach().clone()
    with parked_on_cpu([lin]):
        assert lin.weight.device.type == "cpu"
    assert lin.weight.device.type == "cuda"
    torch.testing.assert_close(lin.weight, w)


def test_expand_keeps_the_prompt_and_stops_at_the_newline(monkeypatch):
    """The answer starts with the prompt verbatim (trailing separators
    normalized); the model's text is cut at its newline, keeping what came
    before it in the same token."""
    enh = _enhancer()
    seen = {}
    def fake_run(ids, max_new_tokens, stop, **kw):
        seen["text"], seen["stop"] = enh.tok.decode(ids), stop
        return enh.tok.encode(" Snow falls on her hat.\nShort prompt: x").ids
    monkeypatch.setattr(enh, "_run", fake_run)
    out = enh.expand("1girl,  @artist, witch hat, ", examples=(("a", "", "B."),))
    assert out == "1girl, @artist, witch hat. Snow falls on her hat."
    assert seen["text"].endswith("Short prompt: 1girl, @artist, witch hat\nDetailed prompt: 1girl, @artist, witch hat.")
    assert enh.tok.encode(".\n").ids[0] in seen["stop"] and 151645 in seen["stop"]


def test_expand_shows_the_looks_to_the_model_only(monkeypatch):
    enh = _enhancer()
    seen = []
    def fake_run(ids, max_new_tokens, stop, **kw):
        seen.append(enh.tok.decode(ids))
        return enh.tok.encode(" She reads.\n").ids
    monkeypatch.setattr(enh, "_run", fake_run)
    assert enh.expand("1girl, fern", looks="Fern has long purple hair.") == "1girl, fern. She reads."
    assert seen[0].endswith("\n\nShort prompt: 1girl, fern\nLooks: Fern has long purple hair.\n"
                            "Detailed prompt: 1girl, fern.")
    enh.expand("1girl, fern")
    assert "Looks:" not in seen[1]


def test_describe_gives_one_more_try_when_the_review_objects(monkeypatch):
    enh = _enhancer()
    prompts, answers = [], ["A girl reads. ", "A girl reads\n in a library."]
    def generate(ids, *a, **kw):
        prompts.append(enh.tok.decode(ids, skip_special_tokens=False))
        return enh.tok.encode(answers[len(prompts) - 1] + "<|im_end|>").ids
    monkeypatch.setattr(enh, "_generate", generate)
    out = enh.describe("a girl, reading, library", characters="Fern", review=lambda t: "" if "library" in t else "No library.")
    assert out == ["A girl reads.", "A girl reads in a library."]
    ask = "<|im_start|>user\nTags: a girl, reading, library\nCharacters: Fern<|im_end|>\n<|im_start|>assistant\n"
    assert prompts[0].endswith(ask)
    assert prompts[1] == prompts[0] + ("A girl reads.<|im_end|>\n<|im_start|>user\nNo library.<|im_end|>\n"
                                       "<|im_start|>assistant\n")
    prompts.clear()
    assert enh.describe("a girl, reading", review=lambda t: "") == ["A girl reads."]
    # Plain Qwen3 would think first.
    prompts.clear()
    monkeypatch.setattr(enh.lm, "cfg", Qwen3Config(**{**_TINY.__dict__, "rope_theta": 1e6}))
    enh.describe("a girl")
    assert "Characters" not in prompts[0].rsplit("user", 1)[1] and prompts[0].endswith("<think>\n\n</think>\n\n")


def test_revise_asks_for_lines_and_read_edits_reads_them(monkeypatch):
    enh, prompts = _enhancer(), []
    monkeypatch.setattr(enh, "_generate", lambda ids, *a, **kw: prompts.append(enh.tok.decode(ids, skip_special_tokens=False))
                        or enh.tok.encode("cat -> dog\nS1 -> A dog sleeps.<|im_end|>").ids)
    assert enh.revise("1girl, cat", ["A cat sleeps."], "a dog instead", characters="x: y") == ["cat -> dog\nS1 -> A dog sleeps."]
    assert prompts[0].endswith("<|im_start|>user\nTags: 1girl, cat\nS1: A cat sleeps.\nRequest: a dog instead\nCharacters: x: y"
                               "<|im_end|>\n<|im_start|>assistant\n")
    enh.revise("", ["A cat sleeps."], "a dog instead")
    assert prompts[1].rsplit("user\n", 1)[1].startswith("Tags: none\nS1: A cat sleeps.\nRequest: a dog instead<|im_end|>")
    assert read_edits("Sure:\nhat -> remove\n white dress → red kimono, obi\nS1 -> She sits.\n+ rain, night\n+ day -> night\n+ none") == (
        {"hat": "", "white dress": "red kimono, obi", "S1": "She sits.", "day": "night"}, ["rain, night"])


@pytest.mark.parametrize("line, changed, added", [
    ("S3 -> She makes a V sign. (No change needed as per instructions to only list changes).", {"S3": "She makes a V sign."}, []),
    ("S3 -> She makes a V sign (no change needed).", {"S3": "She makes a V sign"}, []),
    ("S3 -> She sits. (Her hat is gone.)", {"S3": "She sits."}, []), ("S3 -> She sits. No change needed.", {"S3": "She sits."}, []),
    ("S3 -> No change needed.", {}, []), ("S3 -> (unchanged)", {}, []), ("hat -> same", {}, []), ("hat -> (stays the same)", {}, []),
    ("from side -> from side (keeps the angle)", {"from side": "from side"}, []), ("+ (no new tags)", {}, []), ("+ No additional tags", {}, []),
    # Not remarks.
    ("fern -> rem (re:zero)", {"fern": "rem (re:zero)"}, []), ("+ no hat, same height", {}, ["no hat, same height"]),
    ("S1 -> No one is here (yet).", {"S1": "No one is here (yet)."}, []), ("hat -> none", {"hat": ""}, []), ("hat -> ", {"hat": ""}, []),
    ("S2 -> The same girl keeps the hat, unchanged by time.", {"S2": "The same girl keeps the hat, unchanged by time."}, []),
])
def test_read_edits_leaves_out_remarks(line, changed, added):
    assert read_edits(line) == (changed, added)


def test_loader_reads_qwen3_and_rejects_others(tmp_path):
    from safetensors.torch import save_file
    lm = Qwen3TextEncoder(_TINY)
    sd = {k: v.contiguous() for k, v in lm.state_dict().items()}
    vl = {"model.language_model." + k[len("model."):]: v for k, v in sd.items()}
    vl["model.visual.patch_embed.proj.bias"] = torch.zeros(4)
    save_file(sd, str(tmp_path / "plain.safetensors"))
    save_file(vl, str(tmp_path / "vl.safetensors"))
    save_file({"layers.0.linear_attn.A_log": torch.zeros(4)}, str(tmp_path / "hybrid.safetensors"))
    pol = DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32)
    assert load_prompt_enhancer(str(tmp_path / "plain.safetensors"), pol).lm.cfg.rope_theta == 1_000_000.0
    assert load_prompt_enhancer(str(tmp_path / "vl.safetensors"), pol).lm.cfg.rope_theta == 5_000_000.0
    with pytest.raises(ValueError, match="not a Qwen3"):
        load_prompt_enhancer(str(tmp_path / "hybrid.safetensors"), pol)


_TINY35 = Qwen35Config(vocab_size=248320, hidden_size=256, intermediate_size=256, output_dim=256, output_projection=False,
                       num_hidden_layers=4, self_attn_layers=(1, 3), no_mlp_layers=(), num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, ssm_d_ssm=256, ssm_conv_dim=768, ssm_n_groups=4,
                       ssm_head_dim=64, ssm_d_state=128)
_CPU32 = DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32)


def _qwen35_file(tmp_path, quantize=()):
    """A tiny Qwen3.5 as the 9B files are laid out: nested LM, vision tower, MTP
    layers, untied head; the ``quantize`` layers in ComfyUI's INT8."""
    import json
    from safetensors.torch import save_file
    torch.manual_seed(0)
    lm = Qwen35TextEncoder(_TINY35)
    for p in lm.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    sd = {"model.language_model." + k: v for k, v in lm.state_dict().items()}
    sd["lm_head.weight"] = torch.randn(_TINY35.vocab_size, _TINY35.hidden_size) * 0.05
    for name in quantize:
        q, scale = quantize_weight(sd[name + ".weight"], 256)
        tag = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
        sd.update({name + ".weight": q, name + ".weight_scale": scale[:, None],
                   name + ".comfy_quant": torch.tensor(list(tag.encode()), dtype=torch.uint8)})
    sd |= {"model.visual.patch_embed.proj.bias": torch.zeros(4), "mtp.norm.weight": torch.zeros(4),
           "mtp.layers.0.self_attn.q_norm.weight": torch.zeros(4)}
    path = tmp_path / f"qwen35-{len(quantize)}.safetensors"
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))
    return str(path)


def test_qwen35_cached_decode_matches_full_recompute(tmp_path):
    enh = load_prompt_enhancer(_qwen35_file(tmp_path), _CPU32)
    ids = torch.randint(0, 1000, (80,), generator=torch.Generator().manual_seed(1)).tolist()
    # The prompt crosses the delta rule's 64-token chunk; a 2-token one is shorter than the conv.
    for split in (70, 2):
        forward = enh._decoder(80)
        with torch.no_grad():
            got = [forward(torch.tensor([ids[:split]]), 0)]
            got += [forward(torch.tensor([[t]]), split + i) for i, t in enumerate(ids[split:])]
            want = enh.lm.lm_head(enh.lm(torch.tensor([ids]))[0, split - 1:])
        torch.testing.assert_close(torch.stack(got), want, rtol=1e-3, atol=1e-4)


def test_qwen35_int8_file_keeps_its_int8_head_and_embedding(tmp_path):
    lm = "model.language_model."
    path = _qwen35_file(tmp_path, quantize=(lm + "embed_tokens", "lm_head", lm + "layers.1.self_attn.q_proj"))
    enh = load_prompt_enhancer(path, _CPU32)
    assert isinstance(enh.lm.embed_tokens, Int8Embedding) and isinstance(enh.lm.lm_head, Int8Linear)
    names = [n for _, n, _ in enh._linears()]
    assert "q_proj" in names and names.count("q_proj") == 1 and "in_proj_a" not in names and "lm_head" not in names
    plain = load_prompt_enhancer(_qwen35_file(tmp_path), _CPU32)
    prompt = enh.tok.encode("<|im_start|>user\nTags: a girl<|im_end|>\n").ids
    with torch.no_grad():
        a, b = (e._decoder(20)(torch.tensor([prompt]), 0) for e in (enh, plain))
    assert torch.cosine_similarity(a, b, dim=0) > 0.99
    # INT8 weights count one byte each, not the compute dtype's four.
    assert enh._need_bytes(100) - _VRAM_MARGIN < (plain._need_bytes(100) - _VRAM_MARGIN) / 2
    assert enh.describe("a girl", max_new_tokens=3, seed=1) == enh.describe("a girl", max_new_tokens=3, seed=1)


def test_qwen35_skips_thinking_and_rejects_anima_encoders(tmp_path):
    enh = load_prompt_enhancer(_qwen35_file(tmp_path), _CPU32)
    assert enh._answer() == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert enh._stop == {enh.tok.token_to_id("<|im_end|>"), enh.tok.token_to_id("<|endoftext|>")}
    from safetensors.torch import save_file
    head = {"embed_tokens.weight": torch.zeros(8, 4), "layers.0.linear_attn.A_log": torch.zeros(4), "norm.0.weight": torch.zeros(4, 4)}
    save_file(head, str(tmp_path / "anima.safetensors"))
    with pytest.raises(ValueError, match="can't write text"):
        load_prompt_enhancer(str(tmp_path / "anima.safetensors"), _CPU32)
