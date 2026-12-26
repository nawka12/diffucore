"""TIPO's decoder: the one-token path picks the same experts as the prefill's dense
one, and both match a loop over each token's experts."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from diffucore.models.qwen3_text import Qwen3Config
from diffucore.pipelines import tag_enhance as te
from diffucore.pipelines.prompt_enhance import _sample
from diffucore.runtime import DevicePolicy

_CPU = DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32)


def _tiny():
    torch.manual_seed(0)
    lm = te._tipo(Qwen3Config(vocab_size=64_032, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=8), 16, 24)
    for p in lm.parameters():
        if p.dim() != 1:
            torch.nn.init.normal_(p, std=0.2)
    for layer in lm.model.layers[1:]:
        torch.nn.init.normal_(layer.mlp.expert_bias, std=0.5)
    return lm.eval()


def test_experts_match_a_plain_loop():
    mlp = _tiny().model.layers[1].mlp
    x = torch.randn(1, 5, 32)
    with torch.no_grad():
        out = mlp(x)
        for i, tok in enumerate(x[0]):
            s = (mlp.gate.weight @ tok).sigmoid()
            top = (s + mlp.expert_bias).topk(8).indices
            want = sum(s[e] / s[top].sum() * (mlp.down_proj[e] @ (F.silu(mlp.gate_proj[e] @ tok) * (mlp.up_proj[e] @ tok)))
                       for e in top) + mlp.shared_expert(tok)
            torch.testing.assert_close(out[0, i], want, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(mlp(x[:, i:i + 1])[0, 0], want, rtol=1e-4, atol=1e-5)


def test_loads_and_splits_tags(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.save(str(tmp_path / "t.json"))
    save_file({k: v.contiguous() for k, v in _tiny().state_dict().items()}, str(tmp_path / "m.safetensors"))
    s = te.load_tag_suggester(str(tmp_path / "m.safetensors"), str(tmp_path / "t.json"), _CPU)
    assert s.lm.cfg.rope_theta == 100_000.0 and 64_001 in s._stop
    assert len(s._run([1, 2, 3], 4, set(), temperature=0)) == 4   # the real decode runs
    seen = {}
    def fake(ids, n, stop, **kw):
        seen.update(text=tok.decode(ids), **kw)
        return tok.encode(" book, long hair,\nshort: x").ids
    monkeypatch.setattr(s, "_run", fake)
    assert s.suggest("1girl, cafe", characters="fern", seed=3) == ["book", "long hair"]
    assert "characters: fern\ntarget: <|short|>\ntag: 1girl, cafe," in seen["text"] and "copyrights" not in seen["text"]
    assert seen["min_p"] == 0.1 and seen["seed"] == 3
    monkeypatch.setattr(s, "_run", lambda ids, n, stop, **kw: tok.encode(" book, long ha").ids[:n])
    assert s.suggest("1girl", max_new_tokens=14) == ["book"]        # cut off mid-tag
    save_file({"a": torch.zeros(1)}, str(tmp_path / "x.safetensors"))
    with pytest.raises(ValueError, match="not a TIPO"):
        te.load_tag_suggester(str(tmp_path / "x.safetensors"), str(tmp_path / "t.json"), _CPU)


def test_min_p_drops_the_unlikely():
    logits = torch.tensor([2.0, 1.9, -3.0])
    gen = torch.Generator().manual_seed(0)
    assert {_sample(logits, 1.0, 1.0, 0, gen, min_p=0.1) for _ in range(200)} == {0, 1}
