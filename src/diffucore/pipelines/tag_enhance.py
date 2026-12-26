"""Tag suggestions: TIPO v2.1 (KBlueLeaf/TIPO-v2.1-1B-A200M), a small language model
trained on Danbooru captions, continues a tag list.

It is a Qwen3-shaped decoder (GQA, per-head q/k norm) with an untied head and, past
the first layer, a mixture of 64 experts of which each token uses 8. So
:class:`PromptEnhancer` runs it once the experts are in place. The weights are under
the Kohaku License 1.0 and are not part of diffucore.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from ..bundle import _build, _qwen3_config_from_sd
from ..loading import load_state_dict
from ..models.qwen3_text import Qwen3Config, Qwen3MLP, Qwen3TextEncoder
from ..runtime import DevicePolicy
from .prompt_enhance import PromptEnhancer

_ROPE_THETA = 100_000.0
_EXPERTS_PER_TOKEN = 8
_FIRST_SPECIAL = 64_000   # the ids from here on are control tokens


class _ExpertMLP(nn.Module):
    """One shared SwiGLU plus the ``_EXPERTS_PER_TOKEN`` best of a stack of them,
    weighted by their normalized sigmoid scores. ``expert_bias`` only steers the
    choice (it balanced the experts' load in training)."""

    def __init__(self, hidden: int, inner: int, experts: int):
        super().__init__()
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.expert_bias = nn.Parameter(torch.empty(experts))
        self.gate_proj = nn.Parameter(torch.empty(experts, inner, hidden))
        self.up_proj = nn.Parameter(torch.empty(experts, inner, hidden))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, inner))
        self.shared_expert = Qwen3MLP(Qwen3Config(hidden_size=hidden, intermediate_size=inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x[0]
        scores = F.linear(flat.float(), self.gate.weight.float()).sigmoid()
        chosen = (scores + self.expert_bias.float()).topk(_EXPERTS_PER_TOKEN, dim=-1).indices
        weight = scores.gather(1, chosen)
        weight = weight / weight.sum(-1, keepdim=True)
        if len(flat) == 1:
            use = chosen[0]
        else:
            # The prefill: every expert on every token beats a loop over what each one
            # needs, whose sizes would have to be read back from the GPU.
            use = slice(None)
            weight = torch.zeros_like(scores).scatter(1, chosen, weight)
        hidden = F.silu(flat @ self.gate_proj[use].mT) * (flat @ self.up_proj[use].mT)
        routed = hidden @ self.down_proj[use].mT                      # (experts, tokens, hidden)
        routed = (routed * weight.T[..., None].to(x.dtype)).sum(0)
        return routed[None] + self.shared_expert(x)


class TagSuggester(PromptEnhancer):
    """TIPO on its checkpoint's mmap, uploaded for each call like
    :class:`PromptEnhancer`."""

    def __init__(self, lm: Qwen3TextEncoder, tokenizer: Tokenizer, policy: DevicePolicy):
        self.lm = lm
        self.policy = policy
        self.int8 = False
        self.tok = tokenizer
        self._stop = set(range(_FIRST_SPECIAL, lm.cfg.vocab_size))
        self._newlines = None

    def suggest(self, tags: str, *, characters: str = "", series: str = "",
                max_new_tokens: int = 80, **kwargs) -> list[str]:
        """More tags for the comma-separated ``tags``, as TIPO wrote them: they can
        repeat or contradict the prompt. Keyword arguments as :meth:`_run`."""
        meta = "".join(f"{name}: {value}\n" for name, value in
                       (("characters", characters), ("copyrights", series)) if value)
        text = (f"<|bos|>quality: masterpiece, newest\nrating: safe\n{meta}"
                f"target: <|short|>\ntag: {tags},")
        ids = self.tok.encode(text, add_special_tokens=False).ids
        out = self._run(ids, max_new_tokens, self._stop | self._newline_ids(),
                        **{"temperature": 0.8, "top_p": 1.0, "top_k": 0, "min_p": 0.1, **kwargs})
        found = self.tok.decode(out, skip_special_tokens=True).split("\n")[0].split(",")
        if len(out) == max_new_tokens:
            found = found[:-1]   # cut off mid-tag
        return [t.strip() for t in found if t.strip()]


def load_tag_suggester(path: str, tokenizer_path: str, policy: DevicePolicy) -> TagSuggester:
    """TIPO v2.1's ``model.safetensors`` and ``tokenizer.json``."""
    sd = load_state_dict(path, device="cpu")
    if "model.layers.1.mlp.expert_bias" not in sd:
        raise ValueError(f"{path} is not a TIPO v2 model")
    cfg = _qwen3_config_from_sd(sd)
    cfg.rope_theta = _ROPE_THETA
    lm = _build(_tipo, cfg, *sd["model.layers.1.mlp.gate_proj"].shape[:2])
    lm.load_state_dict(sd, strict=True, assign=True)
    return TagSuggester(lm.eval(), Tokenizer.from_file(tokenizer_path), policy)


def _tipo(cfg: Qwen3Config, experts: int, inner: int) -> Qwen3TextEncoder:
    lm = Qwen3TextEncoder(cfg)
    for layer in lm.model.layers[1:]:
        layer.mlp = _ExpertMLP(cfg.hidden_size, inner, experts)
    lm.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    return lm
