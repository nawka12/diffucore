"""Prompt enhancement: a Qwen3 / Qwen3-VL / Qwen3.5 language model (Krea 2's text
encoder, Qwen3-VL-4B-Instruct, by default) rewriting a short prompt into a
detailed one. Text only; a VL file's vision tower is never read.

Four jobs. :meth:`PromptEnhancer.enhance` asks for a rewrite in the
chat template (Krea 2: one descriptive paragraph). :meth:`PromptEnhancer.expand`
is a few-shot completion whose answer starts with the user's prompt verbatim,
so tags (Anima's ``@artist``, character, ``1girl``) can't be dropped; the model
only writes the sentences after them. :meth:`PromptEnhancer.describe` says a tag
list in sentences and adds nothing to it. :meth:`PromptEnhancer.revise` changes a
prompt as told ("replace the cat with a dog"), writing only the parts that change.

The Comfy-Org TE file holds all 36 layers and the final norm but no lm_head:
Qwen3-VL-4B (like Qwen3-0.6B/4B) ties it to the token embedding. Sampling
defaults are Qwen's generation config (temperature 0.7, top-p 0.8, top-k 20).
"""

from __future__ import annotations

import re
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from ..bundle import _build, _extract_component, _load_qwen35_state, _qwen3_config_from_sd
from ..conditioning.krea2_tokenizer import _QWEN_VOCAB
from ..conditioning.moss_tokenizer import MossTokenizer
from ..loading import load_state_dict
from ..models._int8 import Int8Embedding, Int8Linear, int8_fast_available
from ..models.qwen35_text import Qwen35Config, Qwen35TextEncoder
from ..models.qwen3_text import Qwen3TextEncoder, _apply_rope
from ..runtime import (DevicePolicy, _readahead, _stream_tensors, _upload, fp32_accumulation,
                       parked_on_cpu)

DEFAULT_INSTRUCTION = (
    "You rewrite prompts for a text-to-image model. Expand the user's prompt into one detailed "
    "paragraph describing the image: the main subject and what it is doing, then the colors, shapes, "
    "sizes, textures, materials and quantities, any text the user asked for (quoted exactly), where "
    "things sit relative to each other, the background and setting, the lighting, the camera framing, "
    "and the medium or art style. Keep every detail the user gave and never contradict it; only fill in "
    "what is missing, with concrete visual details. If the prompt is a list of tags, turn it into natural "
    "sentences. Describe only what is in the image. Write in English. Reply with the rewritten prompt "
    "only: no preamble, headings, lists or quotes, under 200 words."
)

# (short prompt, looks of its characters, sentences that follow it) in Anima's tag
# order: quality/meta/year/safety, 1girl/1boy, character, series, @artist, general
# tags. Named characters come without a word on their looks: the LM guesses those
# wrong, so only looks the prompt itself gives (the witch's hair) are repeated.
_FOX = ("a fox in a snowy forest", "",
        "A red fox pads through deep snow between tall pines, its breath fogging in the cold air. Soft "
        "morning light filters through the branches and glitters on the frost.")
ANIMA_EXAMPLES = (
    _FOX,
    ("1girl, hatsune miku, vocaloid, sitting, cafe", "",
     "Hatsune Miku sits by the cafe window with her chin resting on one hand, looking out at the street. "
     "Warm afternoon light falls across the table and a half-finished parfait, and the room behind her "
     "blurs softly."),
    ("masterpiece, best quality, newest, safe, 1girl, witch, long purple hair, library", "",
     "A young witch with long purple hair sits cross-legged on the floor of a candlelit library, a "
     "heavy spellbook open across her lap. Her wide-brimmed hat tilts back as she reads, and dust "
     "drifts through the warm light between towering shelves."),
    ("2girls, gotoh hitori, kita ikuyo, bocchi the rock!, stage", "",
     "Hitori hunches over her guitar at the edge of the stage while Kita leans toward the microphone, "
     "laughing. Coloured spotlights cut through the haze and the crowd is a dark blur in front of them."),
)
# For a prompt whose characters' looks are known. Kita's are left out on purpose:
# a character without them must not get any.
ANIMA_LOOKS_EXAMPLES = (
    _FOX,
    ("1girl, hatsune miku, vocaloid, sitting, cafe",
     "Hatsune Miku has very long aqua hair, twintails, aqua eyes.",
     "Hatsune Miku, her very long aqua twintails spilling over the chair, sits by the cafe window with her "
     "chin resting on one hand. Her aqua eyes follow the street outside, and warm afternoon light falls "
     "across a half-finished parfait."),
    ("2girls, gotoh hitori, kita ikuyo, bocchi the rock!, stage",
     "Gotoh Hitori has long pink hair, blue eyes.",
     "Hitori, with long pink hair and blue eyes, hunches over her guitar at the edge of the stage while Kita "
     "leans toward the microphone, laughing. Coloured spotlights cut through the haze."),
    ("masterpiece, best quality, 2girls, hirasawa yui, akiyama mio, k-on!, classroom",
     "Hirasawa Yui has short brown hair, brown eyes. Akiyama Mio has long black hair, hime cut, grey eyes.",
     "Yui, with short brown hair and brown eyes, slumps over a desk with a grin while Mio, with long black "
     "hair in a hime cut and grey eyes, stands beside her holding a stack of sheet music. Evening sun "
     "slants through the classroom windows."),
)

DESCRIBE_INSTRUCTION = (
    "You turn the tags of an anime image prompt into natural English sentences. Use every tag, and keep what "
    "existing sentences say. Begin with the subject. Call characters by their name and series, and always say what "
    "each one looks like when that is given in brackets. Say only what the tags say: never mention hair, eyes, "
    "clothes or ages that are not given. Write two to eight sentences. Reply with the sentences only."
)
# (tags, characters, sentences). Looks in brackets only where there are several
# characters: with one, the LM skips them there and uses them among the tags.
DESCRIBE_EXAMPLES = (
    ("a girl, witch, long purple hair, witch hat, black dress, sitting, reading, open book, candle, library", "",
     "A witch with long purple hair sits in a library, reading an open book by the light of a candle. She wears a "
     "black dress and a witch hat."),
    ("a girl, hatsune miku, vocaloid, twintails, smile, sitting, cafe, window, holding cup, looking at viewer, "
     "upper-body view, sunlight, very long aqua hair, aqua eyes", "Hatsune Miku",
     "Hatsune Miku from Vocaloid, with very long aqua twintails and aqua eyes, sits by a cafe window, holding a cup. "
     "She smiles and looks at the viewer as sunlight falls across her in this upper-body view."),
    ("a boy, sleeping, train", "",
     "A boy is sleeping on a train. He sits slumped in his seat with his head against the window."),
    ("two girls, gotoh hitori, kita ikuyo, bocchi the rock!, guitar, microphone, singing, stage, spotlight, crowd, "
     "seen from behind. Hitori looks terrified.", "Gotoh Hitori; Kita Ikuyo",
     "Gotoh Hitori and Kita Ikuyo from Bocchi the Rock! perform on a stage, seen from behind. Hitori plays the guitar "
     "and looks terrified, while Kita is singing into a microphone. A spotlight shines on them, and a crowd fills the "
     "space in front of the stage."),
    ("no humans, scenery, lighthouse, cliff, ocean, night, starry sky, shooting star", "",
     "A lighthouse stands on a cliff above the ocean at night. A shooting star crosses the starry sky over the water, "
     "and nobody is in sight."),
    ("two girls, hirasawa yui, akiyama mio, k-on!, school uniform, classroom, sunset, grin, holding sheet music, "
     "cowboy shot",
     "Hirasawa Yui (short brown hair, brown eyes); Akiyama Mio (long black hair, hime cut, grey eyes)",
     "Hirasawa Yui and Akiyama Mio from K-On! stand in a classroom at sunset, both in school uniform, in a cowboy "
     "shot. Yui, with short brown hair and brown eyes, has a wide grin. Mio, with long black hair in a hime cut and "
     "grey eyes, is holding sheet music."),
)

REVISE_INSTRUCTION = (
    "You edit the prompt of an anime image. You get its Danbooru tags, its numbered sentences (S1, S2, ...) and a "
    "request. Do what the request says and keep the rest: write one line for each tag that changes, as \"old tag -> new "
    "tags\" or \"old tag -> remove\", \"S1 -> the whole new sentence\" for a sentence that changes, and \"+ new tags\" for "
    "what replaces nothing. Tags and sentences describe the same image, so often both change. Change everything the request makes wrong: new clothes replace all the old clothes, but not "
    "what someone holds or does; a new character replaces the old one's name, series, gender, hair and eyes, but keeps "
    "the clothes, objects, pose and place. Where the request leaves the choice to you, name something specific, like the "
    "garments and their colors. Never mention what stays the same. Reply with the lines only, "
    "without comments."
)
# (tags, sentences, request, who the characters in it are, the lines that change).
REVISE_EXAMPLES = (
    ("masterpiece, best quality, @wlop, 1girl, hatsune miku, vocaloid, aqua hair, twintails, white shirt, blue necktie, "
     "pleated skirt, detached sleeves, smile, holding cup, sitting, cafe, window, sunlight", (),
     "change her clothes to a maid outfit", "",
     "white shirt -> maid, maid headdress\nblue necktie -> maid apron\npleated skirt -> remove\n"
     "detached sleeves -> remove"),
    ("newest, safe, 1girl, hatsune miku, vocaloid, very long hair, aqua hair, twintails, aqua eyes, black jacket, "
     "smile, holding microphone, standing, stage, stage lights, night",
     ("Hatsune Miku sings into a microphone in her black jacket, her long aqua twintails swaying as she moves.",
      "Blue spotlights cut through the haze behind her."),
     "change the character to gojo satoru", "gojo satoru from jujutsu kaisen: 1boy, short white hair, blue eyes",
     "1girl -> 1boy\nhatsune miku -> gojo satoru\nvocaloid -> jujutsu kaisen\nvery long hair -> short hair\n"
     "aqua hair -> white hair\ntwintails -> remove\naqua eyes -> blue eyes\n"
     "S1 -> Gojo Satoru sings into a microphone in his black jacket, his short white hair swaying as he moves.\n"
     "S2 -> Blue spotlights cut through the haze behind him."),
    ("1girl, witch, black hair, long hair, witch hat, black dress, black cat, holding cat, sitting, library, window", (),
     "replace the cat with an owl and dye her hair red", "",
     "black cat -> owl\nholding cat -> owl on arm\nblack hair -> red hair"),
    ("", ("A girl with short brown hair stands on a bridge in a long red coat.",
          "The afternoon sun shines on the river behind her, and she holds a coffee cup."),
     "make it a rainy night and give her an umbrella", "",
     "S2 -> Rain falls on the dark river behind her, city lights shimmer on the water, and she holds an umbrella and a "
     "coffee cup."),
    ("masterpiece, 2girls, gotoh hitori, kita ikuyo, bocchi the rock!, pink hair, red hair, blue eyes, bench, park",
     ("Hitori sleeps on a park bench under a tree while Kita feeds the pigeons.",),
     "replace the bench with a picnic blanket", "",
     "bench -> picnic blanket\nS1 -> Hitori sleeps on a picnic blanket under a tree while Kita feeds the pigeons."),
    ("best quality, @wlop", ("A boy with short black hair reads a newspaper at a bus stop.",
                             "He wears a blue jacket, and rain falls around him.", "A cat sleeps on the bench."),
     "change to hatsune miku", "hatsune miku from vocaloid: 1girl, very long aqua hair, twintails, aqua eyes",
     "S1 -> Hatsune Miku from Vocaloid, with very long aqua twintails and aqua eyes, reads a newspaper at a bus stop.\n"
     "S2 -> She wears a blue jacket, and rain falls around her."),
    ("best quality, 1girl, brown hair, ponytail, brown eyes, school uniform, red scarf, hat, sitting, classroom", (),
     "make her kita ikuyo, remove the hat, add a guitar on her back",
     "kita ikuyo from bocchi the rock!: 1girl, medium red hair, green eyes",
     "1girl -> 1girl, kita ikuyo, bocchi the rock!\nbrown hair -> red hair, medium hair\nponytail -> remove\n"
     "brown eyes -> green eyes\nhat -> remove\n+ guitar on back"),
)
_EDIT = re.compile(r"\s*(?:\+?\s*(?P<old>.+?)\s*(?:->|→)\s*(?P<new>.*)|\+\s*(?P<add>.+))")
_REMOVE = re.compile(r"\W*(?:removed?|deleted?|none|nothing)?\W*", re.I)
# "(No change needed)": LMs comment on what they leave alone.
_SAME = (r"(?:no (?:(?:other|more|new|further|additional|extra) )*(?:changes?|edits?|additions?|tags?)\b|unchanged\b|not changed\b|"
         r"(?:stays?|keep|kept|remains?) (?:the same|as is|unchanged)\b|(?:the )?same(?= as\b|\W*$)|as is\b|n/a\b)")
_UNCHANGED = re.compile(rf"\W*{_SAME}.*", re.I)
_REMARK = re.compile(rf"\s*[(\[]\s*(?:{_SAME}|(?:keeps?|kept|as per|as requested|already|note:|implied|optional|because|since|to match)\b)"
                     r"[^()\[\]]*[)\]]\.?", re.I)
_AFTER_SENTENCE = re.compile(rf"(?<=[.!?])\s*(?:\([^()]*\)|{_SAME}.*)[.\s]*$", re.I)


def read_edits(text: str) -> tuple[dict[str, str], list[str]]:
    """The lines :meth:`PromptEnhancer.revise` asks for, as ``(old tag or "S1" -> what
    takes its place, "" for nothing; texts to add)``, without the LM's remarks."""
    changed, added = {}, []
    for m in filter(None, map(_EDIT.fullmatch, text.splitlines())):
        new = _REMARK.sub("", m["add"] or m["new"]).strip()
        if re.fullmatch(r"\s*S\d+\s*", m["old"] or ""):
            new = _AFTER_SENTENCE.sub("", new)
        if _UNCHANGED.fullmatch(new) or not new and (m["add"] or m["new"]).strip():
            continue
        new = "" if _REMOVE.fullmatch(new) else new
        if m["old"]:
            changed[m["old"].strip()] = new
        elif new:
            added.append(new)
    return changed, added


_QWEN3_LEAF = "layers.0.self_attn.q_norm.weight"
_QWEN3_VL_ROPE_THETA = 5_000_000.0
_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
_VRAM_MARGIN = 512 * 2**20


class PromptEnhancer:
    """A Qwen3 LM left on its checkpoint's mmap, uploaded for each call and
    dropped afterward. ``int8`` quantizes the layers' linears on the GPU at
    upload (about half the VRAM and bytes read per token); the embedding,
    which is also the LM head, stays in the compute dtype."""

    def __init__(self, lm: Qwen3TextEncoder, policy: DevicePolicy, int8: bool = False,
                 tokenizer: Tokenizer | None = None):
        self.lm = lm
        self.policy = policy
        self.int8 = int8
        self.tok = tokenizer or Tokenizer.from_file(str(_QWEN_VOCAB))
        self._stop = {self.tok.token_to_id(t) for t in _STOP_TOKENS}
        self._newlines: set[int] | None = None

    def enhance(self, prompt: str, *, instruction: str | None = None, max_new_tokens: int = 400,
                **kwargs) -> str:
        """The prompt rewritten per ``instruction`` (chat template). Keyword
        arguments as :meth:`_run`."""
        text = (f"<|im_start|>system\n{instruction or DEFAULT_INSTRUCTION}<|im_end|>\n"
                f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n{self._answer()}")
        out = self._run(self.tok.encode(text).ids, max_new_tokens, self._stop, **kwargs)
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def expand(self, prompt: str, *, looks: str = "",
               examples: Sequence[tuple[str, str, str]] | None = None,
               max_new_tokens: int = 200, **kwargs) -> str:
        """``prompt`` verbatim, then the sentences the model adds after it in
        the style of ``examples`` (a few-shot completion; works on base models
        too). ``looks`` says what the prompt's characters look like ("Fern has long
        purple hair."); only the model sees it. Keyword arguments as :meth:`_run`."""
        head = " ".join(prompt.split()).rstrip(" ,.;")
        if examples is None:
            examples = ANIMA_LOOKS_EXAMPLES if looks else ANIMA_EXAMPLES
        def shot(short: str, looks: str) -> str:
            line = f"Looks: {looks}\n" if looks else ""
            return f"Short prompt: {short}\n{line}Detailed prompt: {short}."
        text = "".join(f"{shot(s, k)} {d}\n\n" for s, k, d in examples) + shot(head, looks)
        out = self._run(self.tok.encode(text).ids, max_new_tokens, self._stop | self._newline_ids(),
                        **kwargs)
        tail = self.tok.decode(out, skip_special_tokens=True).split("\n")[0].strip()
        return f"{head}. {tail}" if tail else f"{head}."

    def describe(self, tags: str, *, characters: str = "", review: Callable[[str], str] | None = None,
                 max_new_tokens: int = 400, **kwargs) -> list[str]:
        """``tags`` said in sentences (few-shot chat). ``characters`` names the known
        ones, each with its looks in brackets. ``review`` gets the text and returns
        what to tell the model about it, "" if it is fine; a second text is then
        written, and both are returned. Keyword arguments as :meth:`_run`."""
        def ask(tags: str, characters: str) -> str:
            return f"Tags: {tags}" + (f"\nCharacters: {characters}" if characters else "")

        texts = self._chat(DESCRIBE_INSTRUCTION, [(ask(t, c), d) for t, c, d in DESCRIBE_EXAMPLES],
                           ask(tags, characters), review and (lambda text: review(" ".join(text.split()))),
                           max_new_tokens, **kwargs)
        return [" ".join(t.split()) for t in texts]

    def revise(self, tags: str, sentences: Sequence[str], request: str, *, characters: str = "",
               review: Callable[[str], str] | None = None, max_new_tokens: int | None = None, **kwargs) -> list[str]:
        """What ``request`` ("change her clothes to a maid outfit") changes in a prompt's
        ``tags`` and ``sentences``, as lines for :func:`read_edits`. ``characters`` says
        who the ones in the request are. ``review`` as in :meth:`describe`. Keyword
        arguments as :meth:`_run`."""
        def ask(tags: str, sentences: Sequence[str], request: str, characters: str) -> str:
            return "\n".join([f"Tags: {tags or 'none'}", *(f"S{i}: {s}" for i, s in enumerate(sentences, 1)),
                              f"Request: {request}", *([f"Characters: {characters}"] if characters else [])])

        return self._chat(REVISE_INSTRUCTION, [(ask(*e[:-1]), e[-1]) for e in REVISE_EXAMPLES],
                          ask(tags, sentences, request, characters), review,
                          max_new_tokens or 160 + 2 * len(self.tok.encode(" ".join(sentences)).ids), **kwargs)

    def _chat(self, instruction: str, examples: Sequence[tuple[str, str]], question: str,
              review: Callable[[str], str] | None, max_new_tokens: int, **kwargs) -> list[str]:
        """The answer to ``question`` after ``examples`` of ``(question, answer)``, and a
        second one if ``review`` has something to say about the first."""
        def turn(role: str, text: str) -> str:
            return f"<|im_start|>{role}\n{text}<|im_end|>\n"

        texts, answer = [], self._answer()
        chat = turn("system", instruction) + "".join(
            turn("user", q) + turn("assistant", a) for q, a in examples) + turn("user", question)

        def follow_up(out: list[int]) -> list[int] | None:
            texts.append(self.tok.decode(out, skip_special_tokens=True).strip())
            note = review(texts[0]) if review and len(texts) == 1 else ""
            return self.tok.encode(chat + turn("assistant", texts[0]) + turn("user", note) + answer).ids if note else None

        self._run(self.tok.encode(chat + answer).ids, max_new_tokens, self._stop, follow_up=follow_up, **kwargs)
        return texts

    def _answer(self) -> str:
        """The opening of the model's turn. Every model but Qwen3-VL would reason
        aloud first without the empty block."""
        think = "" if self.lm.cfg.rope_theta == _QWEN3_VL_ROPE_THETA else "<think>\n\n</think>\n\n"
        return "<|im_start|>assistant\n" + think

    def _newline_ids(self) -> set[int]:
        """Tokens containing a newline (``Ċ`` in byte-level BPE): the end of a
        few-shot answer."""
        if self._newlines is None:
            self._newlines = {i for i in range(self.tok.get_vocab_size())
                              if "Ċ" in (self.tok.id_to_token(i) or "")}
        return self._newlines

    def _run(self, ids: list[int], max_new_tokens: int, stop: set[int], *, temperature: float = 0.7,
             top_p: float = 0.8, top_k: int = 20, min_p: float = 0.0, seed: int | None = None,
             make_room: Sequence[nn.Module] = (),
             progress_callback: Callable[[int, int], None] | None = None,
             follow_up: Callable[[list[int]], list[int] | None] | None = None) -> list[int]:
        """Generated token ids. ``temperature`` 0 is greedy. ``make_room`` are
        modules moved to CPU for the call when the LM wouldn't fit beside them
        (the loaded model's GPU-resident blocks). ``follow_up`` turns an answer into
        the next prompt (None: done), run while the LM is still on the device."""
        gen = torch.Generator()
        if seed is None:
            gen.seed()
        else:
            gen.manual_seed(seed)
        device = self.policy.device
        with ExitStack() as stack:
            if device.type == "cuda" and _free_vram(device) < self._need_bytes(
                    len(ids) + max_new_tokens * (2 if follow_up else 1)):
                stack.enter_context(parked_on_cpu(make_room))
            stack.enter_context(self._resident(device))
            stack.enter_context(torch.no_grad())
            stack.enter_context(fp32_accumulation())
            while True:
                out = self._generate(ids, max_new_tokens, temperature, top_p, top_k, gen, progress_callback,
                                     stop, min_p)
                ids = follow_up(out) if follow_up else None
                if ids is None:
                    return out

    def _linears(self) -> list[tuple[nn.Module, str, nn.Linear]]:
        return [(parent, name, child) for layer in self.lm.model.layers
                for parent in (layer.self_attn, layer.mlp)
                for name, child in parent.named_children() if isinstance(child, nn.Linear)]

    def _need_bytes(self, total: int) -> int:
        size = torch.finfo(self.policy.compute_dtype).bits // 8
        weights = sum(t.numel() * (size if t.is_floating_point() else t.element_size())
                      for t in _stream_tensors(self.lm))
        lin = sum(c.weight.numel() for _, _, c in self._linears()) if self.int8 else 0
        return weights - lin * (size - 1) + self._cache_bytes(total, size) + _VRAM_MARGIN

    def _cache_bytes(self, total: int, size: int) -> int:
        cfg = self.lm.cfg
        return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * total * size

    @contextmanager
    def _resident(self, device):
        """The LM on ``device`` for one call, read from the mmap one tensor at
        a time (a single up-front readahead of 8 GB would be evicted before
        use on a low-RAM box), restored to its mmap tensors afterward."""
        dtype = self.policy.compute_dtype
        linears = self._linears() if self.int8 else []
        skip = {id(c.weight) for _, _, c in linears}
        uploaded, swapped = [], []
        try:
            for t in _stream_tensors(self.lm):
                if id(t) not in skip:
                    _readahead([t])
                    uploaded.append((t, t.data))
                    t.data = _upload(t.data, device, dtype)
            for parent, name, child in linears:
                _readahead([child.weight])
                setattr(parent, name, Int8Linear.from_linear(child, device=device))
                swapped.append((parent, name, child))
            yield
        finally:
            for parent, name, child in swapped:
                setattr(parent, name, child)
            for t, master in uploaded:
                t.data = master
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _generate(self, ids, max_new_tokens, temperature, top_p, top_k, gen, progress_callback,
                  stop=None, min_p: float = 0.0) -> list[int]:
        stop = self._stop if stop is None else stop
        forward = self._decoder(len(ids) + max_new_tokens)
        device = self.policy.device
        step_ids = torch.tensor([ids], device=device)
        pos, out = 0, []
        for step in range(max_new_tokens):
            logits = forward(step_ids, pos)
            pos += step_ids.shape[1]
            nxt = _sample(logits, temperature, top_p, top_k, gen, min_p)
            out.append(nxt)   # kept: a newline stop can carry text (".\n" is one token)
            if nxt in stop:
                break
            step_ids = torch.tensor([[nxt]], device=device)
            if progress_callback is not None:
                progress_callback(step + 1, max_new_tokens)
        return out

    def _decoder(self, total: int) -> Callable[[torch.Tensor, int], torch.Tensor]:
        """``(ids, position) -> next-token logits`` over a fresh cache for ``total`` tokens."""
        cfg = self.lm.cfg
        emb = self.lm.model.embed_tokens.weight
        device, dtype = emb.device, emb.dtype
        # RoPE tables built in fp64 here: the module's inv_freq buffer is cast to
        # the compute dtype with the weights, too coarse for positions in the hundreds.
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float64,
                                                      device=device) / cfg.head_dim))
        ang = torch.arange(total, dtype=torch.float64, device=device)[:, None] * inv
        ang = torch.cat([ang, ang], dim=-1)
        cos, sin = ang.cos().to(dtype), ang.sin().to(dtype)
        kv = torch.empty(cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads, total, cfg.head_dim,
                         device=device, dtype=dtype)
        return lambda ids, pos: self._forward(ids, pos, cos, sin, kv)

    def _forward(self, ids: torch.Tensor, pos: int, cos, sin, kv) -> torch.Tensor:
        """Next-token logits (fp32) after ``ids`` at positions ``pos..``, with
        K/V appended to ``kv``. A multi-token call is the prefill (``pos`` 0)."""
        m = self.lm.model
        T = ids.shape[1]
        end = pos + T
        x = m.embed_tokens(ids)
        c, s = cos[None, pos:end], sin[None, pos:end]
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(1, T, a.num_heads, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(1, T, a.num_kv_heads, a.head_dim)).transpose(1, 2)
            v = a.v_proj(h).view(1, T, a.num_kv_heads, a.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, c, s)
            kv[i, 0, :, :, pos:end] = k
            kv[i, 1, :, :, pos:end] = v
            o = F.scaled_dot_product_attention(q, kv[i, 0, :, :, :end], kv[i, 1, :, :, :end],
                                               is_causal=T > 1, enable_gqa=True)
            x = x + a.o_proj(o.transpose(1, 2).reshape(1, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        head = getattr(self.lm, "lm_head", m.embed_tokens)   # tied, except TIPO's
        return F.linear(m.norm(x[0, -1]), head.weight).float()


class _Qwen35Enhancer(PromptEnhancer):
    """A Qwen3.5 LM: gated attention with a K/V cache in every fourth layer, in the
    others a linear attention whose cache is one state of a fixed size."""

    def _linears(self) -> list[tuple[nn.Module, str, nn.Linear]]:
        # ComfyUI's INT8 files leave the 32-wide in_proj_a / in_proj_b alone too.
        return [(parent, name, child) for parent in self.lm.modules() for name, child in parent.named_children()
                if isinstance(child, nn.Linear) and name not in ("in_proj_a", "in_proj_b")]

    def _cache_bytes(self, total: int, size: int) -> int:
        cfg = self.lm.cfg
        kv = 2 * cfg.num_key_value_heads * cfg.head_dim * total * size
        state = cfg.ssm_n_groups * cfg.ssm_d_state * cfg.ssm_head_dim * 4
        attn = len(cfg.self_attn_layers)
        return attn * kv + (cfg.num_hidden_layers - attn) * state

    def _decoder(self, total: int) -> Callable[[torch.Tensor, int], torch.Tensor]:
        cache = [{} for _ in self.lm.layers]
        head = getattr(self.lm, "lm_head", None)   # tied below 9B

        def forward(ids: torch.Tensor, pos: int) -> torch.Tensor:
            h = self.lm.decode(ids, pos, cache)
            return (F.linear(h, self.lm.embed_tokens.weight) if head is None else head(h))[0].float()
        return forward


def _sample(logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
            gen: torch.Generator, min_p: float = 0.0) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        vals, idx = logits.topk(min(top_k, logits.numel()))
    else:
        vals, idx = logits.sort(descending=True)
    probs = vals.softmax(-1)
    if top_p < 1.0:
        # Keep the smallest head whose mass reaches top_p (always the top token).
        probs = probs * ((probs.cumsum(-1) - probs) < top_p)
    if min_p > 0:
        probs = probs * (probs >= min_p * probs[0])
    choice = torch.multinomial(probs.cpu(), 1, generator=gen)
    return int(idx[choice.item()])


def _free_vram(device) -> int:
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def load_prompt_enhancer(path: str, policy: DevicePolicy, int8: bool = False) -> PromptEnhancer:
    """A Qwen3, Qwen3-VL or Qwen3.5 language-model file (Krea 2's TE, Anima's
    Qwen3-0.6B, MOSS-Image's Qwen3.5-9B, ...) as a :class:`PromptEnhancer`. The
    weights stay on the file's mmap until a call uploads them. ``int8`` applies only
    where the fast int8 path runs (CUDA sm75+ with Triton); a Qwen3.5 file can also
    come as ComfyUI INT8."""
    sd = load_state_dict(path, device="cpu")
    int8 = int8 and int8_fast_available(policy.device)
    if any(k.endswith("linear_attn.A_log") for k in sd):
        return _load_qwen35(sd, Path(path).name, policy, int8)
    lm = _extract_component(sd, _QWEN3_LEAF)
    if lm is None:
        raise ValueError(f"{Path(path).name} is not a Qwen3, Qwen3-VL or Qwen3.5 language model")
    if any(k.endswith("lm_head.weight") for k in sd):
        raise ValueError(f"{Path(path).name} has an untied LM head, which the prompt enhancer doesn't read")
    lm = {"model." + k: v for k, v in lm.items()}
    cfg = _qwen3_config_from_sd(lm)
    if any("visual." in k or "language_model." in k for k in sd):
        cfg = replace(cfg, rope_theta=_QWEN3_VL_ROPE_THETA)
    model = _build(Qwen3TextEncoder, cfg)
    model.load_state_dict(lm, strict=True, assign=True)
    return PromptEnhancer(model.eval(), policy, int8=int8)


def _load_qwen35(sd: dict, name: str, policy: DevicePolicy, int8: bool) -> PromptEnhancer:
    lm = _extract_component(sd, "embed_tokens.weight")
    if lm is None or "norm.weight" not in lm:
        raise ValueError(f"{name} is not a Qwen3.5 language model (Anima's Qwen3.5 encoders can't write text)")
    lm.update({k: v for k, v in sd.items() if k.startswith("lm_head.")})
    model = _build(_qwen35_lm, Qwen35Config.from_state_dict(lm), "lm_head.weight" in lm)
    _load_qwen35_state(model, lm, policy.compute_dtype)
    if isinstance(model.embed_tokens, Int8Embedding) and not hasattr(model, "lm_head"):
        raise ValueError(f"{name} has an INT8 embedding as its LM head, which the prompt enhancer doesn't read")
    return _Qwen35Enhancer(model.eval(), policy, int8, MossTokenizer()._tok)


def _qwen35_lm(cfg: Qwen35Config, untied: bool) -> Qwen35TextEncoder:
    lm = Qwen35TextEncoder(cfg)
    if untied:
        lm.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    return lm
