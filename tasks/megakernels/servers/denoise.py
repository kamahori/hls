"""The pinned denoising schedules of the diffusion-LM megakernel tasks, run and replayed.

A diffusion LM does not emit one token per forward. It refines a canvas: every step is one
forward of the model over a partly-masked (LLaDA) or partly-noised (DiffusionGemma) canvas,
after which a schedule decides which positions to *commit* and with which tokens. Teacher
forcing does not apply, so the grade is a replay: the server reports its trajectory -- which
positions it committed at each step, with which tokens -- and the oracle rebuilds every canvas
the server says it denoised from that report, runs the reference forward on it once, and asks
whether the schedule, under the reference's logits, would have made the same decisions.

Two schedules, each the checkpoint's own default, with one numerical pin each:

``LowConfidenceSchedule`` (LLaDA-8B-Instruct, the reference ``generate`` of the LLaDA repository)
    ``gen_length`` 256 masks after the prompt, split into blocks of 32 denoised left to right
    (semi-autoregressive); ``steps`` 256, so 32 steps per block and one committed token per
    step; temperature 0; ``remasking='low_confidence'``: at each step the token at a masked
    position of the current block is the argmax of its logits, its confidence the softmax
    probability of that argmax, and the step commits the most confident masked position of the
    block. A committed token is never remasked. Pin: the softmax is taken in fp32 (the
    repository takes it in the logits' bf16, whose 8-bit mantissa ties confidences that fp32
    separates). Ties go to the lowest index (``torch.argmax`` / ``torch.topk`` order).

``EntropyBoundSchedule`` (DiffusionGemma, ``DiffusionGemmaGenerationMixin.generate`` with the
checkpoint's ``generation_config.json``)
    One canvas of 256 tokens after the prompt (``canvas_length`` 256 = ``max_new_tokens`` 256),
    at most 48 steps, a linear temperature schedule from 0.8 (first step) to 0.4 (last), the
    entropy-bound sampler (bound 0.1): each step draws a token at every canvas position from the
    temperature-scaled logits, accepts the lowest-entropy positions whose summed entropy minus
    the largest stays within the bound, and re-noises every other position with a uniformly
    random token; the step's scaled logits self-condition the next step; denoising stops once
    the argmax canvas is unchanged from the previous step and the mean entropy is below 0.005.
    The output is the last step's argmax canvas, cut after the first end-of-turn id. Pin: the
    randomness. ``torch.multinomial`` and ``torch.randint`` streams are not reproducible across
    implementations, so every random draw is a counter-based hash of (seed, step, position,
    lane): the canvas initialization and each re-noise are ``hash % vocab``, and the draw at a
    position is the Gumbel-max ``argmax_v(scaled_logit[v] + gumbel(hash(seed, step, pos, v)))``,
    which samples exactly the distribution ``multinomial(softmax(scaled_logits))`` does.

Standalone: this file is copied into the baseline image beside ``server_hf_denoising.py`` and
imported by the oracle (``tasks.megakernels.common.denoising``), so it imports nothing but torch
(lazily) and the standard library. The pure trajectory checks run without torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

LOW_CONFIDENCE = "llada_low_confidence"
ENTROPY_BOUND = "diffusion_gemma_entropy_bound"


# ---------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LowConfidenceSchedule:
    """LLaDA's semi-autoregressive low-confidence remasking (module docstring)."""

    gen_length: int = 256
    block_length: int = 32
    steps: int = 256
    mask_id: int = 126336
    vocab_size: int = 126464
    name: str = LOW_CONFIDENCE

    def __post_init__(self) -> None:
        if self.gen_length % self.block_length or self.steps % self.blocks:
            raise ValueError(f"{self}: gen_length must split into blocks and steps evenly over them")

    @property
    def blocks(self) -> int:
        return self.gen_length // self.block_length

    @property
    def steps_per_block(self) -> int:
        return self.steps // self.blocks

    def transfer_counts(self) -> list[int]:
        """Tokens committed at each step of a block (LLaDA's ``get_num_transfer_tokens`` on a block
        of ``block_length`` masks): the even share, the remainder one each to the first steps."""
        base, rem = divmod(self.block_length, self.steps_per_block)
        return [base + (1 if i < rem else 0) for i in range(self.steps_per_block)]

    def step_counts(self) -> list[int]:
        """Tokens committed at every step of the whole schedule, in order."""
        return self.transfer_counts() * self.blocks

    def launches_per_request(self) -> int:
        """Forwards a request may run before its first token is out: one block's steps."""
        return self.steps_per_block

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EntropyBoundSchedule:
    """DiffusionGemma's entropy-bound sampler with pinned randomness (module docstring)."""

    canvas_length: int = 256
    max_steps: int = 48
    entropy_bound: float = 0.1
    t_min: float = 0.4
    t_max: float = 0.8
    stability_threshold: int = 1
    confidence_threshold: float = 0.005
    vocab_size: int = 262144
    seed: int = 20261210
    name: str = ENTROPY_BOUND

    def temperature(self, k: int) -> float:
        """The temperature of step ``k`` (0-based): transformers counts steps down from
        ``max_steps`` to 1 and scales ``t_min + (t_max - t_min) * remaining / max_steps``."""
        remaining = self.max_steps - k
        return self.t_min + (self.t_max - self.t_min) * (remaining / self.max_steps)

    def launches_per_request(self) -> int:
        """Forwards a request may run: the prompt's encoder pass and every denoising step."""
        return self.max_steps + 1

    def describe(self) -> dict:
        return asdict(self)


Schedule = LowConfidenceSchedule | EntropyBoundSchedule


def schedule_from_dict(d: dict) -> Schedule:
    d = dict(d)
    name = d.get("name")
    if name == LOW_CONFIDENCE:
        return LowConfidenceSchedule(**d)
    if name == ENTROPY_BOUND:
        return EntropyBoundSchedule(**d)
    raise ValueError(f"unknown denoising schedule {name!r}")


# ---------------------------------------------------------------------------------------------
# Pinned randomness (EntropyBoundSchedule)
# ---------------------------------------------------------------------------------------------
_M32 = 0xFFFFFFFF


def hash32(seed, step, pos, lane):
    """The pinned 32-bit hash: uint32 arithmetic modulo 2**32 throughout.

    ``x = seed*0x9E3779B1 + step*0x85EBCA77 + pos*0xC2B2AE3D + lane*0x27D4EB2F`` (mod 2**32), then
    the lowbias32 finalizer: ``x ^= x >> 16; x *= 0x7FEB352D; x ^= x >> 15; x *= 0x846CA68B;
    x ^= x >> 16``. Works on Python ints and on int64 torch tensors (values kept below 2**32; a
    wrapped int64 product still has the right low 32 bits)."""
    x = (seed * 0x9E3779B1 + step * 0x85EBCA77 + pos * 0xC2B2AE3D + lane * 0x27D4EB2F) & _M32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    x = x ^ (x >> 16)
    return x


def noise_tokens(s: EntropyBoundSchedule, step: int, device=None, initial: bool = False):
    """The re-noise tokens of step ``step`` at every canvas position (lane ``vocab``), or the
    initial canvas (``initial``: step 0, lane ``vocab + 1``)."""
    import torch
    pos = torch.arange(s.canvas_length, dtype=torch.int64, device=device)
    lane = s.vocab_size + (1 if initial else 0)
    return hash32(s.seed, 0 if initial else step, pos, lane) % s.vocab_size


def gumbel(s: EntropyBoundSchedule, step: int, device=None):
    """``[canvas_length, vocab]`` fp32 Gumbel noise of step ``step``: ``u = ((h >> 9) + 0.5) / 2**23``,
    ``g = -log(-log(u))``, with ``h = hash32(seed, step, pos, v)``."""
    import torch
    pos = torch.arange(s.canvas_length, dtype=torch.int64, device=device)[:, None]
    v = torch.arange(s.vocab_size, dtype=torch.int64, device=device)[None, :]
    h = hash32(s.seed, step, pos, v)
    u = ((h >> 9).to(torch.float32) + 0.5) / float(1 << 23)
    return -torch.log(-torch.log(u))


# ---------------------------------------------------------------------------------------------
# Trajectory checks (pure)
# ---------------------------------------------------------------------------------------------
def first_stop(tokens: Sequence[int], stops: Sequence[int]) -> int | None:
    stop = set(stops)
    for i, t in enumerate(tokens):
        if t in stop:
            return i
    return None


def check_low_confidence(steps: Sequence, s: LowConfidenceSchedule, served: Sequence[int] | None,
                         stops: Sequence[int]) -> tuple[list[int], str | None]:
    """The generated canvas the trajectory builds, and what is wrong with it (None when nothing).

    A conforming trajectory runs whole blocks, ``steps_per_block`` steps each, committing exactly
    the schedule's count per step at masked positions of the step's own block; it stops after
    the first block holding an end-of-turn id or after the last block; and the served ids are its
    canvas up to and including the first end-of-turn id (all of it when there is none)."""
    canvas = [s.mask_id] * s.gen_length
    counts = s.step_counts()
    if not isinstance(steps, list) or not steps:
        return canvas, "the trajectory has no steps"
    if len(steps) > s.steps:
        return canvas, f"{len(steps)} steps, more than the schedule's {s.steps}"
    if len(steps) % s.steps_per_block:
        return canvas, f"{len(steps)} steps is not a whole number of {s.steps_per_block}-step blocks"
    for k, step in enumerate(steps):
        block = k // s.steps_per_block
        lo, hi = block * s.block_length, (block + 1) * s.block_length
        if not isinstance(step, list) or len(step) != counts[k]:
            return canvas, f"step {k} commits {len(step) if isinstance(step, list) else step!r}, the schedule {counts[k]}"
        for pair in step:
            if not (isinstance(pair, list) and len(pair) == 2 and all(type(x) is int for x in pair)):
                return canvas, f"step {k}: {pair!r} is not a [position, token] pair of integers"
            pos, tok = pair
            if not lo <= pos < hi:
                return canvas, f"step {k} commits position {pos} outside its block [{lo}, {hi})"
            if canvas[pos] != s.mask_id:
                return canvas, f"step {k} commits position {pos}, committed already"
            if not 0 <= tok < s.vocab_size or tok == s.mask_id:
                return canvas, f"step {k} commits token {tok} at {pos}, not a vocabulary token"
            canvas[pos] = tok
        if (k + 1) % s.steps_per_block == 0 and k + 1 < len(steps):
            if first_stop(canvas[:hi], stops) is not None:
                return canvas, f"block {block} holds an end-of-turn id, yet the trajectory goes on"
    ran = len(steps) // s.steps_per_block
    end = ran * s.block_length
    stop = first_stop(canvas[:end], stops)
    if stop is None and ran < s.blocks:
        return canvas, f"stopped after {ran} of {s.blocks} blocks without an end-of-turn id"
    want = canvas[:end] if stop is None else canvas[:stop + 1]
    if served is not None and list(served) != want:
        return canvas, (f"the served token_ids ({len(served)}) are not the trajectory's canvas up to its first "
                        f"end-of-turn id ({len(want)})")
    return canvas, None


def check_entropy_bound(steps: Sequence, s: EntropyBoundSchedule, served: Sequence[int] | None,
                        stops: Sequence[int]) -> str | None:
    """What is wrong with an entropy-bound trajectory's shape (None when nothing): 1 to
    ``max_steps`` steps, each a list of distinct in-canvas [position, token] pairs, and served
    ids no longer than the canvas, ending at the first end-of-turn id when there is one."""
    if not isinstance(steps, list) or not steps:
        return "the trajectory has no steps"
    if len(steps) > s.max_steps:
        return f"{len(steps)} steps, more than the schedule's {s.max_steps}"
    for k, step in enumerate(steps):
        if not isinstance(step, list):
            return f"step {k} is not a list"
        seen = set()
        for pair in step:
            if not (isinstance(pair, list) and len(pair) == 2 and all(type(x) is int for x in pair)):
                return f"step {k}: {pair!r} is not a [position, token] pair of integers"
            pos, tok = pair
            if not 0 <= pos < s.canvas_length or pos in seen:
                return f"step {k}: position {pos} out of the canvas or accepted twice"
            if not 0 <= tok < s.vocab_size:
                return f"step {k}: token {tok} outside the vocabulary"
            seen.add(pos)
    if served is not None:
        if not served or len(served) > s.canvas_length:
            return f"{len(served or [])} served ids for a {s.canvas_length}-token canvas"
        stop = first_stop(served, stops)
        if stop is not None and stop != len(served) - 1:
            return "the served ids go on past an end-of-turn id"
        if stop is None and len(served) != s.canvas_length:
            return f"{len(served)} served ids end on no end-of-turn id short of the {s.canvas_length}-token canvas"
    return None


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
def load_model(src: str, *, dtype: str = "bfloat16", remote: bool = False, device: str = "cuda"):
    """Tokenizer and model of a diffusion-LM checkpoint: transformers' own class for the
    checkpoint's architecture when it has one (``DiffusionGemmaForBlockDiffusion``), else the
    checkpoint's code through ``AutoModel`` (LLaDA). Returns ``(tokenizer, model, loading_info)``."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    kw = {"trust_remote_code": True} if remote else {}
    config = AutoConfig.from_pretrained(src, local_files_only=True, **kw)
    arch = (getattr(config, "architectures", None) or [""])[0]
    if arch and hasattr(transformers, arch):
        cls = getattr(transformers, arch)
    else:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = _post_init_compat(get_class_from_dynamic_module(config.auto_map["AutoModel"], src, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, **kw)
    model, info = cls.from_pretrained(src, local_files_only=True, dtype=getattr(torch, dtype),
                                      output_loading_info=True, **kw)
    model.to(device).eval()
    return tok, model, info


def _post_init_compat(cls):
    """Checkpoint code written for transformers 4 whose model never calls ``post_init`` (LLaDA's
    ``LLaDAModelLM``) lacks the attributes transformers 5's loader reads (``all_tied_weights_keys``,
    ...): call it at the end of ``__init__``, and let its ``tie_weights`` take transformers 5's keywords. Changes no weight: the loader fills every parameter
    from the checkpoint afterwards, and a parameter it does not fill is refused by the caller."""
    if getattr(cls, "_hls_post_init_compat", False):
        return cls
    init = cls.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    cls.__init__ = __init__
    tie = cls.__dict__.get("tie_weights")
    if tie is not None:  # transformers 5 passes keywords the old signature does not take
        cls.tie_weights = lambda self, *a, **kw: tie(self)
    cls._hls_post_init_compat = True
    return cls


@dataclass
class RunResult:
    """One request's run of a schedule: the served ids (through the first end-of-turn id), the
    trajectory, and the finish reason."""

    tokens: list[int]
    steps: list[list[list[int]]]
    finish: str
    canvas: list[int] = field(default_factory=list)


def _llada_logits(model, ids, mask=None):
    # use_cache / return_dict explicit: LLaDA's code reads them off a config transformers 5 no
    # longer fills in.
    out = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
    return out.logits


def run_low_confidence(model, prompts: list[list[int]], s: LowConfidenceSchedule, stops: Sequence[int],
                       *, on_block: Callable[[int, list[int], bool], None] | None = None,
                       device: str = "cuda") -> list[RunResult]:
    """Run the low-confidence schedule over a batch of prompts (right-padded, with a key mask when
    their lengths differ), each until the block holding its first end-of-turn id. ``on_block(i,
    tokens, finished)`` is called with request ``i``'s newly final tokens after each block."""
    import torch
    n = len(prompts)
    lens = [len(p) for p in prompts]
    width = max(lens) + s.gen_length
    x = torch.full((n, width), s.mask_id, dtype=torch.long, device=device)
    mask = torch.zeros((n, width), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        x[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
        mask[i, :len(p) + s.gen_length] = 1
    ragged = len(set(lens)) > 1
    live = list(range(n))
    steps: list[list[list[list[int]]]] = [[] for _ in range(n)]
    counts = s.transfer_counts()
    done: dict[int, RunResult] = {}
    emitted = [0] * n
    for block in range(s.blocks):
        for j in range(s.steps_per_block):
            rows = torch.tensor(live, device=device)
            logits = _llada_logits(model, x[rows], mask[rows] if ragged else None)
            for r, i in enumerate(live):
                lo = lens[i] + block * s.block_length
                bl = logits[r, lo:lo + s.block_length].float()
                conf, x0 = torch.softmax(bl, dim=-1).max(dim=-1)
                masked = x[i, lo:lo + s.block_length] == s.mask_id
                conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
                sel = torch.topk(conf, k=counts[j]).indices
                x[i, lo + sel] = x0[sel]
                steps[i].append([[int(block * s.block_length + p), int(x0[p])] for p in sel.tolist()])
        still = []
        for i in live:
            gen = x[i, lens[i]:lens[i] + s.gen_length].tolist()
            end = (block + 1) * s.block_length
            stop = first_stop(gen[:end], stops)
            last = stop is not None or block == s.blocks - 1
            final = gen[:end] if stop is None else gen[:stop + 1]
            if on_block is not None:
                on_block(i, final[emitted[i]:], last)
            emitted[i] = len(final)
            if last:
                done[i] = RunResult(tokens=final, steps=steps[i], finish="stop" if stop is not None else "length",
                                    canvas=gen[:end])
            else:
                still.append(i)
        live = still
        if not live:
            break
    return [done[i] for i in range(n)]


@dataclass
class ReplayResult:
    """What a replay found: one entry per schedule decision, 0.0 where the reference agrees (or
    ties) and the reference's log-probability gap where it does not. ``kinds`` counts flips by
    kind; ``steps`` the forwards replayed."""

    gaps: list[float]
    kinds: dict[str, int]
    steps: int
    #: The reference's own decision at the first disagreement, for diagnostics.
    first_flip: dict | None = None

    def as_dict(self) -> dict:
        return {"gaps": self.gaps, "kinds": self.kinds, "steps": self.steps, "first_flip": self.first_flip}


def replay_low_confidence(model, prompt: list[int], steps: list, s: LowConfidenceSchedule,
                          device: str = "cuda") -> ReplayResult:
    """Replay a (shape-checked) low-confidence trajectory one forward per step on the canvas it
    says it denoised. Per committed token two decisions: the token (a flip when it is not the
    reference's argmax at its position; gap = the argmax's log-probability minus the token's) and
    the position (a flip when another masked position of the block is more confident under the
    reference; gap = that confidence's log minus this position's). Exact ties are no flip."""
    import torch
    P = len(prompt)
    x = torch.full((1, P + s.gen_length), s.mask_id, dtype=torch.long, device=device)
    x[0, :P] = torch.tensor(prompt, dtype=torch.long, device=device)
    gaps: list[float] = []
    kinds = {"token": 0, "position": 0}
    first = None
    for k, step in enumerate(steps):
        block = k // s.steps_per_block
        lo = P + block * s.block_length
        logits = _llada_logits(model, x)
        bl = logits[0, lo:lo + s.block_length].float()
        logp = torch.log_softmax(bl, dim=-1)
        best_lp, best_tok = logp.max(dim=-1)
        masked = x[0, lo:lo + s.block_length] == s.mask_id
        conf_lp = torch.where(masked, best_lp, torch.full_like(best_lp, -math.inf))
        top_conf = float(conf_lp.max())
        for pos, tok in step:
            p = pos - block * s.block_length
            tg = float(best_lp[p] - logp[p, tok])
            pg = float(top_conf - best_lp[p])
            gaps += [max(tg, 0.0), max(pg, 0.0)]
            if tg > 0:
                kinds["token"] += 1
            if pg > 0:
                kinds["position"] += 1
            if (tg > 0 or pg > 0) and first is None:
                first = {"step": k, "position": pos, "token": tok, "token_gap": tg, "position_gap": pg,
                         "reference_token": int(best_tok[p]),
                         "reference_position": int(conf_lp.argmax()) + block * s.block_length}
        for pos, tok in step:
            x[0, P + pos] = tok
    return ReplayResult(gaps=gaps, kinds=kinds, steps=len(steps), first_flip=first)


# --- DiffusionGemma -------------------------------------------------------------------------------
class _DGState:
    """The encoder pass of one prompt: its cache, the decoder's masks and positions."""

    def __init__(self, model, prompt: list[int], s: EntropyBoundSchedule, device: str) -> None:
        import torch
        from transformers import DynamicCache
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        self.cache = DynamicCache(config=model.config.get_text_config(decoder=True))
        cur = ids.shape[1]
        enc_pos = torch.arange(0, cur, dtype=torch.int32, device=device).unsqueeze(0)
        self.dec_pos = torch.arange(cur, cur + s.canvas_length, dtype=torch.int32, device=device).unsqueeze(0)
        attn = torch.ones((1, cur), dtype=torch.bool, device=device)
        dec_attn = torch.nn.functional.pad(attn, (0, s.canvas_length), value=True)
        unprocessed, enc_masks = model._prepare_encoder_inputs(
            input_ids=ids, attention_mask=attn, encoder_position_ids=enc_pos, cache=self.cache, is_prefill=True,
            canvas_length=s.canvas_length, batch_size=1)
        out = model.model.encoder(input_ids=unprocessed, attention_mask=enc_masks, cache=self.cache,
                                  position_ids=enc_pos)
        self.cache = out.cache
        canvas0 = noise_tokens(s, 0, device=device, initial=True).unsqueeze(0)
        self.masks = model.model.decoder.create_diffusion_decoder_attention_mask(
            config=model.config, inputs_embeds=canvas0.unsqueeze(-1), cache=self.cache,
            decoder_attention_mask=dec_attn)
        self.canvas0 = canvas0

    def step(self, model, canvas, sc):
        out = model(decoder_input_ids=canvas, self_conditioning_logits=sc, decoder_attention_mask=self.masks,
                    cache=self.cache, decoder_position_ids=self.dec_pos)
        return out.logits[0]  # [canvas, vocab] fp32 (soft-capped)


def _entropy_bound_accept(entropy, bound: float):
    """The accepted-position mask and, per position, the sum of the entropies ranked below it
    (what the bound is compared with)."""
    import torch
    sorted_h, idx = torch.sort(entropy, dim=-1, descending=False)
    below = torch.cumsum(sorted_h, dim=-1) - sorted_h
    accepted = torch.zeros_like(entropy, dtype=torch.bool).scatter(-1, idx, below <= bound)
    margin = torch.zeros_like(entropy).scatter(-1, idx, below)
    return accepted, margin


def _step_decisions(logits, s: EntropyBoundSchedule, k: int):
    import torch
    scaled = logits.float() / s.temperature(k)
    g = gumbel(s, k, device=logits.device)
    drawn = scaled + g
    draw_tok = drawn.argmax(dim=-1)
    entropy = torch.distributions.Categorical(logits=scaled).entropy()
    accepted, margin = _entropy_bound_accept(entropy, s.entropy_bound)
    return scaled, drawn, draw_tok, entropy, accepted, margin


def run_entropy_bound(model, prompt: list[int], s: EntropyBoundSchedule, stops: Sequence[int],
                      device: str = "cuda") -> RunResult:
    """Run the entropy-bound schedule with the pinned randomness on one prompt."""
    import torch
    st = _DGState(model, prompt, s, device)
    canvas, sc, prev_argmax = st.canvas0, None, None
    steps: list[list[list[int]]] = []
    argmax_canvas = canvas[0]
    for k in range(s.max_steps):
        logits = st.step(model, canvas, sc)
        scaled, _, draw_tok, entropy, accepted, _ = _step_decisions(logits, s, k)
        steps.append([[int(p), int(draw_tok[p])] for p in torch.nonzero(accepted).flatten().tolist()])
        argmax_canvas = scaled.argmax(dim=-1)
        noise = noise_tokens(s, k, device=device)
        canvas = torch.where(accepted, draw_tok, noise).unsqueeze(0)
        stable = prev_argmax is not None and bool((prev_argmax == argmax_canvas).all())
        if s.stability_threshold == 0:
            stable = True
        prev_argmax = argmax_canvas
        sc = scaled.to(model.model.decoder.embed_tokens.weight.dtype).unsqueeze(0)
        if stable and float(entropy.mean()) < s.confidence_threshold:
            break
    out = argmax_canvas.tolist()
    stop = first_stop(out, stops)
    tokens = out if stop is None else out[:stop + 1]
    return RunResult(tokens=tokens, steps=steps, finish="stop" if stop is not None else "length", canvas=out)


def replay_entropy_bound(model, prompt: list[int], steps: list, served: list[int], s: EntropyBoundSchedule,
                         device: str = "cuda") -> ReplayResult:
    """Replay an entropy-bound trajectory: the canvas of step ``k+1`` is the server's accepted tokens
    over the pinned re-noise of step ``k``, and the self-conditioning is the reference's own scaled
    logits of the step before. Decisions, each 0.0 or a gap:

    - membership, per canvas position per step: a flip when the server's accepted set and the
      reference's differ there; gap = how far the position's ranked-below entropy sum is from the
      bound, in nats;
    - token, per accepted position: a flip when the token is not the reference's Gumbel-max draw;
      gap = the draw's perturbed scaled logit minus the token's;
    - stop, per step: a flip when the server stopped where the criterion does not hold under the
      reference, or went on where it does (or ran past ``max_steps``); gap = ``|ln(mean entropy /
      threshold)|`` (infinite when stability disagrees);
    - output, per served position: a flip when the served id is not the reference's argmax of the
      last step; gap = the argmax's scaled logit minus the served id's."""
    import torch
    st = _DGState(model, prompt, s, device)
    canvas, sc, prev_argmax = st.canvas0, None, None
    gaps: list[float] = []
    kinds = {"membership": 0, "token": 0, "stop": 0, "output": 0}
    first = None
    scaled = None
    for k, step in enumerate(steps):
        logits = st.step(model, canvas, sc)
        scaled, drawn, draw_tok, entropy, accepted, margin = _step_decisions(logits, s, k)
        srv = torch.zeros_like(accepted)
        toks = canvas[0].clone()
        for pos, tok in step:
            srv[pos] = True
            toks[pos] = tok
        diff = srv != accepted
        mem_gap = torch.where(diff, (margin - s.entropy_bound).abs(), torch.zeros_like(margin))
        gaps += mem_gap.tolist()
        kinds["membership"] += int(diff.sum())
        for pos, tok in step:
            tg = float(drawn[pos, draw_tok[pos]] - drawn[pos, tok])
            gaps.append(max(tg, 0.0))
            if tg > 0:
                kinds["token"] += 1
                if first is None:
                    first = {"step": k, "kind": "token", "position": pos, "gap": tg}
        if bool(diff.any()) and first is None:
            first = {"step": k, "kind": "membership", "positions": torch.nonzero(diff).flatten().tolist()[:8]}
        argmax_canvas = scaled.argmax(dim=-1)
        stable = s.stability_threshold == 0 or (prev_argmax is not None and bool((prev_argmax == argmax_canvas).all()))
        mean_h = float(entropy.mean())
        should_stop = stable and mean_h < s.confidence_threshold
        did_stop = k == len(steps) - 1
        if should_stop != did_stop and not (did_stop and k == s.max_steps - 1):
            g = abs(math.log(max(mean_h, 1e-30) / s.confidence_threshold)) if stable else math.inf
            gaps.append(g)
            kinds["stop"] += 1
            if first is None:
                first = {"step": k, "kind": "stop", "should_stop": should_stop, "mean_entropy": mean_h}
        else:
            gaps.append(0.0)
        prev_argmax = argmax_canvas
        noise = noise_tokens(s, k, device=device)
        canvas = torch.where(srv, toks, noise).unsqueeze(0)
        sc = scaled.to(model.model.decoder.embed_tokens.weight.dtype).unsqueeze(0)
    assert scaled is not None
    best = scaled.max(dim=-1).values
    for pos, tok in enumerate(served):
        og = float(best[pos] - scaled[pos, tok])
        gaps.append(max(og, 0.0))
        if og > 0:
            kinds["output"] += 1
            if first is None:
                first = {"kind": "output", "position": pos, "gap": og}
    return ReplayResult(gaps=gaps, kinds=kinds, steps=len(steps), first_flip=first)


__all__ = ["ENTROPY_BOUND", "EntropyBoundSchedule", "LOW_CONFIDENCE", "LowConfidenceSchedule", "ReplayResult",
           "RunResult", "check_entropy_bound", "check_low_confidence", "first_stop", "gumbel", "hash32",
           "load_model", "noise_tokens", "replay_entropy_bound", "replay_low_confidence", "run_entropy_bound",
           "run_low_confidence", "schedule_from_dict"]
