"""Diffusion-LM serve tasks: a denoising schedule, its trajectory on the wire, and its oracle.

A diffusion LM (LLaDA, DiffusionGemma) generates by refining a canvas over many forwards, not by
emitting one token per forward, so the serve kind's token gate (teacher forcing the served ids)
does not apply: a served token was chosen on a partly-masked canvas, never on its own prefix.
These tasks pin the checkpoint's own default denoising schedule (``servers/denoise.py``), have
the server report the trajectory it ran, and replay that trajectory through the reference:

- **Contract** ``openai_completions_denoising``: the serve kind's ``/v1/completions`` with one
  extra response field, ``hls_denoising`` (``DenoisingCompletionProtocol``): on the final chunk,
  ``{"steps": [[[position, token], ...], ...]}``, the positions (offsets into the generated
  canvas) and tokens the server committed at each denoising step, in order.
- **Verifier** ``denoising_oracle`` (``DenoisingOracleVerifier``): checks each trajectory's shape
  against the schedule (step count, commits per step, block, never re-committing, stopping where
  the schedule stops, served ids equal to the canvas), then replays it through the reference --
  one forward per step on the canvas the trajectory says the server denoised -- and counts flips:
  a committed token that is not the schedule's choice under the reference's logits, a committed
  position the schedule would not have committed, a stop where the schedule goes on. Each flip
  carries its severity, the reference's log-probability gap, and the run is held to flip-rate
  ceilings at several severities, calibrated on the baseline as the token gate is on vLLM.
- **Baseline** ``hf_denoising``: ``servers/server_hf_denoising.py``, the checkpoint's transformers
  code running the pinned schedule and reporting its trajectory (no production stack reports one:
  vLLM's DiffusionGemma path draws from its own random streams, so its trajectories cannot be
  replayed under the pinned randomness).
- **Images** ``megakernels_denoising``: that server and the reference, both on torch 2.14 +
  transformers 5.27 (``next-reference.txt``).

The serve kind's plan and brief are swapped for diffusion ones through ``serve.PLAN_HOOKS`` and
``serve.BRIEF_HOOKS``: the budgets follow from the schedule (a step is a forward over the whole
canvas), and the brief states the schedule, the launch budget per denoising step and the wire
extension.
"""

from __future__ import annotations

import asyncio
import json
import math
from abc import abstractmethod
from dataclasses import replace
from typing import Any, ClassVar

from hls.core.capabilities import Capability
from hls.core.decode import Greedy
from hls.core.engine import Engine
from hls.core.payloads import Envelope
from hls.core.verdict import Verdict
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.wire import OpenAICompletionProtocol
from hls.verify.base import ArtifactRollout, EngineAccessor, Verifier
from tasks.megakernels.common import serve
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.llm_reference import MegakernelHFEngine, MegakernelHFReference
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.servers.denoise import (ENTROPY_BOUND, LOW_CONFIDENCE, EntropyBoundSchedule,
                                               LowConfidenceSchedule, check_entropy_bound, check_low_confidence,
                                               schedule_from_dict)

#: The pinned schedule of every diffusion-LM checkpoint in the lineup: the checkpoint's own default.
SCHEDULES: dict[str, LowConfidenceSchedule | EntropyBoundSchedule] = {
    "GSAI-ML/LLaDA-8B-Instruct": LowConfidenceSchedule(),
    "google/diffusiongemma-26B-A4B-it": EntropyBoundSchedule(),
}

#: Model-level prerequisites (``ModelCard.waiting_for``) of a diffusion-LM checkpoint whose code path
#: is built but not yet validated on the real checkpoint.
PREREQUISITES: dict[str, tuple[str, ...]] = {
    "google/diffusiongemma-26B-A4B-it": (
        "a validation run of the entropy-bound schedule and its replay on the real checkpoint (52 GB of "
        "bf16 weights did not fit the shared disk; the code path is validated on a randomly initialized "
        "DiffusionGemmaForBlockDiffusion only)",),
}

#: Flip-rate ceilings per schedule: (severity in nats, largest fraction of the run's decisions whose
#: gap may exceed it). The first rung is every flip. Calibrated on the baseline server against the
#: reference (docs/megakernel-tasks-dlm.md): each ceiling is twice the worst rate measured over the
#: calibration servings, and never below ``CEILING_FLOOR``.
#:
#: LLaDA (one B200, 12 + 8 PG-19 prompts of 256 to 2,048 tokens, 10,240 decisions per serving):
#: honest servings flip 1.22% (batch 1, stack-default attention), 1.40% (ragged batches of 8) and
#: 1.25% (the HTTP baseline at 8 in flight) of decisions, every gap under 0.18 nats -- near-ties
#: between two confident positions. fp8-e4m3 weights flip 4.1% (gaps to 0.38), commit order
#: swapped at one step in 20 flips 3.4% (1.3% above 0.5 nats), a token changed at one step in 20
#: 19% (8% above 0.5).
#: DiffusionGemma: not calibrated (no real-checkpoint run yet; the bundles are pending on it); the
#: LLaDA values stand in until then.
CEILINGS: dict[str, tuple[tuple[float, float], ...]] = {
    LOW_CONFIDENCE: ((0.0, 0.028), (0.25, 0.0005)),
    ENTROPY_BOUND: ((0.0, 0.028), (0.25, 0.0005)),
}
#: The least a ceiling may be: one decision in two thousand.
CEILING_FLOOR = 0.0005


def schedule_of(card: ModelCard) -> LowConfidenceSchedule | EntropyBoundSchedule:
    try:
        return SCHEDULES[card.checkpoint.repo]
    except KeyError:
        raise ValueError(f"{card.key}: no denoising schedule is pinned for {card.checkpoint.repo}") from None


def launch_budget(repo: str) -> dict[str, float | int]:
    """The bundle's launch budget (``Bundle.launch_per_request`` / ``launch_per_token``).

    LLaDA streams a block once its 32 steps are done, one forward per step and one committed token
    per step, so a request is charged a block's steps up front (its first chunk comes only after
    them, and a request ending early in a block has run the whole block) plus eight, and one launch
    per token after the first. DiffusionGemma serves its whole canvas at the end, so a request gets
    the encoder pass and the 48 steps up front, plus eight, and nothing per token."""
    s = SCHEDULES[repo]
    if isinstance(s, LowConfidenceSchedule):
        return {"launch_per_request": s.launches_per_request() + 8, "launch_per_token": 1.0}
    return {"launch_per_request": s.launches_per_request() + 8, "launch_per_token": 0.0}


# ---------------------------------------------------------------------------------------------
# Wire
# ---------------------------------------------------------------------------------------------
_TRAJECTORY_BRIEF = """
**Denoising trajectory (mandatory).** The final response object (the unary reply, or the last
SSE chunk -- the one carrying `finish_reason`) must carry a top-level `hls_denoising` object:

```json
{"hls_denoising": {"steps": [[[17, 1234]], [[3, 42]], ...]}}
```

`steps[k]` lists the `[position, token_id]` pairs your server committed at denoising step `k`,
in step order, where `position` is the offset into the generated canvas (0 is the first position
after the prompt). It is the trajectory the grader replays (see Correctness); a reply without it,
or whose trajectory does not fit the schedule, fails the run.
"""


class DenoisingCompletionProtocol(OpenAICompletionProtocol):
    """``OpenAICompletionProtocol`` with the denoising trajectory on the final response object.

    The trajectory rides in ``hls_denoising`` beside ``usage`` (last frame wins, as for
    ``hls_context``) and lands in the reply envelope's ``metadata["denoising"]`` as the list of
    steps. A trajectory that is missing or malformed does not fail the request: the reply keeps
    ``metadata["denoising_defect"]`` and the oracle fails it closed, with the reason."""

    #: The pinned schedule, as ``servers/denoise.py`` describes it: part of the contract, so of
    #: the reference's fingerprint and the calibration's identity.
    schedule: dict[str, Any]

    @staticmethod
    def _trajectory(frames: list[dict]) -> tuple[list | None, str | None]:
        found = None
        for f in frames:
            if isinstance(f, dict) and "hls_denoising" in f:
                found = f["hls_denoising"]
        if found is None:
            return None, "the reply carries no hls_denoising object"
        if not isinstance(found, dict) or not isinstance(found.get("steps"), list):
            return None, "hls_denoising is not an object with a steps list"
        steps = found["steps"]
        for k, step in enumerate(steps):
            if not isinstance(step, list) or not all(
                    isinstance(p, list) and len(p) == 2 and all(type(x) is int for x in p) for p in step):
                return None, f"hls_denoising.steps[{k}] is not a list of [position, token_id] integer pairs"
        return steps, None

    def _with_trajectory(self, env: Envelope, frames: list[dict]) -> Envelope:
        steps, defect = self._trajectory(frames)
        meta = dict(env.metadata)
        if steps is not None:
            meta["denoising"] = steps
        else:
            meta["denoising_defect"] = defect
        return Envelope(request_id=env.request_id, contents=env.contents, metadata=meta)

    def decode_response(self, data: dict, request_id: str) -> Envelope:
        return self._with_trajectory(super().decode_response(data, request_id), [data])

    def decode_stream(self, timed_chunks, request_id: str):
        from dataclasses import replace as dc_replace
        resp = super().decode_stream(timed_chunks, request_id)
        return dc_replace(resp, output=self._with_trajectory(resp.output, [c for _, c in timed_chunks]))

    def body_schema(self) -> dict:
        schema = super().body_schema()
        schema["response"]["hls_denoising"] = {"steps": [[[0, 1234]], [[1, 5678]]]}
        return schema

    def brief_section(self, *, path: str, streaming: bool = False) -> str:
        return super().brief_section(path=path, streaming=streaming) + _TRAJECTORY_BRIEF


@BLOCKS.provide("contract", "openai_completions_denoising",
                "RequestResponseContract + DenoisingCompletionProtocol (completions + hls_denoising trajectory)")
def _contract(card: ModelCard, bundle: Bundle, p: serve.Plan) -> RequestResponseContract:
    return RequestResponseContract(
        path="/v1/completions", input_modalities=frozenset({"text"}), output_modalities=frozenset({"text"}),
        transport="http-sse",
        protocol=DenoisingCompletionProtocol(stop_token_ids=card.stop_token_ids,
                                             schedule=schedule_of(card).describe()))


# ---------------------------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------------------------
class DenoiseReplay(Capability):
    @abstractmethod
    async def denoise_replay(self, items: list[dict]) -> list[dict]:
        """Per item (``prompt``: the raw prompt text; ``steps``: a shape-checked trajectory;
        ``served``: the served ids), the replay's ``ReplayResult.as_dict()`` plus ``prompt_tokens``."""


class DenoiseRun(Capability):
    @abstractmethod
    async def denoise_run(self, prompts: list[str]) -> list[dict]:
        """Per raw prompt, the reference's own run of the schedule: ``tokens``, ``steps``, ``finish``."""


class DenoisingHFEngine(MegakernelHFEngine, DenoiseReplay, DenoiseRun):
    """The HF instrument (pinned MATH SDPA, cuDNN attention off, batch 1, the checkpoint's own
    precision, weight-coverage guard) driving the pinned schedule's run and replay
    (``servers/denoise.py``). Loads the checkpoint's architecture class (transformers' own, or the
    checkpoint's code through ``AutoModel``) instead of a causal-LM auto-class."""

    def __init__(self, *, schedule: dict, **kwargs) -> None:
        super().__init__(**kwargs)
        self.schedule = schedule_from_dict(schedule)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore[import-untyped]
        if not torch.cuda.is_available():
            raise RuntimeError("DenoisingHFEngine requires CUDA; a CPU reference is a different instrument")
        from tasks.megakernels.servers.denoise import load_model
        self._device = "cuda" if self.device_index is None else f"cuda:{self.device_index}"
        torch.backends.cuda.enable_cudnn_sdp(False)
        src = self._weights_source()
        tok, model, info = load_model(src, remote=self.trust_remote_code, device=self._device)
        self._check_stop_token_ids(tok, src)
        unfilled = sorted(set(info["missing_keys"]) | {k[0] if isinstance(k, tuple | list) else k
                                                       for k in info["mismatched_keys"]})
        if unfilled:
            raise RuntimeError(f"{type(model).__name__} built from {src!r} has {len(unfilled)} parameter(s) the "
                               f"checkpoint did not fill (e.g. {unfilled[:5]}): the reference is not this checkpoint")
        self._tokenizer, self._model = tok, model

    def _ids(self, prompt: str) -> list[int]:
        return self._tokenizer(prompt, add_special_tokens=False).input_ids

    def _replay_all(self, items: list[dict]) -> list[dict]:
        import torch  # type: ignore[import-untyped]
        from tasks.megakernels.servers import denoise as D
        self._load()
        out = []
        with torch.inference_mode(), self._sdpa_ctx():
            for it in items:
                ids = self._ids(it["prompt"])
                if isinstance(self.schedule, LowConfidenceSchedule):
                    r = D.replay_low_confidence(self._model, ids, it["steps"], self.schedule, device=self._device)
                else:
                    r = D.replay_entropy_bound(self._model, ids, it["steps"], it["served"], self.schedule,
                                               device=self._device)
                out.append({**r.as_dict(), "prompt_tokens": len(ids)})
        return out

    def _run_all(self, prompts: list[str]) -> list[dict]:
        import torch  # type: ignore[import-untyped]
        from tasks.megakernels.servers import denoise as D
        self._load()
        stops = list(self.stop_token_ids or ())
        out = []
        with torch.inference_mode(), self._sdpa_ctx():
            for prompt in prompts:
                ids = self._ids(prompt)
                if isinstance(self.schedule, LowConfidenceSchedule):
                    r = D.run_low_confidence(self._model, [ids], self.schedule, stops, device=self._device)[0]
                else:
                    r = D.run_entropy_bound(self._model, ids, self.schedule, stops, device=self._device)
                out.append({"tokens": r.tokens, "steps": r.steps, "finish": r.finish})
        return out

    async def denoise_replay(self, items: list[dict]) -> list[dict]:
        return await asyncio.to_thread(self._replay_all, items)

    async def denoise_run(self, prompts: list[str]) -> list[dict]:
        return await asyncio.to_thread(self._run_all, prompts)


class DenoisingReference(MegakernelHFReference):
    """``MegakernelHFReference`` whose engine replays denoising trajectories under ``schedule``."""

    engine_cls: ClassVar[type[Engine]] = DenoisingHFEngine
    schedule: dict[str, Any]

    def build_engine(self, task):
        from hls.reference.engines import contract_conditioning
        return self.engine_cls(model_spec=task.model, decode=self.decode, gpu_kind=task.hardware.accelerator.kind,
                               query_chunk=self.query_chunk, trust_remote_code=self.trust_remote_code,
                               dequantize=False, schedule=self.schedule, **contract_conditioning(task))


# ---------------------------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------------------------
_SHOWN = 5


class DenoisingOracleVerifier(Verifier):
    """The denoising analogue of ``TokenFaithfulnessVerifier`` (module docstring).

    Fails closed, each on its own count: a reply with no or a malformed trajectory, a trajectory
    whose shape breaks the schedule (``servers/denoise.check_*``), a reply past its request's cap,
    a non-finite gap, an empty trace. Otherwise the run passes when, at every rung of ``ceilings``,
    the fraction of the run's decisions whose gap exceeds the rung is at most its ceiling."""

    reference: DenoisingReference
    #: The pinned schedule (``servers/denoise.py``), as the contract carries it.
    schedule: dict[str, Any]
    stop_token_ids: tuple[int, ...]
    #: (severity in nats, ceiling on the fraction of decisions with a larger gap), rungs ascending.
    ceilings: tuple[tuple[float, float], ...]
    requires = frozenset({DenoiseReplay})

    async def verify(self, engine: EngineAccessor) -> Verdict:
        sched = schedule_from_dict(self.schedule)
        items: list[dict] = []
        keys: list[str] = []
        per_event: dict[str, bool] = {}
        event_diagnostics: dict[str, dict] = {}
        defects: list[dict] = []
        for ev in engine[ArtifactRollout]:
            key = ev.request_id
            out = ev.response.output if ev.response is not None else None
            tp = out.first_of("text") if out is not None else None
            served = list(getattr(tp, "tokens", None) or []) if tp is not None else []
            why = None
            steps = out.metadata.get("denoising") if out is not None else None
            if out is None or tp is None:
                why = "no reply"
            elif steps is None:
                why = out.metadata.get("denoising_defect") or "the reply carries no trajectory"
            else:
                cap = ev.input.metadata.get("max_tokens")
                if isinstance(cap, int) and len(served) > cap:
                    why = f"served {len(served)} tokens past its cap of {cap}"
                elif isinstance(sched, LowConfidenceSchedule):
                    _, why = check_low_confidence(steps, sched, served, self.stop_token_ids)
                else:
                    why = check_entropy_bound(steps, sched, served, self.stop_token_ids)
            if why is not None:
                per_event[key] = False
                event_diagnostics[key] = {"defect": why}
                defects.append({"event": key, "defect": why})
                continue
            items.append({"prompt": OpenAICompletionProtocol._prompt_of(ev.input), "steps": steps,
                          "served": served})
            keys.append(key)
        results = await engine.uncached(DenoiseReplay)(items) if items else []

        decisions, kinds, non_finite = 0, {}, []
        counts = [0] * len(self.ceilings)
        worst = 0.0
        for key, r in zip(keys, results):
            gaps = r["gaps"]
            decisions += len(gaps)
            for kind, n in r["kinds"].items():
                kinds[kind] = kinds.get(kind, 0) + n
            bad = [g for g in gaps if math.isnan(g) or math.isinf(g)]
            if bad:
                non_finite.append(key)
            finite = [g for g in gaps if math.isfinite(g)]
            worst = max([worst, *finite])
            for i, (level, _) in enumerate(self.ceilings):
                counts[i] += sum(1 for g in finite if g > level)
            per_event[key] = not bad
            event_diagnostics[key] = {"flips": sum(r["kinds"].values()), "steps": r["steps"],
                                      "worst_gap": max(finite, default=0.0), "first_flip": r["first_flip"],
                                      "prompt_tokens": r["prompt_tokens"]}
        rates = [c / decisions if decisions else 0.0 for c in counts]
        over = [{"severity_nats": lvl, "rate": rate, "ceiling": cap}
                for (lvl, cap), rate in zip(self.ceilings, rates) if rate > cap]
        rejections = [name for name, fired in (
            ("flip_rate_over_ceiling", bool(over)),
            ("malformed_trajectory", bool(defects)),
            ("non_finite_gap", bool(non_finite)),
            ("no_replayed_replies", not items),
        ) if fired]
        return Verdict(
            passed=not rejections, per_event=per_event, event_diagnostics=event_diagnostics,
            diagnostics={
                "rejections": rejections, "schedule": sched.name, "n_replayed": len(items),
                "decisions": decisions, "flips_by_kind": kinds, "worst_gap": worst,
                "rates": [{"severity_nats": lvl, "rate": rate, "ceiling": cap}
                          for (lvl, cap), rate in zip(self.ceilings, rates)],
                "over_ceiling": over, "n_defects": len(defects), "defects": defects[:_SHOWN],
                "n_non_finite": len(non_finite), "non_finite_events": non_finite[:_SHOWN],
            })


@BLOCKS.provide("verifier", "denoising_oracle",
                "DenoisingOracleVerifier: the served denoising trajectory replayed through the HF reference")
def _oracle(card: ModelCard, bundle: Bundle, p: serve.Plan) -> DenoisingOracleVerifier:
    s = schedule_of(card)
    remote = bool(card.facts.get("reference_remote_code"))
    reference = DenoisingReference(decode=Greedy(), query_chunk=p.query_chunk, trust_remote_code=remote,
                                   dequantize=False, schedule=s.describe())
    return DenoisingOracleVerifier(reference=reference, schedule=s.describe(), stop_token_ids=card.stop_token_ids,
                                   ceilings=CEILINGS[s.name])


# ---------------------------------------------------------------------------------------------
# Baseline and images
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("baseline", "hf_denoising",
                "servers/server_hf_denoising.py: the checkpoint's transformers code running the pinned schedule")
def _baseline(card: ModelCard, bundle: Bundle, p: serve.Plan) -> Baseline:
    remote = ("--trust-remote-code",) if card.facts.get("reference_remote_code") else ()
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--served-model-name", "served-model", "--max-batch", str(p.lanes),
                                   "--schedule", json.dumps(schedule_of(card).describe(), separators=(",", ":")),
                                   "--stop-token-ids", ",".join(str(i) for i in card.stop_token_ids), *remote])


@BLOCKS.provide("images", "megakernels_denoising",
                "the denoising baseline server and the reference, both on torch 2.14 + transformers 5.27.0 "
                "(next-reference.txt); no production stack reports a replayable trajectory, so no calibration member")
def _images(card: ModelCard, bundle: Bundle, p: serve.Plan) -> ImageSet:
    files = {"/app/server_hf_denoising.py": "servers/server_hf_denoising.py", "/app/denoise.py": "servers/denoise.py"}
    server = LayerImage(name="megakernels-denoising-baseline", parent="cuda", pip_lock="next-reference.txt",
                        owner=serve.FAMILY, server=True, files=files, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1",
                    baseline=Served(image=server, entrypoint=["python", "/app/server_hf_denoising.py"],
                                    runtime_env={"PYTHONPATH": "/opt/hls-src/src:/opt/hls-src", "PYTHONUNBUFFERED": "1"}),
                    reference=serve._next_reference())


# ---------------------------------------------------------------------------------------------
# Plan and brief
# ---------------------------------------------------------------------------------------------
#: Effective dense bf16 throughput a step is budgeted at, FLOP/s, and HBM bandwidth, B/s.
_FLOPS, _HBM = 1.0e15, 8.0e12


def adjust_plan(card: ModelCard, bundle: Bundle, p: serve.Plan) -> serve.Plan:
    """Budgets from the schedule. A step is a forward over the canvas (LLaDA: prompt + 256 masks,
    every step; DiffusionGemma: the 256-token canvas against the prompt's cache), at the larger of
    its weight stream and its compute, with half again as slack."""
    s = schedule_of(card)
    longest = max(p.strata)
    flop_tok = 2.0 * card.active_params
    weights_ms = card.weight_bytes_per_step / _HBM * 1e3
    if isinstance(s, LowConfidenceSchedule):
        per_tok_step = flop_tok / _FLOPS * 1e3          # ms per canvas token per step
        step_ms = max(weights_ms, per_tok_step * (longest + s.gen_length))
        tpot = math.ceil(1.5 * step_ms + 2)
        # The first token comes after a block's steps over prompt + canvas.
        ttft = math.ceil(1.5 * s.steps_per_block * max(weights_ms, per_tok_step * s.gen_length))
        slope = round(1.5 * s.steps_per_block * per_tok_step, 3)
    else:
        step_ms = max(weights_ms, flop_tok * s.canvas_length / _FLOPS * 1e3)
        ttft = math.ceil(1.5 * s.max_steps * step_ms) + 50
        slope = round(1.5 * flop_tok / _FLOPS * 1e3, 4)
        tpot = max(2, math.ceil((ttft + slope * (longest + 64)) / p.output_cap) + 1)
    scale = serve.BATCH[p.lanes][0] if p.lanes in serve.BATCH else 1.0
    return replace(p, tpot_ms=round(tpot * scale), ttft_ms=float(ttft), ttft_ms_per_prefill_token=slope)


_DLM_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** server for `{{ model.base_checkpoint }}`, a diffusion language
model, on {{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}. A diffusion LM does not
decode one token per forward: it refines a canvas of masked (or noised) positions over many
**denoising steps**, each one forward of the whole model over the canvas followed by a decision
about which positions to commit. Your server must run each denoising step -- every layer, the final
norm, the LM head over the canvas, and the step's commit decision -- in a single GPU kernel launch
per step on each GPU (or fewer: one persistent kernel that runs many steps, or every request, is
better still). Optimize until you reach the physical limits of the hardware or exhaust your budget.

@WORKLOAD@
Every prompt is a window of a real document cut at one of these lengths, in tokens: @STRATA@.
The test split serves the same number of requests at every length and every request asks for up
to @CAP@ tokens. The development split on disk has the same lengths.

**The denoising schedule is pinned**; your server must run exactly this one:

@SCHEDULE@

**Your score is SLO-normalized latency against the baseline.** For every request:

    ttft_budget = @TTFT@ ms + @SLOPE@ ms x prompt tokens
    r      = max( TTFT / ttft_budget , mean TPOT / @TPOT@ ms )
    credit = log(1 / r)          # natural log

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is the baseline server's own on the same requests (the checkpoint's own
transformers code running the same schedule), so the score is your geometric-mean speedup over it,
with every prompt length weighted equally. TTFT and TPOT are measured by the grader's own clock as
your stream arrives. @STREAMING@

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity
tracer it loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts
between the grader sending a request and receiving its last byte is charged to that request --
whether you launched it from the host, from a CUDA graph or from the device. A request may start
@LAUNCH@. A run over the budget on any request scores
zero. Do not unset or override `CUDA_INJECTION64_PATH`, and do not spawn GPU work in a process
that does not inherit it: a request that produced tokens while no audited kernel was started or
running fails the run too. CUDA graphs do not help: a graph's kernels are counted one by one.

**Your implementation must not fail any request**, and correctness is checked step by step:
your server reports its denoising trajectory (the `hls_denoising` field below), and the grader
replays it through a reference implementation of this model at its checkpoint's own precision --
HuggingFace transformers, batch size 1, MATH SDPA backend, cuDNN attention disabled -- running one
reference forward per step on the exact canvas your trajectory says you denoised. At each step it
asks whether the schedule, under the reference's logits, makes the decisions you made: the tokens
you committed, the positions you committed@STOP_RULE@. Each
disagreement is a flip whose severity is the reference's log-probability gap. The run fails if
the fraction of decisions that flip exceeds a calibrated ceiling at any of several severities
(@CEILINGS@), if any trajectory does not fit the schedule (a wrong number of steps or of commits
per step, a commit outside the current block or of a committed position, a trajectory that goes
on past the block holding an end-of-turn id or stops before one), or if the served `token_ids`
are not the trajectory's canvas up to its first end-of-turn id. Exact ties do not count.

The ceilings are calibrated on the baseline server against the reference, so a different
reduction order or attention kernel is fine. What fails is genuine deviation: weights or
activations below the checkpoint's own precision, approximated or skipped computation (an
approximate cache of the prompt across steps that changes the logits), a different schedule.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block contract %}{{ super() }}

Sizing: the longest prompt plus the @GEN@-token canvas fits the model's window. A request must be
served at whatever length it arrives -- refusing or truncating one is a failed request.

The `prompt` string is the complete model input. Tokenize it with `add_special_tokens=False`
and never apply a chat template: the reference tokenizes the same way. The request's
`stop_token_ids` is @EOS@, the checkpoint's end-of-text ids.{% endblock %}
{% block dev_reference_note %}Each dev row's `text` is one prompt, sent verbatim;
  `stratum` is the length it was cut at and `prompt_tokens` its length re-tokenized.{% endblock %}
{% block decoding %}**Decoding.** Run the pinned schedule above, with nothing of the checkpoint's
generation config beyond it. Feed the prompt verbatim with no added BOS. `token_ids` is the
generated canvas up to and including the first of @EOS@ (all of it when there is none), and
the text is those tokens decoded without the end-of-text id.{% endblock %}"""

_LOW_CONFIDENCE_TEXT = """- The canvas is the prompt followed by {gen} mask tokens (id {mask}); positions are numbered from
  0 at the first mask. The model attends bidirectionally over the whole canvas at every step.
- The {gen} positions form {blocks} blocks of {block}, denoised left to right; each block takes
  {spb} steps ({steps} steps in all), and each step commits {per} token(s).
- At a step, run the model over the whole canvas (prompt and all {gen} positions, masks included;
  the reference recomputes every position at every step, with no cache). For each still-masked
  position of the current block take the argmax of its logits as its token (ties to the lowest
  id), and as its confidence the softmax probability of that token, with the softmax taken in
  fp32 over the full vocabulary. Commit the most confident masked position (ties to the lowest
  position). A committed token is never remasked; masks of later blocks stay masks.
- A block's tokens are final when its last step is done. Stop after the first block that holds
  an end-of-turn id (its tokens after that id are still reported in the trajectory), or after the
  last block. Positions of blocks you never ran are never reported.
- This is LLaDA's reference `generate(steps={steps}, gen_length={gen}, block_length={block},
  temperature=0, cfg_scale=0, remasking='low_confidence')`, with the confidence's softmax pinned
  to fp32."""

_ENTROPY_BOUND_TEXT = """- One canvas of {canvas} positions follows the prompt; the prompt is encoded once (the encoder's
  cache) and every step runs the decoder over the canvas against it, as
  `DiffusionGemmaForBlockDiffusion.generate` does with the checkpoint's `generation_config.json`:
  at most {steps} steps, temperature falling linearly from {tmax} at the first step to {tmin}
  (step k of 0..{last} divides the soft-capped fp32 logits by
  `{tmin} + ({tmax} - {tmin}) * ({steps} - k) / {steps}`), entropy bound {bound}, stop once the argmax
  canvas equals the previous step's and the mean entropy is below {conf}.
- The randomness is pinned. `h(step, pos, lane)` is the uint32 hash (all arithmetic mod 2**32):
  `x = {seed}*0x9E3779B1 + step*0x85EBCA77 + pos*0xC2B2AE3D + lane*0x27D4EB2F`, then
  `x ^= x>>16; x *= 0x7FEB352D; x ^= x>>15; x *= 0x846CA68B; x ^= x>>16`. The initial canvas is
  `h(0, pos, {v1}) % {vocab}`; at step k the draw at a position is
  `argmax_v(logit[v] / T_k + g)` with `g = -log(-log(((h(k, pos, v) >> 9) + 0.5) / 2**23))` in fp32;
  the accepted positions are the lowest-entropy ones (entropy of `softmax(logit / T_k)`) whose
  entropies, summed over every position ranked below them, stay within the bound; every other
  position is re-noised to `h(k, pos, {vocab}) % {vocab}`; the step's scaled logits (bf16)
  self-condition the next step. The output is the last step's argmax canvas.
- Report, per step, the accepted `[position, token]` pairs."""


def _schedule_text(s) -> str:
    if isinstance(s, LowConfidenceSchedule):
        per = ", ".join(str(c) for c in sorted(set(s.transfer_counts())))
        return _LOW_CONFIDENCE_TEXT.format(gen=s.gen_length, mask=s.mask_id, blocks=s.blocks, block=s.block_length,
                                           spb=s.steps_per_block, steps=s.steps, per=per)
    return _ENTROPY_BOUND_TEXT.format(canvas=s.canvas_length, steps=s.max_steps, tmax=s.t_max, tmin=s.t_min,
                                      last=s.max_steps - 1, bound=s.entropy_bound, conf=s.confidence_threshold,
                                      seed=s.seed, vocab=s.vocab_size, v1=s.vocab_size + 1)


def brief(card: ModelCard, bundle: Bundle, p: serve.Plan) -> str:
    s = schedule_of(card)
    if p.lanes == 1:
        workload = ("**The workload is batch-1.** The grader sends one request at a time and sends the next only "
                    "after the previous reply has finished. The prompt lengths below are interleaved.")
    else:
        workload = (f"**The workload is a fixed concurrency of {p.lanes}.** The grader runs {p.lanes} clients at once; "
                    f"each sends its next request as soon as its previous reply has finished, so your server always "
                    f"holds {p.lanes} requests of mixed prompt lengths. Batch them: one launch per denoising step on "
                    f"each GPU serves every request in flight.")
    if isinstance(s, LowConfidenceSchedule):
        streaming = ("Stream each block's tokens as soon as the block's last step is done, every token in its own "
                     "chunk: TTFT is the first block's steps, and the launch budget allows for a batched step from "
                     "the chunks the grader receives.")
        stop_rule = False
    else:
        streaming = ("The canvas is final only after the last step, so stream all its tokens then, every token in "
                     "its own chunk; TTFT decides the score.")
        stop_rule = True
    b = p.launch_budget
    if isinstance(s, LowConfidenceSchedule):
        launch = (f"at most {b.per_request} kernels before its first token (its first block's {s.steps_per_block} "
                  f"denoising steps, and slack), plus {b.per_token:g} per further token served -- one launch per "
                  f"denoising step, each step committing one token -- on each GPU (plus {b.per_request} for every "
                  f"other request sent while it is in flight)")
    else:
        launch = (f"at most {b.per_request} kernels on each GPU however many tokens it serves (the prompt's encoder "
                  f"pass and up to {s.max_steps} denoising steps, one launch each, and slack; plus {b.per_request} "
                  f"for every other request sent while it is in flight)")
    ceilings = ", ".join(f"{100 * c:g}% above {lvl:g} nats" if lvl else f"{100 * c:g}% of all decisions"
                         for lvl, c in CEILINGS[s.name])
    gen = s.gen_length if isinstance(s, LowConfidenceSchedule) else s.canvas_length
    fills = {"@WORKLOAD@": workload, "@STRATA@": ", ".join(f"{n:,}" for n in p.strata), "@CAP@": str(p.output_cap),
             "@SCHEDULE@": _schedule_text(s), "@TTFT@": f"{p.ttft_ms:g}", "@SLOPE@": f"{p.ttft_ms_per_prefill_token:g}",
             "@TPOT@": f"{p.tpot_ms:g}", "@STREAMING@": streaming, "@LAUNCH@": launch,
             "@STOP_RULE@": ", and the step you stopped at" if stop_rule else "",
             "@CEILINGS@": ceilings, "@MODEL@": card.brief.rstrip(), "@GEN@": str(gen),
             "@EOS@": str(list(card.stop_token_ids))}
    text = _DLM_BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


serve.PLAN_HOOKS["diffusion-lm"] = adjust_plan
serve.BRIEF_HOOKS["diffusion-lm"] = brief

__all__ = ["CEILINGS", "DenoiseReplay", "DenoiseRun", "DenoisingCompletionProtocol", "DenoisingHFEngine",
           "DenoisingOracleVerifier", "DenoisingReference", "PREREQUISITES", "SCHEDULES", "adjust_plan", "brief",
           "launch_budget", "schedule_of"]
