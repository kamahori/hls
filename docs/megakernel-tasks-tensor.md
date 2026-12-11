# Megakernel tasks: the tensor-step contract (workstream `tensor`)

About 530 bundles name `contract tensor_step`: the per-layer LLM bundles (`layer`), and the
non-LLM kinds (codecs, other audio, image and video generation, science and biology, robotics,
vision encoders, time series, the ASR decoder-step configs). This workstream built the contract in
HLS core, the generic megakernel pieces on it, and the first two kinds: audio codecs end to end and
the MoE block of a frontier layer.

## The contract (`src/hls/tensor/`, `src/hls/core/payloads.py`)

A tensor-step task serves one *unit of work* of a model per call: a function of named input tensors
(and, for a stateful unit, of what earlier calls of its session left behind) to named output
tensors. Weights load once from the mounted snapshot; state stays in the server, keyed by session.

**Wire** (`TensorStepProtocol`, `POST /v1/tensor_step`, JSON both ways):

```
request  {"session": "<id>", "step": 3, "op": "forward", "reset": false,
          "params": {"<name>": <scalar>},
          "inputs": {"<name>": {"dtype": "bfloat16", "shape": [8, 4096], "data": "<base64>"}}}
response {"outputs": {"<name>": {"dtype": "...", "shape": [...], "data": "<base64>"}}}
```

`data` is base64 of the elements' little-endian bytes in C order; bfloat16 and float8 travel as
their bits. `session` names a stream whose state the server keeps; `step` counts the session's
calls; `reset` is true on its first. `op` selects what a multi-op unit does (`encode` / `decode`,
`prefill` / `decode`); `params` carries per-call scalars (a timestep, a seed). The readiness probe
is `op: "probe"` with no inputs, answered `{"outputs": {}}`. The protocol checks each reply: every
declared output present, at its declared dtype, with a byte count matching its shape (without
decoding; the verifier does that after the drive). JSON was chosen over a binary body so the
existing HTTP client, readiness gate, reply-bytes gate and trace need no change.

- `TensorsPayload` / `WireTensor` (modality `tensors`) are registered in `hls.core.payloads`, so a
  trace holding them loads anywhere.
- `hls.tensor.codec`: numpy-only conversion (`encode`, `decode`, `to_float`, `read_safetensors`,
  which reads bfloat16 safetensors without torch). The harness side never imports torch.
- `hls.tensor.compare`: `Tolerance` (relative L2 over the tensor; per-row relative error and the
  fraction of rows allowed past it; element mismatch rate under `atol`/`rtol`, exact for integer
  outputs) and `calibrate`, which sets a tolerance from `(other, reference)` pairs of two
  implementations: each bar is the worst disagreement times a margin (4), floored.
- `hls.tensor.verify.TensorToleranceVerifier`: hands the reference engine every call's inputs (all
  of them, failed calls included, so a stateful oracle replays each session as the server saw it)
  and compares each answered call's outputs. `TensorMetric` is a `RolloutMetric` over output
  tensors (a dotted-path function) for a `ReferenceRelativeVerifier`, which is what a domain's
  `metric_vs_reference` block should build.
- `hls.tensor.slo.CallLatencySLO`: `r = latency / budget(op)` per call; ops in `unscored_ops` (a
  session's setup) are folded into the next call's unit and not priced. With `SloLatencyScorer` the
  score is the geometric-mean per-call speedup over the baseline.

## The megakernel side (`tasks/megakernels/common/tensor_step.py`)

A domain module describes each bundle as a `Unit`: the implementation (`servers/<module>:<Class>`),
its kwargs, the protocol (inputs, outputs, ops, state), the brief paragraph, per-op budgets, calls
per split, wire sizes and the key of its calibrated tolerance. It registers `UNITS[kind]`,
`SUPPORT[kind]` (what a bundle still waits for, or None) and its dataset / baseline / image blocks.
`tensor_step.py` builds the rest:

| Block | What it builds |
|---|---|
| contract `tensor_step` | `RequestResponseContract` + the unit's `TensorStepProtocol` |
| verifier `tensor_tolerance` | `TensorToleranceVerifier` against `TensorStepReference` with the unit's tolerances from `common/tolerances.json` |
| scorer `call_latency` | `SloLatencyScorer` over the tenant's `CallLatencySLO` |

`TensorCallsDataset` is the dataset base: a row is a session of calls
(`{"session", "calls": [{"op", "params", "inputs"}]}`); a lane serves its rows' calls serially,
each call carrying its own session id and step, so a stateful unit keeps one state per session.
`TensorStepReference` / `TensorStepEngine` run the unit's `reference` variant in the verify role
(sessions replayed in step order). The brief template states the unit, the tensors, the state, the
per-op budgets, the launch budget (one kernel per call: `launch_per_request=1`, `per_token=0`) and
every output's tolerance.

**Units** (`tasks/megakernels/servers/tensor_wire.py`): a class `Unit(weights_dir, variant=...,
device=..., **kwargs)` called with a `Call(session, step, op, reset, inputs, params)` returning a
dict of torch tensors. Variants: `reference` (float32, TF32 off: the oracle), `native` (the second
implementation the tolerance is calibrated from), `baseline` (what the baseline server runs) and
`control` (deliberately unfaithful; the calibration checks the tolerance rejects it). The same
class runs in the oracle, in the baseline server (`servers/server_tensor_step.py`, generic: any
unit, `--unit module:Class --kwargs JSON`), and in the calibration and capture scripts.

**Readiness.** The generator asks `tensor_step.pending(card, bundle)` for every tensor-step bundle
whose blocks are available: the kind's `SUPPORT` check, then a calibrated tolerance for the unit.
A bundle with no calibration entry stays pending, with the command that calibrates it.

**Calibration** (`scripts/megakernel_tensor/calibrate.py`): `rows` builds calls the way
provisioning does (the bundle's own dataset block) or from a capture; `run` (on a GPU) runs
reference, native, baseline and control, sets each output's tolerance from native vs reference,
and marks the result valid only if the baseline passes on every call and the control fails;
`write` merges valid results into `common/tolerances.json` with what was observed.
`scripts/megakernel_tensor/smoke.py` drives a bundle end to end by hand: the baseline server, HLS's
`HTTPArtifactClient`, the bundle's verifiers with the real reference engine, and its scorer.

## Kind `codec` (`common/codec.py`, `servers/unit_codec.py`)

Configs `enc_a<sec>_b<B>` and `dec_a<sec>_b<B>`: one call encodes B clips to codes, or decodes B
clips' codes to waveforms. Supported: the five codecs transformers 5.17 implements (`CODECS`): DAC
44 kHz (9 codebooks), EnCodec 24 kHz at 6 kbps (8 codebooks), Mimi (32 codebooks), X-Codec 2 (one
FSQ codebook of 65,536; its feature extractor is part of the unit) and the VibeVoice acoustic
tokenizer (continuous latents, posterior mean, `sample=False`).

- Dataset `codec_clips` (`CodecCallsDataset`): encode calls carry real speech (LibriSpeech test
  sets at `tasks/multimodal_asr`'s commit, one stream cut into windows of exactly the clip
  length, resampled to the codec's rate); decode calls carry codes drawn uniformly from the
  codebooks (VibeVoice: standard-normal latents) by a seeded generator. Provisioning is torch-free,
  so it cannot encode speech; a decoder's work does not depend on which codes it gets.
- Oracle: the transformers model in float32, TF32 off. Second implementation: the same with TF32
  and cuDNN autotuning. Baseline `tensor_server`: the model compiled with `torch.compile` behind the
  generic server. Control: the model in bfloat16.
- Images `tensor_media`: the family's media-reference lock (torch 2.11, transformers 5.17,
  fastapi, uvicorn) for the oracle and the baseline server, the server files copied into `/app`.
  No new lock.

## Kind `layer` (`common/layer.py`, `servers/unit_moe.py`)

What is built is the MoE block (`moe_t256`, `moe_t4096`): layer `k`'s `model.layers[k].mlp` --
router, routed experts, shared experts -- on T tokens (`hidden` bf16 `[T, H]` in, `out` bf16
`[T, H]` out, before the residual add). The weights are read through the safetensors index: a stub
directory links only the shards holding the embedding and layers `0..k`, and the checkpoint's own
transformers class is built for a config cut to `k + 1` layers, so a 600 GB checkpoint costs one
layer. Validated on `dots_llm1` (rednote-hilab/dots.llm1.inst, layer 1: 128 experts top-6, 2 shared).

- **Inputs: a capture, published.** `scripts/megakernel_tensor/capture_layer.py` runs the model cut
  to its first `k + 1` layers on 256 PG-19 windows of 2,048 tokens and records what enters the
  block (exact: a causal LM's layer `k` sees only layers `0..k-1`). A `t256` call is 256 tokens at
  random positions of 256 distinct windows (a decode batch); a `t4096` call is two whole windows (a
  prefill chunk). Provisioning cannot run the model (no torch, no GPU in the provision role), so the
  capture must be published as a hub dataset at a pinned commit, named in `layer.CAPTURES`;
  `CapturedLayerDataset` reads it. **This is the one step left for the dots bundles**: the capture
  file is at `/scratch/keisuke/hf-tensor/calib/dots-capture.safetensors` (570 MB: `hidden_t256`
  [48, 256, 4096], `hidden_t4096` [14, 4096, 4096], metadata with the windows' books and offsets).
- Oracle: the block in float32. Second implementation: bf16 with transformers' `grouped_mm`
  experts. Baseline `vllm_layer`: the module's router and shared experts with vLLM 0.28's
  `fused_experts` for the routed experts, the block captured in a CUDA graph per token count
  (images `layer_torch`: the baseline on the media-baseline lock with vLLM 0.28, the oracle on
  media-reference). Control: each token's last routed expert dropped.

## Validation

All on one B200 through Slurm, in the media-reference / media-baseline venvs
(`/scratch/keisuke/venvs/hlsmk-media-*`, the family's locks), results in
`/scratch/keisuke/hf-tensor/calib/result-*.json` and `common/tolerances.json`:

Each row: native (second implementation) vs reference, the tolerance set from it (margin 4 for
floats, 2 for code mismatch rates), and the worst of the baseline and the control against it (12
calls unless noted; the baseline passed every call and the control failed every call in all of them).

| Unit (config calibrated on) | native vs reference | tolerance | baseline | control |
|---|---|---|---|---|
| `dac_44k/encode` (enc_a10s_b1) | 5.7% codes differ | <= 11.4% | 5.7% | 76-81% |
| `dac_44k/decode` | rel L2 3.0e-4 | 1.19e-3 | 3.0e-4 | 4.8e-3 |
| `encodec_24k/encode` | 1.4% codes | <= 2.9% | 1.4% | fails |
| `encodec_24k/decode` | rel L2 1.2e-3 | 4.9e-3 | 1.2e-3 | 1.7e-2 |
| `mimi/encode` (32 codebooks) | 10.7% codes | <= 21.5% | 10.7% | fails |
| `mimi/decode` | rel L2 9.3e-4 | 3.7e-3 | 9.3e-4 | 2.9e-2 |
| `xcodec2/encode` | 0.6% codes | <= 1.2% | 0.6% | 22% |
| `xcodec2/decode` | rel L2 9.4e-3 | 3.7e-2 | 9.4e-3 | 0.13 |
| `vibevoice_tokenizer/encode` (latents) | rel L2 1.4e-3 | 5.5e-3 | 1.4e-3 | 4.7e-2 |
| `vibevoice_tokenizer/decode` | rel L2 8.9e-3 | 3.6e-2 | 8.8e-3 | 0.26 |
| `depth_anything_v2_s/forward` (r518_b1) | rel L2 3.1e-4 | 1.25e-3 | 3.2e-4 | 7.6e-3 |
| `dinov2_large/forward` (r224_b64, 4 calls of 64) | rel L2 1.3e-2, 0.02% rows past | 5.2e-2, 0.1% rows | same as native | 0.2-0.6% rows past (fails on rows only) |
| `dots_llm1/moe_t256` (16 calls) | rel L2 3.6e-3 | 1.45e-2 | vLLM 3.6e-3 | one expert dropped: 0.19 |
| `dots_llm1/moe_t4096` (6 calls) | rel L2 3.5e-3 | 1.39e-2 | vLLM 3.5e-3 | 0.18 |

For float32 checkpoints the second implementation is the same model with TF32 and cuDNN
autotuning, so TF32 tensor cores are within tolerance and bfloat16 is not (the controls). The
codes of a residual quantizer cascade (a near-tie flipped in one codebook changes the later ones),
hence the percent-level code mismatch rates. DINOv2-L is the weakest separation: TF32 alone moves
some of its high-norm tokens a lot, and bfloat16 fails only on the per-row test.

Measured on the B200, per call (unit only, no wire): dots layer-1 MoE block at 256 tokens -- float32
reference 30 ms, bf16 transformers `grouped_mm` 1.49 ms, vLLM fused MoE under a CUDA graph 0.86 ms;
at 4,096 tokens 51 / 3.5 / 2.0 ms. DAC encode of 10 s: reference 59 ms, compiled baseline 7.2 ms.

**End to end** (`smoke.py`, job 28831): the baseline server for `dac_44k/enc_a10s_b1`,
`mimi/dec_a10s_b1`, `dots_llm1/moe_t256` (vLLM) and `depth_anything_v2_s/r518_b1` started from the
bundle's own `serve_command` (with warm-up), answered the readiness probe, served every dev call
through HLS's `HTTPArtifactClient` and `TensorStepProtocol`, passed the bundle's own
`TensorToleranceVerifier` with the real `TensorStepEngine` oracle, and was scored by
`SloLatencyScorer` over `CallLatencySLO`. Median wall-clock latency per call: 40, 21, 67 and 71 ms,
against unit times of 7, 4, 0.9 and 4 ms -- see "Open risks".

`uv run pytest tasks/megakernels/common/tests -q`: 479 passed (`test_tensor.py` covers the codec,
the tolerance and its calibration, the wire and its reply checks, the SLO's setup folding, the
verifier, the calls dataset, the units' shapes and an assembled, wiring-checked codec task).

## What is pending, and why

Of the 507 bundles naming `contract tensor_step`, **48 are ready** (task modules): 40 codec bundles
(`dac_44k`, `encodec_24k`, `mimi`, `xcodec2`, `vibevoice_tokenizer`, 8 each: enc/dec x 1 s/10 s x
b1/b32) and 8 vision bundles (`dinov2_large` 6, `depth_anything_v2_s` 2).

- **layer (215)**: `dots_llm1` `moe_t256` / `moe_t4096` are built and validated; they wait only for
  the capture to be published as a hub dataset (`layer.CAPTURES`; the file is listed above). The
  other models' MoE blocks (`moe_t256`/`t4096`, Nemotron's `latent_moe_t*`) need a `LAYER_UNITS`
  entry each: the layer index, a check that transformers 5.17 loads the architecture (DeepSeek-V3.2,
  Qwen3.5-MoE, Trinity/AFMoE, Nemotron-H, MiniMax, Hunyuan, Kimi-Linear, Solar-Open are in 5.17;
  Grok-2, Step-3.7, Motif-3 are not; Llama 4 Maverick is gated), the shards of layers `0..k`
  (downloaded by `stub_checkpoint` from a full snapshot, or fetched by range), a capture and a
  calibration -- the same three commands as dots. Skipped here for disk: /scratch was at 0-15 GB
  free throughout. The `ep4` configs (30) need an expert-parallel unit across 4 GPUs. The attention
  and recurrent layer types (~150) need a stateful unit: a decoder layer's mixer with a per-session
  KV / recurrent cache, a setup call (op `prefill`, in `unscored_ops`) carrying the captured prefix
  activations, and the decode calls; the contract, the SLO's setup folding and the replaying
  oracle are built for that, the units and their captures are not.
- **codec (20)**: `snac_24k` and `nano_codec` (NeMo) are not transformers models (their own
  packages in an image); `mimi` / `nano_codec` `decframe_st*` are streaming (state per session; the
  stream_latency scorer).
- **vision (14)**: `siglip2_so400m` (3) is built but uncalibrated (its 4.5 GB checkpoint did not fit
  on /scratch); RT-DETR v2, SAM 2.1 and V-JEPA 2 need their own units (boxes, prompts, video).
- **audio (45), generation (59), science (31), biology (27), robotics (36), time series (10), ASR
  decoder step (2)**: no unit yet. Each domain is a `Unit` + a dataset block + `SUPPORT` entry on
  this contract (see "For follow-up agents").

## For follow-up agents: adding a domain

1. A unit class in `tasks/megakernels/servers/unit_<domain>.py` (the `tensor_wire` interface,
   variants `reference` / `native` / `baseline` / `control`), and add it to `codec.SERVER_FILES`.
2. `tasks/megakernels/common/<domain>.py`: `unit(card, bundle) -> tensor_step.Unit` (declared
   tensors with concrete shapes, ops, state, budgets, calls per split, `tolerance_key`),
   `supported(card, bundle)`, register both in `tensor_step.UNITS` / `SUPPORT`, and a dataset block
   (a `TensorCallsDataset` subclass whose torch-free `corpus()` builds rows of calls; model-derived
   inputs must come from a published capture). Import the module in `assemble.py` and map the kind
   to `tensor_step.assemble`.
3. In the generator's `other_blocks`, point the supported models' bundles at your dataset block,
   `tensor_server` and `tensor_media` (or your own baseline / images).
4. On a GPU: `calibrate.py rows`, `run`, `write`; `smoke.py` for the server path. A bundle becomes
   ready when its tolerance is in `tolerances.json`.
5. A stateful unit: keep state keyed by `call.session`, drop it on `call.reset`; put setup ops in
   `Unit.unscored_ops`. A domain metric: a `ReferenceRelativeVerifier` over
   `hls.tensor.TensorMetric` as the `metric_vs_reference` block.

## Open risks

- **Wire overhead in the latency.** The score is the harness's wall clock per call, which includes
  base64 JSON both ways. For a unit whose compute is far shorter than its I/O (an MoE block at 4,096
  tokens moves 2 x 32 MB per call for about a millisecond of tensor-core work) this compresses
  every speedup toward 1. Two fixes, both in HLS core: a binary body (safetensors) for this
  protocol in `HTTPArtifactClient`, and scoring compute-bound tensor-step configs on the device
  time the launch audit already records per request window once it is wired into the drive stage.
- **Wire overhead in practice.** Measured above: 67 ms per call for a unit that computes in 0.9 ms
  (2.8 MB each way). On the CPU alone, `json.dumps` + `json.loads` + base64 both ways of 2.8 MB
  cost about 18 ms; the rest is the shared node's CPUs and HTTP. Until device-time scoring lands, the
  layer and fast-encoder bundles measure mostly the wire, for the baseline and a submission alike.
- **Trace size.** The verifier replays the trace's inputs, so the trace holds every call's input
  and output; the bundles keep calls per split small for large calls (12 test calls for a codec
  call over 64 clip-seconds, 8 for a 4,096-token layer call), and `drive_bounds` are sized from the
  unit's wire sizes.
- **Codec codes.** Residual quantization cascades: one near-tie flipped in an early codebook
  changes the later ones, so a float32 implementation that only enables TF32 already differs in a
  few percent of codes. The code tolerance is that rate times 4; a bfloat16 implementation differs
  in most codes and fails.
- Budgets are provisional (they set only the scale of `r`) until the baselines are measured.
