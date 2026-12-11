# Megakernel tasks: diffusion LMs (workstream `dlm`)

Scope: the four serve bundles of the two diffusion LMs, `llada_8b` (GSAI-ML/LLaDA-8B-Instruct,
remote code) and `diffusiongemma_26b` (google/diffusiongemma-26B-A4B-it, transformers 5.27's
`DiffusionGemmaForBlockDiffusion`), configs `bf16_b1_s2k` and `bf16_b8_s2k`. They waited on
`verifier denoising_oracle`: teacher forcing does not apply to a model that does not emit one
token per forward.

Result: **LLaDA's two bundles are ready**; DiffusionGemma's two are built end to end but stay
pending on one model-level prerequisite, a validation run on the real checkpoint (below).

## What a task is

A diffusion LM refines a canvas over many **denoising steps**; each step is one forward of the
whole model over the canvas and a decision about which positions to commit. The megakernel unit
is therefore *one kernel launch per denoising step* (or fewer). The task pins the checkpoint's own
default schedule, the server reports the trajectory it ran, and the oracle replays it.

### Pinned schedules (`servers/denoise.py`)

| | LLaDA-8B-Instruct (`LowConfidenceSchedule`) | DiffusionGemma-26B (`EntropyBoundSchedule`) |
|---|---|---|
| Source | the LLaDA repo's reference `generate` | `DiffusionGemmaGenerationMixin.generate` + the checkpoint's `generation_config.json` |
| Canvas | prompt + 256 masks (id 126336) | encoder over the prompt (cache), decoder over a 256-token canvas |
| Steps | 256: 8 blocks of 32, 32 steps per block, 1 commit per step, semi-autoregressive | up to 48 (adaptive stop: argmax canvas stable and mean entropy < 0.005) |
| Decision | temperature 0, `remasking='low_confidence'`: argmax token, commit the most confident masked position of the block | temperature 0.8 -> 0.4 linear, entropy-bound sampler (bound 0.1), re-noise the rest, self-conditioning |
| Pin | confidence softmax in fp32 (the repo's is bf16, which ties) | randomness: a counter-based uint32 hash of (seed, step, position, lane) for the initial canvas, every re-noise and a Gumbel-max draw (same distribution as `torch.multinomial`, but reproducible by any implementation) |
| Stop | after the block holding the first end-of-turn id (exact: later blocks never influence earlier ones) | the schedule's own adaptive stop; output = last argmax canvas cut after the first end-of-turn id |
| Launch budget | `per_request` 40 (a block's 32 steps + 8), `per_token` 1.0 | `per_request` 57 (encoder + 48 steps + 8), `per_token` 0 |

### Wire extension (`DenoisingCompletionProtocol`, contract `openai_completions_denoising`)

`/v1/completions` exactly as the serve kind, plus one field on the final response object (the
unary reply or the SSE chunk carrying `finish_reason`):

```json
{"hls_denoising": {"steps": [[[position, token_id], ...], ...]}}
```

`steps[k]` = the pairs committed (LLaDA) / accepted (DiffusionGemma) at step `k`, positions as
offsets into the generated canvas. The protocol puts it in the reply's `metadata["denoising"]`; a
missing or malformed one becomes `metadata["denoising_defect"]` (the request is not failed; the
oracle fails it closed with the reason). The schedule rides on the protocol, so it is part of the
contract and of the reference's fingerprint.

### The oracle (`DenoisingOracleVerifier`, verifier `denoising_oracle`)

1. **Shape** (pure, `check_low_confidence` / `check_entropy_bound`): whole blocks, the schedule's
   commit count per step, commits inside the step's block and never twice, no block after the one
   holding an end-of-turn id and no stop before one, served `token_ids` == the trajectory's canvas
   up to and including the first end-of-turn id, nothing past the request's cap. Any violation
   fails the run (`malformed_trajectory`).
2. **Replay** (`DenoisingHFEngine`, capability `DenoiseReplay`): the HF instrument (MATH SDPA, cuDNN
   attention off, batch 1, bf16, weight-coverage guard; the checkpoint's own class or remote code)
   rebuilds every canvas the trajectory says the server denoised and runs one reference forward per
   step on it. Every schedule decision gets a gap (0 on agreement or an exact tie):
   - LLaDA: per committed token, *token* (argmax log-prob minus the token's) and *position* (the
     block's best masked confidence, in log-prob, minus this position's);
   - DiffusionGemma: per position per step *membership* (|ranked-below entropy sum - bound|), per
     accepted position *token* (Gumbel-perturbed scaled logit gap), per step *stop*
     (|ln(mean entropy / threshold)|, infinite if stability disagrees), per served id *output*.
   Since each step is judged on the server's own canvas, a flip never cascades.
3. **Gate**: at each severity rung (0, 0.5, 1, 2, 4 nats) the fraction of decisions whose gap
   exceeds it must stay under a ceiling (`CEILINGS`); non-finite gaps and an empty trace fail.

The ceilings are fixed in the verifier (not HLS's calibration-file machinery: no production stack
can serve a replayable trajectory, so there is no pool to calibrate per GPU). They were set from
the baseline's two code paths against the reference (below), at twice the worst rate measured,
never below 1 in 2000.

### Baseline (`hf_denoising`, image `megakernels_denoising`)

`servers/server_hf_denoising.py` + `servers/denoise.py`, on the `next-reference.txt` stack (torch
2.14, transformers 5.27): the checkpoint's own code running the pinned schedule, stack-default
attention dispatch (not the reference's MATH pin), LLaDA requests batched (right-padded with a key
mask so positions stay each row's own; a request leaves the batch after its stop block),
DiffusionGemma one at a time. Every token is streamed in its own chunk as soon as it is final (a
LLaDA block after its last step, the DiffusionGemma canvas at the end), then a final chunk with
`finish_reason`, `usage` and `hls_denoising`. vLLM 0.35 serves DiffusionGemma but draws from its own
random streams, so its trajectories cannot be replayed under the pinned randomness; it is not the
baseline.

### Plan and brief

`serve.PLAN_HOOKS` / `serve.BRIEF_HOOKS` (two dicts, keyed by family) let `denoising.py` replace the
serve plan's budgets and the brief for `diffusion-lm`. Budgets: a step is the larger of its weight
stream and its compute (LLaDA: 2 x 8 B FLOP per canvas token per step over prompt + 256; DG: the
256-token canvas), x1.5; LLaDA's TTFT is a block's steps (context-linear), DG's is all 48 steps
plus the encoder. The brief states the schedule in full (including the hash), the one-launch-per-
step budget, the wire field and the replay gate.

## Validation

GPU via Slurm (jobs 28832, 28837; one B200), on the stack of `next-reference.txt` (torch 2.14,
transformers 5.27); scripts and JSON results in `/raid/keisuke/hls-wt/dlm-val/`.

**LLaDA-8B-Instruct, real checkpoint at its pinned commit** (PG-19 test windows of 256 / 512 /
1,024 / 2,048 tokens):

- Loading: LLaDA's remote code predates transformers 5 (its model never calls `post_init`, its
  `tie_weights` takes no keywords, its forward reads `use_cache` off the config): `denoise.load_model`
  shims the first two and the forward passes `use_cache=False`; the loader reports no missing,
  unexpected or mismatched key. `Paris.` for "The capital of France is" + masks.
- The reference instrument is deterministic (two runs of 12 prompts: identical trajectories) and
  its own trajectories replay with **0 flips** in 6,144 decisions.
- End to end (`validate_e2e.py`): the baseline server (`server_hf_denoising.py`, the task's own
  serve command) served 8 streamed requests at once over HTTP; the task's
  `DenoisingCompletionProtocol` decoded every stream (256-step trajectories), and the task's own
  `DenoisingOracleVerifier` with its `DenoisingHFEngine` **passed** them: 4,096 decisions, 1.25%
  flips, all position near-ties, worst gap 0.066 nats. The same trace with perturbed trajectories
  **failed**: commit order swapped at every 8th step (8.6% flips, 1.9% above 0.5 nats), one token in
  32 changed (16%, 1.7% above 4 nats), a trajectory one block short (`malformed_trajectory`).
- Calibration (`validate_llada.py`, 12 prompts): batch 1 with stack-default attention 1.22% flips
  (worst 0.089 nats), ragged batches of 8 1.40% (worst 0.18). Neither baseline path reproduces the
  reference's own final text on any of the 12 prompts: one near-tie commit order changes the rest
  of the block, which is why the gate replays decisions instead of comparing text. Ceilings: 2.8% of
  decisions, 0.05% above 0.25 nats. Perturbed: fp8-e4m3 weights 4.1% (fails), commit order swapped
  at one step in 20 3.4% (fails), a token changed at one step in 20 19% (fails).
- Cost: one replay is ~16 s per request (256 reference forwards over up to 2,304 tokens), so a b1
  test split (400 requests) verifies in ~1.8 h and a b8 one (512) in ~2.3 h, inside the task's 3 h
  verify allocation; a reference run of the schedule takes ~18 s per request.

**DiffusionGemma** (`validate_dg_tiny.py`): the real checkpoint (52 GB of bf16) did not fit the
shared disk (`/scratch` ran out during this workstream), so the code path was validated on a randomly
initialized `DiffusionGemmaForBlockDiffusion` built from the checkpoint's own `config.json`, shrunk
(6 layers, hidden 256, 8 experts, full 262,144-token vocabulary), loaded through the same
`load_model`: the pinned noise is identical on CPU and GPU; two runs of the schedule are identical;
the run's own trajectory replays with 0 flips in 12,640 decisions per request; each perturbation
(token not the draw, an extra accepted position, stopping early, a served id not the argmax) is
caught by its own decision kind. What that does not show: the schedule's behaviour on real weights
(accept rate, stop step), the baseline's flip rates (the ceilings are LLaDA's stand-ins), and
equivalence to `generate` beyond construction (the loop mirrors it call for call, but RNG differs by
design). Hence the model-level prerequisite.

## Shared-file changes

- `common/blocks.py`: removed the pending `denoising_oracle` line.
- `common/assemble.py`: imports `denoising` (registers its blocks).
- `common/serve.py`: `PLAN_HOOKS`, `BRIEF_HOOKS` dicts and their two lookups in `assemble`.
- `scripts/generate_megakernel_tasks.py`: `serve_blocks` routes `diffusion-lm` to the denoising
  blocks; `serve_card` takes `denoising.PREREQUISITES` as the card's `waiting_for`, and
  `serve_bundles` adds the card's `waiting_for` to the bundle's and the schedule's launch budget.
- `common/tests/test_megakernels.py`: the `megakernels_denoising` image set in the expected map.
