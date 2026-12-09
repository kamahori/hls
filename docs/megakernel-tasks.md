# Megakernel tasks (draft)

A megakernel task asks the agent for a batch-1 decode server for one model on one GPU, whose
decode loop runs the whole forward pass in at most one GPU kernel launch per generated token.
The tasks port the decode cases of [MegaBench](https://github.com/kamahori/vibe-megakernel)
(`dense-step-qwen3-06b-b1-s128`, `moe-step-qwen3-30b-a3b-b1-s128`) to HLS. They use the
checkpoints' real weights in place of MegaBench's seeded synthetic ones, and they serve the
model end to end instead of timing one decode step.

| Module | Model | GPU | Strata (prompt tokens) |
|---|---|---|---|
| `tasks.megakernel_qwen3_06b.task` | `Qwen/Qwen3-0.6B-Base` (dense) | 1 B200 | 512, 4,096, 16,384, 30,720 |
| `tasks.megakernel_qwen3_30b_a3b.task` | `Qwen/Qwen3-30B-A3B-Base` (MoE, 3.3B active) | 1 B200 | 512, 4,096, 16,384, 30,720 |

Both are built from one config each by `tasks/megakernel_common/builder.py`.

## Design

A megakernel task is an ordinary HLS serving task with three additions.

**A batch-1, static-shape workload.** `DecodeStrataDataset` cuts windows of exactly *L* tokens
out of PG-19 books, for each *L* in the task's strata, with the checkpoint's own tokenizer. The
whole split is served as the turns of **one** session. The driver sends a session's turns one
after another, so the server only ever holds one request. The test split serves the same number
of requests from every stratum, interleaved. Each turn carries its prompt length, counted at
provision time, as `PREFILL_TOKENS_EXTRA`, which the context-linear TTFT budget reads.

The strata span the roofline of a decode step, `(weight bytes + KV bytes) / bandwidth`. Measure
the KV cache as a fraction ρ of the weight bytes:

| Model | KV per token | Weight bytes per step | ρ = 1 at |
|---|---|---|---|
| Qwen3-0.6B | 112 KiB | 1.2 GB | ~10.7k tokens |
| Qwen3-30B-A3B | 96 KiB | 6.6 GB active | ~67k tokens |

For 0.6B, the strata put the KV cache below, near and well past the weights (ρ ≈ 0.05 to 3).
For 30B-A3B, every stratum is bound by the weights, and the cache carries up to 45% of a step's
bytes. A task for another model picks its strata to land on the same ρ points, capped by the
context window.

**Correctness: the token-faithfulness gate**, as in `tab_completion`. The server decodes greedily
and returns its token ids. The HF reference teacher-forces them on the server's own prefix, so
divergence never compounds, and the flip rate and gap curve are held to calibrated ceilings.

**Score: `SloLatencyScorer` against stock vLLM.** Each request gets
`r = max(TTFT / (ttft_ms + slope * prompt_tokens), TPOT / tpot_ms)`. The score is
`exp(mean log(1/r) - B)`, where *B* is vLLM's own credit on the same requests. Every stratum
serves the same number of requests, so the score is the geometric mean over strata of the
per-stratum speedups, weighted equally. The builder refuses budgets in which holding a
generation back and bursting it at the end would pay: every TTFT budget must be at most
`output_cap * tpot_ms`.

**The launch budget** (`hls.launch_audit`). A CUPTI injection library
(`src/hls/launch_audit/injection/hls_launch_audit.c`) is loaded into the served process through
`CUDA_INJECTION64_PATH`. It records every kernel that runs, whether launched from the host, from a
CUDA graph or from the device, with its start and end on `CLOCK_MONOTONIC`. That is the clock the
driver stamps `t_send` and `t_recv` with. `hls.launch_audit.evaluate` charges each kernel to the
request window it started in, and holds every request to
`per_request + per_token * (tokens - 1)`; by default that is 8 + 1 per token. A persistent kernel
that serves many requests is charged nothing, which is what a megakernel is. Activity tracing
needs no performance-counter permission, so it works without `CAP_SYS_ADMIN`. The audit fails
closed in these cases:

- no process loaded the library;
- CUPTI dropped records;
- a process reached the record cap;
- a request produced tokens while no audited kernel started or ran in its window.

Only the contestant's submission is audited. vLLM, the baseline and calibration engine, would
fail by design.

## What is implemented

- `src/hls/launch_audit/`: the injection library and its build script, the record reader, and
  `LaunchBudget` / `evaluate`. Unit tests are in `tests/unit/test_launch_audit.py`. The library
  compiles against CUDA 13.1's CUPTI (`CUpti_ActivityKernel11`), but it has not yet been run on a
  GPU.
- `src/hls/spec/drivers.py`: the base driver stamps `PREFILL_TOKENS_EXTRA` from a turn's
  metadata, as the trajectory driver already does. A dataset that counts prompt lengths can then
  use `ContextLinearLatencySLO` without a framework.
- `tasks/megakernel_common/`: `DecodeStrataDataset`, `megakernel_task`, the brief, and tests
  (`uv run pytest tasks/megakernel_common/tests`).
- `tasks/megakernel_qwen3_06b/`, `tasks/megakernel_qwen3_30b_a3b/`: the two task modules. Their
  locks are copies of `tab_completion`'s (vLLM 0.22.1 baseline, HF reference on torch 2.11 +
  transformers 5.13.1, SGLang 0.5.16).

## What is left before a scored run

1. **Wire the audit into the drive stage** (`src/hls/stages/deploy_drive.py`). This applies when
   the task module exports `LAUNCH_BUDGET` and the served artifact is the contestant's:
   - build `libhls_launch_audit.so` into the harness image;
   - mount it read-only and a fresh writable directory into the artifact container;
   - add `CUDA_INJECTION64_PATH` and `HLS_LAUNCH_AUDIT_DIR` to `artifact_env`;
   - after the drive, publish the directory beside the trace.

   The submission must not be able to write that directory except through the library. A
   separate mount namespace for the library's writer is the open question.
2. **Grade it in the score stage.** Load the trace and the audit, run `evaluate`, and add
   `non_megakernel` to `zero_reasons` on a failure. Record `LaunchAuditResult` in `score.json`.
3. **Measure the baseline and calibrate**, on a B200:
   `hls provision`, `hls grade --measured baseline`, `hls baseline-credit --drives 3`,
   `hls calibrate --engines vllm,sglang`. Then ship `defaults/baseline.json` and
   `defaults/calibration.json`. Profile vLLM's prefill and TPOT per stratum, replace the
   provisional SLO budgets with those measurements, and re-run the golden files
   (`python -m tests.instances.golden`). These need the measured defaults, so
   `tests/instances` fails for these two tasks until then.
4. **Validate the gate with controls.** Faithful stacks must pass: vLLM, SGLang, HF eager, and
   independent megakernels such as MegaQwen, qwen_megakernel and Mirage MPK on Qwen3-0.6B.
   Unfaithful stacks must fail: FP8 weights, FP8 KV cache, INT4, a skipped layer, wrong RoPE
   theta. Tune `rate_multiplier` until both sets land on the right side.
5. **Re-lock** the server images for these tasks: `hls images lock-pip layer baseline --task
   <dir> --server`, and the same for `reference` and `member-sglang`. Then build them with
   `hls images build <dir>`.

## Later

- **A divergence check.** The completion protocol requests no logprobs, so the gate cannot
  compare distributions (KL), only argmaxes. Logprobs on `/v1/completions` would let it catch an
  error that shifts the distribution without flipping the argmax.
- **Batch > 1.** This needs a fixed-batch arrival (closed loop) or a batched generate protocol.
  The open-loop workload can't hold a batch size fixed.
- **More MegaBench families:** `gpt-oss-20b` (MXFP4 weights as the checkpoint ships them;
  sliding-window attention caps ρ), `Qwen3.5-0.8B` (hybrid linear attention: most layers keep a
  fixed-size state), and the TP/EP cases on several GPUs.
