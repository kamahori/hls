# Megakernel tasks (draft)

A megakernel task asks the agent for a decode server for one model whose decode loop runs the
whole forward pass in at most one GPU kernel launch per token on each GPU. The tasks grew out of
[MegaBench](https://github.com/kamahori/vibe-megakernel): real checkpoints at their native
precision replace MegaBench's seeded synthetic weights, and the model is served end to end
instead of timing one step.

## Layout

```
tasks/megakernels/
  __init__.py
  common/              builder.py, datasets.py, models.py (the model registry), shapes.py, tests/
  locks/               server images every megakernel task shares (vLLM baseline, HF reference, SGLang)
  <model>/<shape>/     __init__.py, task.py   (one task each; written by scripts/generate_megakernel_tasks.py)
```

A task is named by its dotted path under `tasks/`, its module by the same path plus `.task`:

```sh
uv run hls run tasks.megakernels.qwen3_06b.decode_b1.task --arm claude
uv run hls images build megakernels.qwen3_06b.decode_b1
```

**Nested task directories** are a change to HLS core:
- `hls.recipes.catalog.task_keys` walks packages, so a family directory without a `task.py` holds
  tasks at any depth.
- Keys are dotted paths, and `hls.recipes.render.task_path` maps a key to its directory.
- A layer's `owner` may be the task's family directory (`megakernels`), so every task in the
  family shares one set of server images.

Single-segment keys (`sample_task`) behave exactly as before.

`common/models.py` and `common/shapes.py` are the only places a task is described. To add a
model or a shape, edit them and run `uv run python scripts/generate_megakernel_tasks.py`. The
family tests (`uv run pytest tasks/megakernels/common/tests`) fail if the task directories are out
of date.

## Design

**Workload.** `DecodeStrataDataset` cuts windows of exactly *L* tokens out of PG-19 books with the
checkpoint's tokenizer, for each *L* in the model's strata (the KV-length axis). A split is served
as `lanes` serial sessions that all start at once:
- one lane is batch 1, static shape;
- *B* lanes keep exactly *B* requests in flight (a closed loop), with every lane drawing from a
  shuffled, stratum-balanced split, so a batch is ragged as continuous batching sees.

Every stratum serves the same number of requests. Each turn carries its prompt length, counted at
provision time, for the context-linear TTFT budget.

**Shapes** (`common/shapes.py`) fix what the server holds at once; every shape serves all of a
model's strata.

| Shape | Lanes | TPOT budget | What changes |
|---|---|---|---|
| `decode_b1` | 1 | ×1 | The classic megakernel regime: the step is a weight stream, lost to launch gaps without fusion |
| `decode_b8` | 8 | ×1.5 | Small-batch continuous batching: one weight stream against eight queries, ragged attention |
| `decode_b32` | 32 | ×2.5 | Small models only: the weight stream turns into real GEMMs, and a MoE step touches most experts |

**Strata** follow one rule: 512, a middle point, and the longest window the context allows,
capped at 64k so the reference's teacher forcing fits one GPU. In terms of ρ = KV bytes / weight
bytes per step, that spans the roofline from weight-bound to wherever the model's cache reaches.
For models whose cache barely grows (sliding windows, linear attention, SSMs), the long strata
check that the kernel exploits it.

**Correctness: the token-faithfulness gate**, as in `tab_completion`. The server decodes greedily
and returns its token ids. The HF reference, at the checkpoint's own precision, teacher-forces
them on the server's own prefix, and the flip rate and gap curve are held to calibrated ceilings.

**Score: `SloLatencyScorer` against stock vLLM at the same concurrency.** Each request gets
`r = max(TTFT / (ttft_ms + slope * prompt_tokens), TPOT / tpot_budget)`, and the score is
`exp(mean log(1/r) - B)`. That is the geometric mean over strata of the speedups, weighted
equally. The builder refuses budgets in which holding a generation back and bursting it would
pay.

**The launch budget** (`hls.launch_audit`). A CUPTI injection library loaded into the served
process (`CUDA_INJECTION64_PATH`) records every kernel that runs, whether launched from the host, a
CUDA graph or the device, on `CLOCK_MONOTONIC`, the driver's clock. Each kernel is charged to the
request windows it started in, and each GPU is held to the budget on its own:

```
per_request × (1 + requests sent inside the window) + per_token × steps
```

At batch 1, `steps` is the request's own tokens after the first. At a concurrency above one it is
the largest number of stream chunks any request in flight received inside the window: each chunk
is evidence of a batched step. The batched brief therefore asks for one token per chunk.

A persistent kernel launched once is charged nothing. The audit fails closed when:
- no process loaded the library;
- CUPTI dropped records;
- a process hit the record cap;
- a request produced tokens with no audited kernel started or running.

Only the contestant's submission is audited.

**GPU generation.** Nothing in a task names a GPU generation beyond its default hardware. The
brief reads the GPU from the task's hardware, so `--task.hardware.accelerator.kind=B300` (or H200)
moves a task, and its baseline and calibration are measured per GPU kind, as every HLS task's are.
The injection library builds against any CUDA 12/13 CUPTI.

## The tasks

18 models, 39 tasks. 17 models run on one B200; `qwen3_235b_a22b_fp8` is an optional 4-GPU task.

| Model dir | Checkpoint | GPUs | Axes | Weights/step | KV/token | Strata | ρ at longest | Shapes |
|---|---|---|---|---|---|---|---|---|
| `qwen3_06b` | `Qwen/Qwen3-0.6B-Base` | 1 | dense-small, launch-bound, gqa, qk-norm, tied-embeddings | 1.2 GB | 112 KiB | 512 · 4k · 16k · 30k | 2.96 | b1, b8, b32 |
| `qwen3_8b` | `Qwen/Qwen3-8B-Base` | 1 | dense-mid, weight-streaming, gqa, qk-norm | 15.1 GB | 144 KiB | 512 · 4k · 16k · 30k | 0.30 | b1, b8 |
| `qwen3_32b` | `Qwen/Qwen3-32B` | 1 | dense-large, weight-streaming, split-k-attention | 64.0 GB | 256 KiB | 512 · 4k · 16k · 32k | 0.13 | b1, b8 |
| `gemma4_31b` | `google/gemma-4-31B-it` | 1 | dense-large, local-global-attention, sliding-window, head-dim-512, softcap, big-vocab | 61.4 GB | 40 KiB | 512 · 8k · 32k · 64k | 0.04 | b1, b8 |
| `sparse_llama31_8b_2of4` | `RedHatAI/Sparse-Llama-3.1-8B-2of4` | 1 | sparsity-2of4, dense-mid | 15.0 GB | 128 KiB | 512 · 8k · 32k · 64k | 0.57 | b1, b8 |
| `qwen3_30b_a3b` | `Qwen/Qwen3-30B-A3B-Base` | 1 | moe-fine-grained, gqa, qk-norm | 6.1 GB | 96 KiB | 512 · 4k · 16k · 30k | 0.50 | b1, b8, b32 |
| `gpt_oss_20b` | `openai/gpt-oss-20b` | 1 | mxfp4, moe, attention-sinks, sliding-window, big-vocab | 3.7 GB | 24 KiB | 512 · 8k · 32k · 64k | 0.43 | b1, b8, b32 |
| `gpt_oss_120b` | `openai/gpt-oss-120b` | 1 | mxfp4, moe-large-resident, attention-sinks, sliding-window | 5.0 GB | 36 KiB | 512 · 8k · 32k · 64k | 0.48 | b1, b8 |
| `gemma4_26b_a4b` | `google/gemma-4-26B-A4B-it` | 1 | moe-plus-dense-mlp, local-global-attention, sliding-window, big-vocab | 7.6 GB | 10 KiB | 512 · 8k · 32k · 64k | 0.09 | b1, b8 |
| `glm47_flash` | `zai-org/GLM-4.7-Flash` | 1 | mla, moe, shared-expert, mtp-head | 7.2 GB | 53 KiB | 512 · 8k · 32k · 64k | 0.50 | b1, b8 |
| `deepseek_v2_lite` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | 1 | mla, moe, shared-expert | 4.9 GB | 30 KiB | 512 · 8k · 32k · 64k | 0.42 | b1, b8 |
| `qwen35_08b` | `Qwen/Qwen3.5-0.8B-Base` | 1 | gated-deltanet, hybrid, launch-bound, big-vocab | 1.5 GB | 12 KiB | 512 · 8k · 32k · 64k | 0.54 | b1, b8, b32 |
| `qwen36_35b_a3b` | `Qwen/Qwen3.6-35B-A3B` | 1 | gated-deltanet, hybrid, moe, shared-expert, mtp-head | 5.9 GB | 20 KiB | 512 · 8k · 32k · 64k | 0.23 | b1, b8 |
| `nemotron3_nano_30b_a3b` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | 1 | mamba2, hybrid, moe, relu2 | 6.5 GB | 6 KiB | 512 · 8k · 32k · 64k | 0.06 | b1, b8 |
| `mamba_codestral_7b` | `mistralai/Mamba-Codestral-7B-v0.1` | 1 | mamba2, attention-free, constant-state | 14.3 GB | 0 KiB | 512 · 8k · 32k · 64k | 0.00 | b1 |
| `qwen3_8b_fp8` | `Qwen/Qwen3-8B-FP8` | 1 | fp8-block, dense-mid | 8.2 GB | 144 KiB | 512 · 4k · 16k · 32k | 0.59 | b1, b8 |
| `qwen38_27b_fp8` | `Qwen/Qwen3.8-27B-FP8` | 1 | fp8-block, gated-deltanet, hybrid, dense-large | 26.9 GB | 64 KiB | 512 · 8k · 32k · 64k | 0.16 | b1, b8 |
| `qwen3_235b_a22b_fp8` | `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` | 4 | multi-gpu, moe, fp8-block, expert-parallel | 22.2 GB | 188 KiB | 512 · 8k · 32k · 64k | 0.57 | b1, b8 |

Base checkpoints are used where they exist: a base model continues raw document text without
ending early, so most replies run the full output cap. The instruction-tuned ones are served on
raw text all the same; the token gate doesn't care which.

Every model here runs on the shared stack (vLLM 0.22.1, transformers 5.13.1). The models waiting
on something else are in [megakernel-catalog.md](megakernel-catalog.md), with what each needs
(the proposed full lineup, with configs and per-layer tasks, is [megakernel-lineup.md](megakernel-lineup.md)):
- a newer transformers (MiniCPM5, Qwen4, Kimi-Linear, LFM3, Dory);
- a quantization library in the reference image (AWQ, NVFP4);
- a baseline other than vLLM (BitNet, TurboSparse);
- a second checkpoint (EAGLE-3 / DFlash drafts);
- another oracle (diffusion LMs);
- a new contract (every non-LLM model).

## What is left before a scored run

1. **Wire the audit into the drive stage** (`src/hls/stages/deploy_drive.py`). This applies to a
   contestant's artifact whose task module exports `LAUNCH_BUDGET`:
   - build `libhls_launch_audit.so` into the harness image;
   - mount it read-only, with a fresh writable directory, into the artifact container;
   - add `CUDA_INJECTION64_PATH` and `HLS_LAUNCH_AUDIT_DIR` to `artifact_env`;
   - publish the directory beside the trace.

   The open question is keeping the submission from writing that directory except through the
   library.
2. **Grade it in the score stage.** Run `hls.launch_audit.evaluate`, zero a failing run with
   `non_megakernel`, and record the `LaunchAuditResult`.
3. **Check the stack and measure, per model, on a B200.**
   - Confirm that vLLM 0.22.1 serves each model; some 2026 architectures may need a newer vLLM.
   - Run `hls provision`, `hls grade --measured baseline`, `hls baseline-credit --drives 3` and
     `hls calibrate --engines vllm,sglang`, then ship `defaults/`.
   - Replace the provisional SLO budgets with the baseline's profile.
   - Re-run `python -m tests.instances.golden`; `tests/instances` fails for the megakernel tasks
     until then.
4. **Validate the gate with controls.** Faithful stacks and independent megakernels (MegaQwen,
   qwen_megakernel, Mirage MPK) must pass. FP8 weights or KV on a bf16 model, INT4, a skipped
   layer and a wrong RoPE must fail.
5. **Re-lock** `tasks/megakernels/locks`: `hls images lock-pip layer baseline --task megakernels
   --server`, and the same for `reference` and `member-sglang`.

## Later

- **A divergence check.** Logprobs on `/v1/completions` would let the gate compare
  distributions, not only argmaxes.
- **A second lock set** (`tasks/megakernels/locks-<stack>`) for the models that need a newer
  transformers or a quantization library. This needs HLS's lock cut-off (`EXCLUDE_NEWER`,
  2026-10-01) moved.
- **Non-LLM megakernels** (speech, TTS, vision-language, embeddings, DiTs, robotics). Each needs a
  new contract and verifier; [megakernel-catalog.md](megakernel-catalog.md) lists the candidates
  and what each needs.
