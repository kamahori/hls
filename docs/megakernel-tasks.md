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
  common/                manifest.py, blocks.py, assemble.py, serve.py, datasets.py, tests/
  locks/                 server images every serve task shares (vLLM baseline, HF reference, SGLang)
  <model>/
    model.json           the model card: checkpoint @ commit, hub gate and licence, architecture facts,
                         stop ids, context, roofline figures, brief paragraph, model-level prerequisites
    <config>/
      bundle.json        the config: kind, axes, added checkpoints (variant, draft), the blocks it is
                         assembled from, the launch budget, and its status (ready, or what it waits for)
      task.py            only when ready: the same two lines in every bundle (assemble.load)
```

Every bundle has the same interface: a model card, a config that names its **building blocks**
by role, and a **kind** that assembles a task from them.

| Piece | Where | What it is |
|---|---|---|
| Manifests | `common/manifest.py` | `ModelCard`, `Bundle`, `Checkpoint` (repo, commit, gate, licence), `Draft`, `Blocks`, `Status` |
| Blocks | `common/blocks.py` | contract, dataset, verifier, scorer, baseline and image blocks by name; each is available (a factory) or pending (what it needs) |
| Kinds | `common/assemble.py` | `serve` assembles today; `layer` and the non-LLM domains have bundles but no assembler yet |
| Serve kind | `common/serve.py` | prompt bands, provisional budgets, the brief, and the blocks it provides (`openai_completions`, `pg19_decode_band`, `token_faithfulness`, `slo_latency`, `vllm`, `vllm_mtp`, `megakernels_tf_5_13`) |

A bundle is ready, and gets a `task.py`, exactly when every block it names is available and its
model has no prerequisite left. HLS's catalog only sees directories holding a `task.py`, so a
pending bundle is invisible to HLS until its blocks land; then regenerating gives it a task module
with no other change. To change how a class of tasks is served or graded, change the block, or
point the bundles at another block in the generator: no task module changes.

`scripts/generate_megakernel_tasks.py` writes every model card and bundle from the lineup
(`scripts/megakernel_lineup/`: `lineup.py` lists the models, `configs.py` the config grids) and the
facts read from the hub (`hf_facts.json`: config.json and stop ids; `hf_access.json`: commit, gate
and licence of every checkpoint; `lineup_data.json`: the survey). It doesn't touch the network. The
family tests (`uv run pytest tasks/megakernels/common/tests`) fail if the bundles are out of date.

A task is named by its dotted path under `tasks/`, its module by the same path plus `.task`:

```sh
uv run hls run tasks.megakernels.qwen3_06b.bf16_b1_s2k.task --arm claude
uv run hls images build megakernels.qwen3_06b.bf16_b1_s2k
```

**Nested task directories** are a change to HLS core:
- `hls.recipes.catalog.task_keys` walks packages, so a family directory without a `task.py` holds
  tasks at any depth.
- Keys are dotted paths, and `hls.recipes.render.task_path` maps a key to its directory.
- A layer's `owner` may be the task's family directory (`megakernels`), so every task in the
  family shares one set of server images.

Single-segment keys (`sample_task`) behave exactly as before.

## Design

**Workload.** `DecodeStrataDataset` cuts windows of exactly *L* tokens out of PG-19 books with the
checkpoint's tokenizer, for each *L* in the model's strata (the KV-length axis). A split is served
as `lanes` serial sessions that all start at once:
- one lane is batch 1, static shape;
- *B* lanes keep exactly *B* requests in flight (a closed loop), with every lane drawing from a
  shuffled, stratum-balanced split, so a batch is ragged as continuous batching sees.

Every stratum serves the same number of requests. Each turn carries its prompt length, counted at
provision time, for the context-linear TTFT budget.

**Serve configs** are `<weights>[_<draft>][_prefill]_b<B>_s<L>`
([megakernel-lineup.md](megakernel-lineup.md) has the grammar and every model's set):
- `b<B>`, requests in flight: 1, 8, 32, 128 or 512. The TPOT budget scales ×1, ×1.5, ×2.5, ×5, ×12.
- `s<L>`, the prompt band: `s2k` serves strata 256 · 512 · 1,024 · 2,048; `s8k` 2k · 4k · 8k; `s32k`
  16k · 24k · 32k; `s128k` 64k · 96k · 128k. The top stratum is lowered to what the context leaves
  room for, and long bands serve fewer requests per stratum (64 and 32), since the reference's
  teacher forcing dominates there.
- `<weights>`: the model's own precision, or a published variant checkpoint (FP8, W8A8, W4A16, AWQ,
  INT4, NVFP4, 2:4 sparse), served as the task's checkpoint and teacher-forced at its own precision.
- `<draft>`: `mtp` uses the checkpoint's own MTP head (the baseline runs vLLM with
  `--speculative-config {"method":"mtp"}`). Draft checkpoints (EAGLE-3, DFlash, DSpark, assistant,
  small drafts) and LoRA adapters wait for a second checkpoint mount. Speculative configs also run
  at b32.
- `_prefill_`: long prompts, 16 output tokens, scored on TTFT (the TPOT budget is widened to the
  TTFT budget over 16 tokens, so the few decode steps never decide the score and bursting still
  never pays).

**Balance of regimes.** Decode at batch ≤ 128 is memory-bound for every model in the lineup (at
most a third of the BF16 ridge point on a B200), and a larger batch doesn't change that for models
with a growing KV cache: each request's cache is read for it alone. The compute-bound counterparts
are the prefill configs (every served model: b1 and b8 over 8k, b1 over 32k; 2k where the context
is shorter; and one per quantized checkpoint), decode at b512 for the ten models whose decode state
stays small (state-space, recurrent, mostly-linear hybrids), and the `t2048` / `t4096` layer
configs. Of the 342 ready tasks, 111 are prefill.

**Correctness: the token-faithfulness gate**, as in `tab_completion`. The server decodes greedily
and returns its token ids. The HF reference, at the checkpoint's own precision, teacher-forces
them on the server's own prefix, and the flip rate and gap curve are held to calibrated ceilings.

**Score: `SloLatencyScorer` against stock vLLM at the same concurrency.** Each request gets
`r = max(TTFT / (ttft_ms + slope * prompt_tokens), TPOT / tpot_budget)`, and the score is
`exp(mean log(1/r) - B)`. That is the geometric mean over strata of the speedups, weighted
equally. `serve.check` refuses budgets in which holding a generation back and bursting it would
pay. The budgets are provisional, from the roofline in the model card, until the baseline is measured.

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

## The bundles

1,617 bundles over 244 model directories; 342 are ready (task modules) today, all of kind `serve`, over 42
models. `uv run python -c "from tasks.megakernels.common.manifest import bundles; ..."` lists them;
[megakernel-lineup.md](megakernel-lineup.md) has every model and config.

| Kind | Bundles | Ready | Waiting for |
|---|---|---|---|
| `serve` | 823 | 342 | a newer transformers/vLLM stack (237), a baseline other than vLLM (104), remote code (86), a quantization library in the reference image (69), a second checkpoint mount for drafts and LoRA (37), a denoising oracle for diffusion LMs (4) |
| `layer` | 215 | 0 | the tensor-step contract, a capture of each layer's inputs, a tolerance verifier, a per-call scorer, the vLLM-layer baseline |
| ASR, TTS, omni, VLM, duplex | 271 | 0 | a reference wrapper and baseline per model on HLS's existing ASR / TTS / omni / chat contracts; a streaming ASR mode; the duplex contract (a stub in HLS) |
| embedding, codec, audio, vision, generation, robotics, biology, science, time series | 308 | 0 | the tensor-step contract (or an embeddings endpoint), each domain's dataset, baseline stack and metric |

Each model card records whether the hub gates its checkpoint. 15 checkpoints are gated: 8 need the
owner's approval (`manual`: the Llama 3.x / 4 and Gemma 2 / 3 / 3n checkpoints) and 7 a
click-through (`auto`: Command R7B, Tiny Aya, LTX-2.5, Orpheus, PersonaPlex, pyannote community-1,
CSM-1B). Provisioning those needs an HF token whose account has accepted them; nothing is
downloaded until a task is provisioned.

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
  transformers or a quantization library: the `megakernels_tf_next` and `megakernels_quant` image
  blocks. This needs HLS's lock cut-off (`EXCLUDE_NEWER`, 2026-10-01) moved.
- **The tensor-step contract**, which most pending bundles name: tensors in, tensors out, weights
  and caches resident; with a tolerance verifier and a per-call latency scorer it unlocks the
  per-layer bundles and most non-LLM ones.
- **A second checkpoint mount** for draft models and LoRA adapters (`vllm_draft`, `vllm_lora`).
