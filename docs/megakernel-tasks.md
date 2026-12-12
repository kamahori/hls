# Megakernel tasks (draft)

> The [v2 bundle design](megakernel-bundles-v2.md) maps this catalog to GPU-resident inference steps. The [V2 catalog](megakernel-v2/README.md) contains per-model designs and export commands. This page describes the existing implementation.

A megakernel task asks the agent for a decode server for one model whose decode loop runs the
whole forward pass in at most one GPU kernel launch per token on each GPU. The tasks grew out of
[MegaBench](https://github.com/kamahori/vibe-megakernel): real checkpoints at their native
precision replace MegaBench's seeded synthetic weights, and the model is served end to end
instead of timing one step.

## Layout

```
tasks/megakernels/
  __init__.py
  common/                manifest.py, blocks.py, assemble.py, serve.py, asr.py, chat.py,
                         datasets.py, references.py, tests/
  servers/               baseline servers and the shared ASR decode (asr_hf.py), copied into images
  locks/                 server images: the serve tasks' (vLLM 0.22.1 baseline, HF reference, SGLang)
                         and the media tasks' (media-baseline: vLLM 0.28; media-reference:
                         transformers 5.17)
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
| Kinds | `common/assemble.py` | `serve`, `asr` and `chat` assemble today; `layer` and the other non-LLM domains have bundles but no assembler yet |
| Serve kind | `common/serve.py` | prompt bands, provisional budgets, the brief, and the blocks it provides (`openai_completions`, `pg19_decode_band`, `token_faithfulness`, `slo_latency`, `vllm`, `vllm_mtp`, `megakernels_tf_5_13`) |
| ASR kind | `common/asr.py` | clip lengths and lanes; `audio_transcription` (HLS's ASR contract), `asr_clips`, `wer_vs_reference`, `vllm_asr` / `hf_asr`, `media` |
| Chat kind | `common/chat.py` | vision-language and omni models on HLS's omni chat wire: `omni_chat`, `chat_inputs`, `answer_vs_reference`, `vllm_chat` |
| References | `common/references.py` | `HFASRReference` (any ASR model transformers 5.17 loads) and `HFChatReference` (multimodal chat models), the oracles HLS has no class for |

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

1,617 bundles over 244 model directories; 397 are ready (task modules) today: 342 `serve` over 42
models, 37 `asr` over 8 and 18 `chat` over 5. `uv run python -c "from tasks.megakernels.common.manifest import bundles; ..."` lists them;
[megakernel-lineup.md](megakernel-lineup.md) has every model and config.

| Kind | Bundles | Ready | Waiting for |
|---|---|---|---|
| `serve` | 823 | 342 | a newer transformers/vLLM stack (237), a baseline other than vLLM (104), remote code (86), a quantization library in the reference image (69), a second checkpoint mount for drafts and LoRA (37), a denoising oracle for diffusion LMs (4) |
| `layer` | 215 | 0 | the tensor-step contract, a capture of each layer's inputs, a tolerance verifier, a per-call scorer, the vLLM-layer baseline |
| `asr` | 90 | 37 | a reference for checkpoints transformers does not load (NeMo, FunASR, fairseq2, moshi: 30), a streaming ASR mode (17), a speech-translation dataset and metric (4) |
| `chat` (VLM, omni) | 54 | 18 | a reference for checkpoints that need remote code or their own package (32), video / text / generation-mode datasets (27) |
| TTS, duplex | 127 | 0 | a per-model codec reference on HLS's TTS contract (HLS's covers Qwen3-TTS only); the duplex contract (a stub in HLS) |
| embedding, codec, audio, vision, generation, robotics, biology, science, time series | 308 | 0 | the tensor-step contract (or an embeddings endpoint), each domain's dataset, baseline stack and metric |

Each model card records whether the hub gates its checkpoint. 15 checkpoints are gated: 8 need the
owner's approval (`manual`: the Llama 3.x / 4 and Gemma 2 / 3 / 3n checkpoints) and 7 a
click-through (`auto`: Command R7B, Tiny Aya, LTX-2.5, Orpheus, PersonaPlex, pyannote community-1,
CSM-1B). Provisioning those needs an HF token whose account has accepted them; nothing is
downloaded until a task is provisioned.

### The LLM stacks

A serve config runs on one of four image sets (`common/serve.py`), chosen by the generator from
the lineup's notes and `scripts/megakernel_lineup/next_stack.json` (what vLLM 0.35.0 serves and
transformers 5.27.0 loads natively, read from the two wheels by `next_stack.py`):

| Images | Baseline | Reference | For |
|---|---|---|---|
| `megakernels_tf_5_13` | vLLM 0.22.1 | transformers 5.13.1 (`HFReference`) | unquantized models both serve |
| `megakernels_quant` | vLLM 0.22.1 | transformers 5.27.0 (`MegakernelHFReference`) | quantized checkpoints vLLM 0.22.1 serves |
| `megakernels_next` | vLLM 0.35.0 (`locks/next-baseline`) | transformers 5.27.0 | architectures only the newer vLLM serves |
| `megakernels_hf` | `servers/server_hf_completions.py` | transformers 5.27.0 | architectures no vLLM serves |

- **Quantized checkpoints** load in the reference with their weights dequantized to bf16
  (`common/quant.py`): transformers' own loaders for fine-grained FP8, compressed-tensors and
  MXFP4, and loaders registered there for ModelOpt NVFP4, GPTQ and AWQ, which transformers only
  runs through kernel packages. The reference holds exactly the values the checkpoint encodes and
  runs no quantized kernel; activation quantization (W8A8, W4A4) is the serving stack's
  approximation, which calibration absorbs. Checked on Qwen3-0.6B's FP8, compressed-tensors
  W4A16, ModelOpt NVFP4, GPTQ and AWQ checkpoints: against the bf16 model, top-1 agreement
  0.74-0.95, while unpacking any other way gives none; on a B200 each generates coherently and
  teacher-forces its own output with 0-1 flips in 192 tokens.
- **Remote code** runs in the reference only for checkpoints whose `model_type` transformers 5.27
  lacks (17 models; `MegakernelHFReference(trust_remote_code=True)`), from the pinned snapshot.
  Code written for older transformers imports a few helpers 5.27 removed;
  `common/remote_compat.py` restores them as stand-ins. Every remote-code checkpoint's imports were
  checked statically against 5.27; they were not run.
- **The transformers baseline** batches the requests that arrive together into one left-padded
  `generate`, streaming one SSE chunk per token with its `token_ids`, as vLLM does. On a B200
  (Qwen3-0.6B-FP8) its tokens differ from the reference's at 1.6% of positions.
- DeepSeek-V4.1-Flash stays pending: no transformers release has its architecture and the
  checkpoint ships no code.

### The media kinds

The ASR and chat tasks reuse HLS's own multimodal pieces: `AudioTranscriptionProtocol` and
`OmniChatProtocol`, `ReferenceRelativeVerifier` over `WERMetric` and `MixedModalityMatchMetric`
(the floors `tasks/multimodal_asr` and `tasks/multimodal_omni` use), `SloLatencyScorer` on each
request's latency. What they add:

- **Inputs at one size per config.** `AudioClipDataset` joins consecutive LibriSpeech utterances
  (both test sets, the commit `tasks/multimodal_asr` reads) into clips of 2 s to 10 min, cut on
  utterance boundaries so the transcript is exact. `ImageQADataset` serves VQAv2 photos (one, or
  several distinct ones with the question about the first) or DocVQA pages, at their own
  resolution. Both serve `lanes` closed-loop sessions, as the serve kind does.
- **Oracles for any architecture transformers 5.17 loads.** `HFASRReference` decodes through
  `servers/asr_hf.py` (Whisper, Canary, Qwen3-ASR, Granite Speech, Moonshine, Parakeet CTC /
  RNN-T / TDT); `HFChatReference` through the checkpoint's own chat template (Qwen3-VL, SmolVLM2,
  Gemma 3n, Qwen2.5-Omni through its thinker); Qwen3-Omni keeps HLS's `Qwen3OmniReference`.
  Each was run on its real checkpoint on CPU: transcripts and answers match the datasets', and a
  batched decode matches a single one.
- **Baselines.** Stock vLLM 0.28 where it serves the architecture (Whisper and Granite Speech
  through `servers/server_vllm_asr.py`, copied from `tasks/multimodal_asr`; the VLM and omni models
  through `vllm serve`); otherwise `servers/server_hf_asr.py`, a batching transformers server that
  decodes exactly as the oracle does. Qwen3-ASR is served from its transformers-format checkpoint
  (`Qwen/Qwen3-ASR-1.7B-hf`), whose layout vLLM is not known to load, so it gets the transformers
  baseline.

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
5. **A site HLS's substrates run on.** On the development host (one 8x B200 node under Slurm), neither
   substrate starts yet: `docker` there is rootless Podman, which the Docker substrate refuses
   (`WrongDaemon`), and the jobs' cgroups lack the `pids` controller; the Slurm substrate needs
   Apptainer and pasta, which are not installed; and its GPU request (`--gpus=<type>:<n>`) names a
   gres type the site does not define (its types are per-index, so only `--gpus=<n>` is accepted).
   A hand reproduction of `tasks/multimodal_asr` there (HLS's dataset, engine, protocol and metric;
   images from its hashed locks) passed every stage it covers on a B200, and `nvcc`, `nsys` and
   `ncu` with hardware counters work inside containers.
6. **Re-lock** `tasks/megakernels/locks`: `hls images lock-pip layer baseline --task megakernels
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
