# Megakernel tasks: draft checkpoints and LoRA adapters (workstream `spec`)

37 serve bundles add a second checkpoint to the served model: 35 speculative-decoding configs with
a separate draft (a small model of the family, EAGLE / EAGLE-3 heads, DFlash and DSpark block
drafters, Gemma 4's MTP assistant) and 2 LoRA configs (BTL-3 over Qwen3.8-27B). They waited on
`baseline vllm_draft` / `baseline vllm_lora`, because a task could only provision and mount one
checkpoint. All 37 are now ready.

## HLS core: auxiliary checkpoints

`hls.core.model.ModelSpec.aux_checkpoints: tuple[AuxCheckpoint, ...]`, where
`AuxCheckpoint(name, repo, revision)` is a hub checkpoint at a commit. Its `name` (lowercase)
names the mount and the variable:

| | Main weights | Auxiliary checkpoint `<name>` |
|---|---|---|
| Mount (read-only) | `/data/weights` | `/data/aux/<name>` |
| Variable | `HLS_WEIGHTS_DIR` | `HLS_<NAME>_WEIGHTS_DIR` |

What handles it:

- **Resolve** (`hls.provision.role.resolve`): each aux checkpoint must be a repo id at a commit
  id, as the model must; `Resolved.aux` lists them by name.
- **Provision** (`hls.stages.provision`): each is fetched by a weights role of its own
  (`weights-1`, `weights-2`, ...; listing `source-<i>.json`). It is checked against the hub's
  file list and published as a `weights/<org>+<name>@<sha>` cache entry, as the model's weights
  are. `Provisioned.aux` records them. `ProvisionParams.aux_weights` counts them for the stage's
  role budget (`max_roles`), set by every planner through `pipelines.aux_weights(task)`.
  `cached_provision` looks them up for the planners.
- **Mounts** (`hls.provision.mounts`): every role whose units include `weights` (artifact, agent,
  build, driver, reference, oracle, calibration) mounts each aux entry beside the weights and gets
  its variable. `copied_entries` declares their node-local copies, so every stage's disk plan
  includes them. A contestant may mount them, as any weights entry.
- **Baseline engine cache** (`deploy_drive.served_cache_key`): the aux checkpoints by name, repo
  and revision are part of a measured server's key (both callers pass `provisioned.aux`).
- **Identity**: the fingerprint spells each one (`...#TX+draft=<repo>@<sha>?`), so calibration
  and baseline credit are per draft or adapter. `hls status` lists them.

**Backward compatible.** The field, `Resolved.aux`, `Provisioned.aux` and
`ProvisionParams.aux_weights` are left out of every dump when empty (`exclude_if`), and the
fingerprint, the engine cache key and the mounts only change when one is present. Every existing
task's spec, plans and hashes are unchanged: `tests/instances` golden tests for `tab_completion`,
`sample_task`, `multimodal_asr`, `multitenant_slo` and the catalog pass as before. HLS's own
suites `tests/provision tests/spec tests/unit tests/drive/test_baseline_warm.py` pass too (4,303
tests). The one exception is
`test_the_graded_tasks_that_state_no_provision_peak_...`, which fails on the base branch too
because of the megakernel tasks.

## Megakernel blocks (`tasks/megakernels/common/spec.py`)

`serve.assemble` puts `aux_checkpoint(bundle)` on the task's `ModelSpec` for every bundle whose
`draft` names a checkpoint. A draft mounts as `draft`, a LoRA adapter as `adapter`. `mtp` names
none, so its bundles are unchanged. `plan` adds the second checkpoint's bytes to the memory and
storage sizing.

- **`vllm_draft`** (baseline): the serve kind's vLLM command (`serve._vllm_command`) plus
  `--speculative-config {"method": M, "model": "/data/aux/draft", "num_speculative_tokens": K}`.
  `M` comes from `draft.method`: `draft` -> `draft_model`, `eagle`, `eagle3`, `dflash`,
  `assistant` -> `mtp` (vLLM maps `gemma4_assistant` to `gemma4_mtp`), and `dspark`. `K` comes
  from the checkpoints' cards: EAGLE / EAGLE-3 use 3; DFlash uses its block size less one (15 for
  b16, 7 for z-lab's gpt-oss-20b); DSpark uses its block size (7); a draft model and the
  assistant use 4.
- **`vllm_lora`** (baseline): it adds `--enable-lora --max-loras 1 --max-lora-rank 32
  --lora-target-modules <BTL-3's module list> --lora-modules served-model=/data/aux/adapter`.
  The base model is served as `base-model`, so the requests (`"model": "served-model"`,
  `OpenAICompletionProtocol`'s default) all decode through the adapter. The ranks and target
  modules are in the `LORA` table. BTL-3's config names its targets with a regular expression,
  and its card serves it with this explicit list.
- **`token_faithfulness_adapter`** (verifier): the token gate with `HFAdapterReference`, which is
  `HFReference` whose engine (`HFAdapterEngine`) applies the adapter from
  `$HLS_ADAPTER_WEIGHTS_DIR` after the base model loads (`apply_lora`). It applies it as PEFT
  does at inference: unmerged, `base(x) + (alpha/r) * B(A(x))`, with the adapter path in the
  adapter's dtype (float32 for BTL-3) and the sum cast to the layer's dtype. It uses forward
  hooks on the target `nn.Linear` modules and reads the adapter with safetensors, so the
  reference image needs no `peft`. It refuses DoRA, rank or alpha patterns, `modules_to_save`,
  and any module the model lacks or whose shape does not fit. It accepts both the multimodal
  (`model.language_model.*`) and text-only (`model.*`) layouts.
- **Brief** (`serve._SPEC`): one paragraph per method. It says what the second checkpoint is,
  where it is mounted (`/data/aux/<name>`, `$HLS_<NAME>_WEIGHTS_DIR`, repo @ commit) in the
  sandbox and the graded server, and what the baseline runs. For a draft, it also says the served
  tokens must be exactly the main model's greedy tokens and that the gate teacher-forces them
  through the main model alone. For LoRA, it says how the reference applies the adapter, and that
  merging is allowed at no lower precision.

Generator (`serve_blocks`): LoRA bundles get `token_faithfulness_adapter`. `dspark` bundles get
the vLLM 0.35 images (`megakernels_next`), since vLLM 0.22.1 has no DSpark proposer (0.35.0 has
`Qwen3DSparkModel`, method `dspark`).

| Model | Method | Bundles | Images |
|---|---|---|---|
| qwen3_8b | draft (Qwen3-0.6B), eagle3 (RedHat speculator), dflash (z-lab b16) | 9 | megakernels_tf_5_13 |
| qwen3_8b | dspark (deepseek-ai block7) | 3 | megakernels_next |
| llama31_8b | draft (Llama-3.2-1B), eagle3 (RedHat speculator) | 6 | megakernels_tf_5_13 |
| gemma4_26b_a4b, gemma4_31b | assistant | 6 | megakernels_tf_5_13 |
| qwen38_27b | draft (nvidia Qwen3.5-4B draft) | 3 | megakernels_tf_5_13 |
| qwen38_27b | lora (BTL-3) | 2 | megakernels_tf_5_13 |
| gpt_oss_120b | eagle3 (nvidia) | 3 | megakernels_quant |
| gpt_oss_20b | dflash (z-lab) | 3 | megakernels_quant |
| mistral_small4_119b | eagle (Mistral) | 2 | megakernels_quant |

## Validation

Tests: `tasks/megakernels/common/tests/test_spec.py`. They cover the core (dumps and
fingerprints without aux, aux identity, resolve refuses an unpinned aux, every weights role mounts
it with its variable and declares its copy), every one of the 37 bundles (mount, baseline
command, reference class, brief), and `apply_lora` against the PEFT formula. The last needs
torch, so it is skipped in the HLS venv and was run in the reference lock's venv in the GPU job.

GPU (Slurm job 28806, 1x B200). The hand repro used the baseline lock's venv (vLLM 0.22.1) and
the reference lock's venv (transformers 5.13.1) with HLS's own engine. Each task's
`serve_command` was used verbatim, with `/data/aux/<name>` replaced by the host directory of the
same snapshot. There were 12 PG-19 prompts (3 each at 256 / 512 / 1,024 / 2,048 tokens), batch 1,
256 tokens each:

| Config (Qwen3-8B) | Served | TPOT (median by stratum) | Token gate (HFReference teacher forcing) |
|---|---|---|---|
| plain vLLM (`vllm` block) | yes | 3.66-3.72 ms | 23 / 3,072 flips (0.75%), max gap 0.25 |
| `eagle3` (RedHat speculator, K=3) | yes, mean acceptance length 1.99 | 1.63-2.46 ms | 23 / 3,072 flips (0.75%), max gap 0.25; per-reply flips identical to plain |
| `draft_model` (Qwen3-0.6B, K=4), FlashInfer | **failed at start**: "All layers in one attention group must share num_heads; got {32, 16}" | | |
| `draft_model` with `--attention-backend FLASH_ATTN` (job 28812) | yes | 7.1-10.0 ms (a 0.6B draft does not pay at batch 1) | see below |
| `dflash` (z-lab b16, K=15), FlashInfer | **failed** in the proposer at the first step | | |

So the `vllm_draft` block passes `--attention-backend FLASH_ATTN` for `draft` and `dflash`
(`METHOD_ARGS`; z-lab's cards ask for it too).

The `draft_model` run with `FLASH_ATTN` served every request; its tokens (`served-draft06b-fa.json`) have
not been teacher-forced yet. The `dflash` rerun with `FLASH_ATTN` and the LoRA run (base Qwen3.8-27B
with BTL-3, and the plain base as control) did not run: the host's disk filled while they were queued.
Both are pending checks, not known failures.

## Pending and risks

- **Not run on a GPU**:
  - Gemma 4 assistant: vLLM 0.22.1 maps `gemma4_assistant` to `gemma4_mtp`.
  - gpt-oss EAGLE-3: nvidia's head sets `use_aux_hidden_state: false`.
  - gpt-oss-20b DFlash.
  - Mistral Small 4 EAGLE: Mistral format, `params.json` only.
  - The Qwen3.5-4B hybrid draft model for Qwen3.8-27B: `draft_model` with a hybrid (linear-
    attention) draft.
  - DSpark: vLLM 0.35 only.

  Each was checked against vLLM's source (registry and speculative config) only. The `draft`,
  `eagle3` and `dflash` code paths are validated on Qwen3-8B.
- **BTL-3 is trained on Qwen3.6-27B** (its card pins `Qwen/Qwen3.6-27B@6a9e13bd`), but the lineup
  (`LORA_VARIANTS`) applies it to Qwen3.8-27B, whose shapes are the same. The task stays well
  defined (the gate applies the same adapter to the same base), but it is not the pairing its
  authors intended. Moving it to a Qwen3.6-27B model card is a lineup change.
- Speculation is lossless in exact arithmetic only. The verify step runs the target on k+1
  tokens, so its kernels differ from plain decode, and served tokens can drift after near-ties.
  The gate's tolerance absorbs this, as it does for batching (see the numbers above).
- The `num_speculative_tokens` values are the cards' recommendations, not tuned on a B200. They
  set the baseline's credit, so they belong in the baseline measurement step.
