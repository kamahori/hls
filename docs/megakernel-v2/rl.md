# Training CUDA megakernels

For a first optimizer check, [overfit one block-size decision](#overfit-a-single-qwen4-decision). For a multi-token GRPO check, [run Qwen4 on four CUDA completion environments with Miles](miles.md). For complete coding tasks, the pilot runs one coding episode per submission. OpenCode reads a task, edits CUDA and can invoke the compiler. A trusted verifier then grades one inference step at a time and assigns a terminal reward to the episode. The [20 selected tasks](../../scripts/megakernel_step/v2/rl/pilot.json) are a development set. The results below are development measurements.

| Operation | Tasks | Models and shapes |
|---|---:|---|
| Paged decode | 1 | SmolLM2 360M, B8 at 2K, eight successive calls |
| Text embedding | 3 | MiniLM L6 at 32 tokens, Qwen3 Embedding 0.6B at 32 and 512 |
| Vision | 3 | DINOv2 Large at 224 and 518, SigLIP2 at 384 |
| Audio classification | 1 | AST AudioSet, ten seconds |
| Codec encode | 6 | EnCodec and DAC at one and ten seconds, Mimi and VibeVoice at one second |
| Codec decode | 6 | The same six model and duration pairs |

Selection required a pinned checkpoint, a resolved single-device contract, real inputs, native and reference captures, a screened gate and a measured eager baseline. This favors codecs. The pilot has no quantized-weight, hybrid state, SSM or multi-GPU tasks. It measures generalization to held-out inputs within a task. It does not measure transfer to unseen models.

## Prepare a private run

Run from the checkout. The tested host environment was ARM64 Linux with Python 3.12, PyTorch 2.11.0+cu130, Transformers 5.13.1, Hugging Face Hub 1.16.1 and the repository dependencies. Include safetensors, Pillow, soundfile, soxr, SciPy, NumPy and ripgrep. Each worker needs Docker with NVIDIA runtime support and exactly one visible GB300. Keep the verifier on a GPU free of other workloads. Check availability of both pinned images on GPU nodes.

| Component | Tested artifact |
|---|---|
| Compiler, agent and verifier | `lmsysorg/sglang:nightly-dev-cu13-20261122-e96e9675` |
| Policy server | `vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4` |
| OpenCode | `opencode-linux-arm64@1.19.6`, executable SHA-256 `0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567` |

The commands use local image IDs from [suite.py](../../scripts/megakernel_step/v2/rl/suite.py) and [service.py](../../scripts/megakernel_step/v2/rl/service.py). Inspect the image IDs after pulling. A different architecture or image requires new validation. The policy runs unmodified [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) weights with the pinned native tokenizer code, BF16 model weights, NVFP4 KV cache and FP8 indexer cache. The [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) describes serving support. The local launcher loads trusted code from this snapshot inside an offline container.

Use disjoint local files under `$RUN/data`. For the default split, provide at least 13 unique text files in `text/` plus six in `train-text/`, 16 images in `images/` and 19 groups of speech in `audio/`. Each text group must fill the decoder batch and each speech group must fill ten seconds. Files are sorted, shuffled with the supplied seed and assigned round-robin. Split by underlying source before writing files. File hashes catch exact duplicates only. The development run used 14 code and documentation files, 50 additional modeling files, and the 16 image and 73 speech fixtures described in [provisioning](provisioning.md). Keep data, model caches, captures, evidence and trajectories outside the checkout and agent mounts.

```bash
umask 077
export RUN="$PWD/../private-pilot"
export HUB="$RUN/hub" OPENCODE="$RUN/bin/opencode"
export PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}"
mkdir -p "$RUN"
pilot=(python -m scripts.megakernel_step.v2.rl)
gpu=(srun --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=12 --mem=210G --time=01:00:00)
"${pilot[@]}" list
"${pilot[@]}" fetch --hub "$HUB" --with-policy
export HF_HUB_OFFLINE=1
bank=(--root "$RUN/banks" --hub "$HUB")
"${gpu[@]}" "${pilot[@]}" capture "${bank[@]}" --data "$RUN/data" --seed 1337 --fit 6
"${gpu[@]}" "${pilot[@]}" baseline "${bank[@]}"
"${gpu[@]}" "${pilot[@]}" sol "${bank[@]}"
"${pilot[@]}" seal --root "$RUN/banks" > "$RUN/commitment"
"${pilot[@]}" export "${bank[@]}" --out "$RUN/tasks"
```

Set your Slurm partition and account as appropriate. Place the OpenCode executable at `$OPENCODE` before sampling. The developer controls the trusted commitment file. Store it separately from mutable job output. A failed screening is a hold for investigation. Keep the bounds frozen during evaluation. The CLI accepts repeatable `--key` filters for capture, baseline, sol, export, sample and grade. Sealing requires all 20 profiles.

## Overfit a single Qwen4 decision

Use this check before training on open-ended coding episodes. Start from a correct single-block MiniLM submission that supports variable block sizes. Keep `step.cu` fixed. Qwen4 reads the kernel and replies with one of eight digit tokens that select 128 through 1024 threads in increments of 128. This isolates credit assignment from editing, timeouts and submission formatting. OpenCode remains useful for measuring end-to-end ability.

The [feature extractor](../../scripts/megakernel_step/v2/rl/feature.py) runs the pinned checkpoint locally. It stores the final hidden state, eight action logits and identifiers binding the decision to the prompt, model and submission. The [trainer](../../scripts/megakernel_step/v2/rl/overfit.py) measures each launch on the same pair of training sessions, then samples on-policy with replacement from this fixed reward table. Each action earns the usual correctness-gated SOL reward. A cached sample adds no independent timing evidence.

Given the frozen hidden vector `h`, set `a = h / dot(h, h)` and initialize an eight-element vector `b` to zero. The adapter adds `outer(b, a)` to the eight digit rows of the language model head. For this one prompt that is equivalent to learning eight logit offsets. REINFORCE uses the sampled log probabilities and group-standardized rewards. Flat batches skip the update. The full distribution gives exact expected reward and pass probability on the cache for diagnostics. Higher cached reward can reflect avoiding failed launches or fitting timing noise. Report fresh timings separately.

Install `wandb==0.31.3` in the trusted trainer environment for offline or online logging. The default is offline. Use `--wandb-mode disabled` for JSONL only. In an authenticated training environment choose `--wandb-mode online --wandb-project hls-megakernel`. Keep credentials outside the policy and grading containers. Only scalar metrics and selected hyperparameters are sent to W&B. Keep the scores, hidden state, adapter, source and raw records private.

```bash
# Continue from the private run setup. Supply your own working MiniLM pair.
O="$RUN/overfit"
mkdir -p "$O"
solution=(--solution "$RUN/solutions/minilm_l6.bl1x32.embed")
fit=(python -m scripts.megakernel_step.v2.rl.overfit)
feature=(python -m scripts.megakernel_step.v2.rl.feature --hub "$HUB" "${solution[@]}")
verify=("${bank[@]}" "${solution[@]}" --commitment "$(cat "$RUN/commitment")")

"${gpu[@]}" "${fit[@]}" measure "${verify[@]}" --out "$O/train"
"${gpu[@]}" "${feature[@]}" --out "$O/feature.json"
"${gpu[@]}" "${fit[@]}" train --feature "$O/feature.json" --scores "$O/train/scores.json" \
    --updates 40 --batch 64 --temperature 2 --lr 0.5 --seed 1337 --out "$O/run" \
    --wandb-mode offline --verify "${verify[@]}"
"${gpu[@]}" "${feature[@]}" --adapter "$O/run/adapter.json" --out "$O/replay.json"

# Optional, on an authenticated host
wandb sync "$O/run"/wandb/offline-run-*
```

With `--verify`, training finishes and saves the adapter before grading the original, base greedy and trained greedy choices on the four held-out sessions. Equal choices share one grade. For repeat training runs omit `--verify` and its bank arguments, use a fresh output directory and run on CPU. Keep test results out of tuning. The replay command merges the adapter in memory for one forward pass. The original weights on disk stay unchanged.

Watch `policy/expected_sol`, `policy/pass_probability`, `policy/entropy`, `policy/kl_to_base`, `threads/*` and `batch/grad_norm`. The `batch/*` metrics describe the samples that produced each update. The `policy/*` metrics describe the resulting distribution, starting at update zero. A useful next exercise is to generate a short missing CUDA reduction with on-policy rollouts, grade groups on identical training inputs and update adapters on generated tokens. Expand to full coding episodes once sampled groups regularly contain both passes and failures.

## Collect and grade

The first pair of commands measures one pre-training attempt per task. The next pair collects four independent episodes for one training task. Use fresh output directories for new attempts. Hold the seed fixed within a group and change it between training updates. Only use `test` for evaluation.

```bash
sample=(sample --tasks "$RUN/tasks" --binary "$OPENCODE" --start-qwen "$HUB" --steps 18 --seconds 1200)
grade=(grade "${bank[@]}" --commitment "$(cat "$RUN/commitment")")
"${gpu[@]}" "${pilot[@]}" "${sample[@]}" --jobs 10 --out "$RUN/plain"
"${gpu[@]}" "${pilot[@]}" "${grade[@]}" --samples "$RUN/plain" --split test --out "$RUN/test"

group=(--key minilm_l6.bl1x32.embed --group-size 4)
"${gpu[@]}" "${pilot[@]}" "${sample[@]}" "${group[@]}" --jobs 4 --record-tokens --disable-thinking --out "$RUN/train-01"
"${gpu[@]}" "${pilot[@]}" "${grade[@]}" "${group[@]}" --samples "$RUN/train-01" --split train --seed 47 --out "$RUN/rewards-01"
```

The launcher starts and stops a local vLLM server. To reuse a trainer's existing server on the same host, replace `--start-qwen "$HUB"` with `--service CONTAINER --policy MODEL --policy-revision CHECKPOINT_ID`. The operator supplies that revision. Serve one immutable policy throughout the batch on loopback port 8000 with Docker networking disabled. OpenCode advertises a 49,152-token context. The launcher reserves 98,304 tokens on the server to accommodate large tool results arriving before transcript compaction. The recorder requires vLLM streaming token IDs, usage and log probabilities. The default retains the model's thinking mode. The optional switch uses the native Qwen chat template via the recorder.

A single rollout writes `TASK/result.json`. Grouped runs write `TASK/0/result.json` through `TASK/N-1/result.json` and `TASK/group.json`. Each complete recorded training episode has a private `trajectory.json`. For each turn concatenate `prompt_ids` and `response_ids`. Apply `loss_mask` to that sequence, shifting it along with next-token labels as required by the trainer. The returned `logprobs` cover response tokens only. Prompts include tool observations and are masked. Do not concatenate repeated prompts across turns. Apply the episode reward once. A group uses the population standard deviation to normalize rewards across members graded sequentially on the same GPU, task, profile and pair of hidden sessions. Consume only `ready` groups. Skip `flat` groups and resample `incomplete` groups. Retain the accounting for both. The environment supplies rollouts and rewards. The caller owns policy updates and checkpoint synchronization.

For an easier training exercise, supply an instructor-created, incomplete `step.cu` with marked TODOs and a matching `launch.json`. Export a separate pack with `export --key KEY --starter DIR` and the usual bank and output arguments. OpenCode starts with both files in its working directory. The same full-model verifier grades the result. The sample records the assistance and the grader rejects it on the test split. Never include a solution or held-out fixture in a standard task pack.

For direct integration, instantiate [MegakernelEnv](../../scripts/megakernel_step/v2/rl/env.py) with the key, bank root, hub, `commitment=profiles[key]` from the trusted profile set and `split="train"`. Call `reset(seed, workspace)` to export the task into a fresh directory, then `step(solution, private=evidence_path)` once. The return value contains status, reward and done. The CLI also accepts `--solution DIR --key KEY` in place of `--samples` for verifier controls.

## Submission and reward

The agent sees a read-only task pack, a writable scratch directory, the CUDA compiler and the local policy. The pack contains a brief, model configuration, modeling source when available, the resolved specification, indexed tensor tables, a launch configuration template and one public example. Hardware notes can be added in [the exporter](../../scripts/megakernel_step/v2/rl/suite.py) before it hashes the assets. The agent has no GPU or access to the private bank. It submits two files.

Both launch policies allow up to **64 GiB** of GPU scratch per step on one GB300. Set `scratch_bytes` to the required size. Scratch is allocated once, zeroed before timing each step and shared across the launches of that step. Use 64-bit arithmetic for large offsets. This is separate from the editing container's CPU memory and filesystem. Regenerate existing packs in a new directory so `TASK.md`, `spec.json` and the verifier agree. Earlier packs inherited the catalog's 20 GiB and B200 in `spec.json` while the pilot verifier enforced 2 GiB. The underlying numerical fixtures and sealed SOL profiles are unchanged.

The default `--launch-policy single` uses the following interface.

* `step.cu` defines `extern "C" __global__ void step(void **t)`. The device pointer array follows `tensors.json` and `indices.tsv` in order. It contains inputs, outputs, state, checkpoint weights and one zeroed scratch region. The verifier runs no submitted host or Python code.
* `launch.json` specifies integer `blocks`, `threads`, `shared_bytes`, `scratch_bytes` and boolean `cooperative`. A cooperative launch with zero blocks uses the maximum resident grid. Each file has a 1 MiB limit.

To allow multiple kernels, set **`--launch-policy sequence` on both `export` and `grade`**, using separate task, sample and reward directories. OpenCode reads the policy from the exported template. For Python, pass `launch_policy="sequence"` to `MegakernelEnv`. The chosen policy is part of each record. A training group must use a single policy. Existing single-kernel submissions also work in sequence mode.

Example of a two-kernel `launch.json` in sequence mode

```json
{
  "scratch_bytes": 4096,
  "kernels": [
    {"name": "partial", "blocks": 16, "threads": 256},
    {"name": "finish", "blocks": 1, "threads": 128, "arg": 0}
  ]
}
```

Define `extern "C" __global__ void partial(void **t)` and `extern "C" __global__ void finish(void **t, int arg)` in `step.cu`. The optional signed 32-bit `arg` supports calling the same kernel for several layers or operations. Each entry can override `shared_bytes` (default 0) and `cooperative` (default false). The trusted host binds the functions once. It dispatches the entire nonempty list in order on one stream with a shared pointer table and scratch space. Scratch is zeroed before each step. Timing includes every launch and final synchronization. There is no kernel-count penalty or bonus. The usual file size, memory, timeout and audit limits apply. Keep results for the two policies separate.

The screened [accuracy gate](provisioning.md#screening-and-replay) fits six sessions. Two validation sessions exercise controls. Training draws two sessions without replacement from six per task or three for vision. All four test sessions are held out. The verifier checks output values against FP32 captures, exact discrete codes, all new KV rows and byte preservation of protected state. The decoder also runs with remapped physical pages. Each timed repetition restores starting state, poisons outputs and clears scratch. Outputs and state must be bitwise repeatable. Inputs, weights and the pointer table must remain unchanged. CUPTI checks the exact declared launch count for every measured or correctness call.

Missing, invalid, timed-out, noncompiling, incorrect or failed device submissions earn zero. Compilation has a 90-second limit. The worker allows 120 seconds per exchange and 600 seconds overall. Service errors, missing evidence, drift and audit failures require investigation. Exclude these from policy statistics. A timed-out coding episode has no complete action trajectory. Only development and compile errors expose diagnostics. Never forward private logs, example identities or captured tokens to a policy.

### Speed-of-light reward

The pilot uses `sol.gb300.v1`. Every scored call must first pass correctness and the launch audit. The [private reference trace](../../scripts/megakernel_step/v2/rl/trace.py) counts logical work for the pinned model and input. The [memory model](../../scripts/megakernel_step/v2/rl/traffic.py) counts bytes under a streaming assumption. The [reward implementation](../../scripts/megakernel_step/v2/rl/sol.py) applies the [V2 roofline](../megakernel-bundles-v2.md#speed-of-light-sol) to each step.

```text
sol_seconds = max((weight_bytes + io_bytes + kv_bytes) / 8e12,
                  dense_bf16_flops / 2.5e15,
                  fp32_equivalent_flops / 80e12)
raw_efficiency = sol_seconds / median_step_seconds
step_credit = min(1, raw_efficiency)
reward = geometric_mean(step_credit over all graded calls)
```

These rates use the individual GB300 column in the [Blackwell Ultra datasheet](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet?lx=AJq6FY). The [NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) report sparse Tensor Core throughput. The profile uses half that per-GPU rate for dense BF16. FP32 uses the scalar peak with TF32 disabled. Eager timings remain available for diagnostics and have no influence on the credit.

Each step uses its own median of 30 synchronized measurements after five warmups. For two SmolLM2 training sessions this yields 16 ratios, one for each of the eight successive calls per session. A submission that takes four times the estimated SOL time on every step earns 0.25. Data transfer, verification, page remapping checks and state restoration stay outside the timing window. Private evidence retains each uncapped value in `sol_efficiency` and sets `sol_review` if any exceeds 1. Investigate these outliers before comparing runs.

The profile assumes one streaming read of active checkpoint tensors in their stored dtypes. It counts only the requested tower or codec direction, distinct embedding and codebook rows for lookups, full active tables for searches, and one copy of a tied LM head. Each paged step reads distinct live physical KV rows and writes the new rows. Unused pages, scratch and avoidable intermediates receive no credit. Right-padded embeddings use the valid prefix for compute. A multiply-add counts as two operations. Attention follows the allowed query-key pairs. The trace also handles grouped and transposed convolution, recurrent matrices, codebook search and the AST log-mel front end.

This is a performance model for training. Direct convolution, scalar equivalents for reductions and nonlinearities, streaming weights and ideal overlap are approximations. Cache residency, different algorithms and precision choices can exceed estimates. The ratio estimates efficiency under these assumptions and cannot measure actual GPU utilization. Changes to reference operations, rates or accounting require a new scheme and fresh profiles. Unknown operations, unexpected layer counts, missing calls or mismatched devices stop grading. Keep worker images and hardware fixed. Use isolated, disposable GPU workers with operator-controlled images and data. Docker and the launch checks alone do not certify hostile CUDA code as safe.

### Updating an existing bank

Keep a copy of the old `profiles.json` and commitment for reproducibility. With the original baselines and fixture bank, run the `sol`, `seal` and `export` commands above, using a fresh export directory. Each sealed profile commits to all call costs, hardware rates, the scheme and the prior baseline digest, which binds the gate, checkpoint and tensor table. The `reward_scheme` field identifies the scheme in grading records and training trajectories. The group reducer rejects older reward schemes. For a verified submission, rescore its original ordered timing samples only after matching the old profile digest to the new profile's `baseline` field and checking the recorded accuracy and launch evidence.

In the 20-task GB300 pilot, two independent traces matched across all 211 graded sessions and 288 individual steps. The first SmolLM2 step has a modeled time of 174.15 microseconds, rising to 174.44 microseconds by step eight. The 32-token Qwen3 embedding is bandwidth limited at about 110.12 microseconds. The 512-token embedding is compute limited at 192.44 microseconds. These numbers describe the frozen examples and model assumptions.

## GB300 pilot measurements

The published capture command was rerun in a separate empty directory. All 20 contracts, corpus hash commitments and fitted bounds matched. Across the 371 sessions, 120 fit the limits, 40 validated them, 20 were public examples, 111 were available for training and 80 were held out. The measured eager path passed all 211 development, training and test sessions.

All 20 intentionally faulty CUDA submissions compiled and earned zero. The verifier rejected 19 wrong outputs and a protected cache write on the decoder. A separate working decoder passed all four test sessions with a worst error-to-limit ratio of 0.8325 and 1,192 audited launches including the remapping check, warmups and repeats. Reruns of that control had medians near 4.8 and 11.9 ms on different allocations. Compare candidates on one allocation and treat small timing differences as noise.

### Unmodified Qwen4 and OpenCode

Each pass used one attempt per task, an OpenCode step setting of 18, 1,200 seconds, up to 12,288 generated tokens per turn and ten concurrent sessions per server. No weight update or repair based on test feedback occurred. OpenCode can record additional turns during compaction. The default run used one server. The second pass used two servers with ten tasks each and disabled thinking through the token recorder. It also included the compact tensor index, updated task wording and ripgrep. The default run had some failed search calls because ripgrep was unavailable. The comparison cannot isolate the effect of thinking mode.

| Pass | Attempts | Timed out | Ended without a file pair | Submitted | Compiled | Excluded | Passed / scored |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default thinking | 20 | 17 | 3 | 0 | 0 | 0 | 0 / 20 |
| Thinking disabled | 20 | 1 | 9 | 3 | 2 | 7 | 0 / 13 |

Compiled is a subset of submitted. Mean reward was zero in both passes. In the first pass, the three sessions ending early reached the response length limit. In the second, the one-second EnCodec encoder returned incorrect discrete codes, the 32-token Qwen3 embedding kernel encountered an illegal memory access and the VibeVoice encoder used an invalid launch configuration. Two file pairs recovered from excluded sessions were checked separately. Neither passed.

Both passes used a 49,152-token server limit. Seven thinking-disabled sessions exited with context overflow and were excluded. One timeout in each pass also logged a context error before reaching the wall limit. The current launcher keeps OpenCode's advertised budget and provides extra room on the server for large tool results. A separate probe succeeded with 64,025 input tokens. The release packs also include a copyable launch configuration and a revised prompt. The table predates these fixes. A single attempt per task with these budgets only characterizes this setup.

### Paired launch-policy experiment

The unmodified `Qwen/Qwen4-35B-A3B` policy used OpenCode with thinking disabled and no starter code. Each of ten tasks had one attempt per policy, with both attempts on the same model server. The two servers each ran five pairs concurrently. Each attempt had an 18-step setting and a 1,200-second budget. The agent could compile but had no GPU feedback. The grader used the training split, seed 1337, two sessions per task and the same sealed GB300 SOL profiles for both policies. For each task only the launch instructions, template and launch limit differed between packs.

The tasks were SmolLM2 paged decode, MiniLM and Qwen3 embedding at 32 tokens, DINOv2 at 224 pixels, AST at ten seconds, EnCodec encode and decode, and Mimi, DAC and VibeVoice decode. All codec clips used the one-second shape.

| Launch policy | Missing file pair | Coding timeout | Submitted in time | Compiled | Passed | Mean SOL reward |
|---|---:|---:|---:|---:|---:|---:|
| Single | 9 | 0 | 1 | 1 | 0/10 | 0 |
| Sequence | 8 | 1 | 1 | 1 | 0/10 | 0 |

Single-launch MiniLM compiled and failed at launch with CUDA error 701 (insufficient resources). Sequence-mode DINOv2 declared one kernel, compiled and reached the 120-second GPU execution timeout. Neither submission was rejected for kernel count.

Two extra checks were excluded from the scores. The incomplete single-launch Mimi submission used a zero-fill kernel. Providing the missing launch file from its task template allowed compilation, then it failed correctness. The sequence-mode MiniLM attempt reached the coding deadline with both files on disk. Its plan declared one kernel with an integer argument, while the implementation accepted only the pointer table. It compiled and failed at runtime.

The extra freedom yielded no reward in these attempts. Qwen4 never submitted a multiple-kernel plan. This experiment measures the effect of offering the option under this budget. It does not estimate how fast a correct Qwen4 sequence could run.

A separate two-kernel MiniLM control passed both training sessions, with 148 audited launches across all calls and a reward of 0.0364 on a repeat run. The same plan was rejected under the single-launch policy. A three-launch version also passed with 222 audited launches. These controls check that the grader accepts multi-kernel work. They are excluded from Qwen4 statistics.

### Separate training checks

A from-scratch MiniLM episode with thinking disabled used all 18 steps without submitting. Its 8,819 generated tokens each had a matching log probability and an active loss-mask position. Its training reward was zero.

A private completion exercise removed both warp-wide reductions from a working SmolLM2 decoder. Two independent Qwen attempts with a ten-step limit compiled. On the same two training sessions one passed 600 audited launches and earned 0.85065 under the original eager-relative reward. The other failed numerical correctness and earned zero. Regrading both submissions on a GB300 with the same training seed produced SOL rewards of 0.03665 and 0. The normalized advantages remained +1 and −1, with identical recorded training tokens. This demonstrates a complete training group on a smaller coding problem. Neither attempt contributes to the held-out results.

### One-token overfit result

On a working MiniLM kernel, 128, 256, 384, 512 and 640 threads passed both training sessions. The three larger launches failed at runtime. The unmodified policy already chose 384 threads greedily. At temperature 2, the adapter reduced the sampling probability of failed launches. Each row used 40 batches of 64 samples with eight cached grades. The seeds change sampling only.

| Policy | Updates with nonconstant reward | Pass probability | Expected SOL | Probability of 384 threads |
|---|---:|---:|---:|---:|
| Base | 0 | 89.3321% | 0.0000448605 | 59.6922% |
| Seed 1337 | 23 | 99.9968% | 0.0000505316 | 99.7849% |
| Seed 1338 | 22 | 99.9907% | 0.0000505295 | 99.9058% |
| Seed 1339 | 23 | 99.9925% | 0.0000505301 | 99.8596% |

All four held-out sessions passed for the original 256-thread submission and the shared 384-thread greedy choice. Their respective median times were 372.02 ms and 368.38 ms on the verification GPU. A separate allocation measured 172.09 ms and 171.41 ms for the same pair. Compare timings within an allocation. The base and trained greedy policies used identical code and launch settings. These results establish a working update loop for a constrained decision. They give no evidence of improved code generation.
