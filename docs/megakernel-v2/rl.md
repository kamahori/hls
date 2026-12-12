# Training CUDA megakernels with OpenCode

This pilot runs one coding episode per submission. OpenCode reads a task, edits CUDA and can invoke the compiler. A trusted verifier then grades one inference step at a time and assigns a terminal reward to the episode. The [20 selected tasks](../../scripts/megakernel_step/v2/rl/pilot.json) are a development set. The V1 registry and official scores are unchanged.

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
"${pilot[@]}" seal --root "$RUN/banks" > "$RUN/commitment"
"${pilot[@]}" export "${bank[@]}" --out "$RUN/tasks"
```

Set your Slurm partition and account as appropriate. Place the OpenCode executable at `$OPENCODE` before sampling. The developer controls the trusted commitment file. Store it separately from mutable job output. A failed screening is a hold for investigation. Keep the bounds frozen during evaluation. The CLI accepts repeatable `--key` filters for capture, baseline, export, sample and grade. Sealing requires all 20 profiles.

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

* `step.cu` defines `extern "C" __global__ void step(void **t)`. The device pointer array follows `tensors.json` and `indices.tsv` in order. It contains inputs, outputs, state, checkpoint weights and one zeroed scratch region. The verifier runs no submitted host or Python code.
* `launch.json` specifies integer `blocks`, `threads`, `shared_bytes`, `scratch_bytes` and boolean `cooperative`. A cooperative launch with zero blocks uses the maximum resident grid. Each file has a 1 MiB limit.

The screened [accuracy gate](provisioning.md#screening-and-replay) fits six sessions. Two validation sessions exercise controls. Training draws two sessions without replacement from six per task or three for vision. All four test sessions are held out. The verifier checks output values against FP32 captures, exact discrete codes, all new KV rows and byte preservation of protected state. The decoder also runs with remapped physical pages. Each timed repetition restores starting state, poisons outputs and clears scratch. Outputs and state must be bitwise repeatable. Inputs, weights and the pointer table must remain unchanged. CUPTI checks one kernel launch per measured or correctness call.

Missing, invalid, timed-out, noncompiling, incorrect or failed device submissions earn zero. Compilation has a 90-second limit. The worker allows 120 seconds per exchange and 600 seconds overall. Service errors, missing evidence, drift and audit failures require investigation. Exclude these from policy statistics. A timed-out coding episode has no complete action trajectory. Only development and compile errors expose diagnostics. Never forward private logs, example identities or captured tokens to a policy.

For a correct submission take the geometric mean across sessions of `b / (b + t)`, where `b` and `t` are the matched eager and candidate medians. Equal speed earns 0.5. Both use synchronized wall time, five warmups and thirty timed repeats per call. Data transfer, verification and state restoration are outside the timing window. The decoder baseline assembles the contiguous prefix before timing and includes appending the new rows. AST includes feature extraction. Hardware load and clocks affect the comparison. These development rewards are unsuitable for cross-machine ranking. Use isolated, disposable GPU workers with operator-controlled images and data. Docker and the launch checks alone do not certify hostile CUDA code as safe.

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

### Separate training checks

A from-scratch MiniLM episode with thinking disabled used all 18 steps without submitting. Its 8,819 generated tokens each had a matching log probability and an active loss-mask position. Its training reward was zero.

A private completion exercise removed both warp-wide reductions from a working SmolLM2 decoder. Two independent Qwen attempts with a ten-step limit compiled. On the same two training sessions one passed 600 audited launches and earned 0.85065. The other failed numerical correctness and earned zero. The normalized advantages were +1 and −1. This demonstrates a complete training group on a smaller coding problem. Neither attempt contributes to the held-out results.
