# Megakernel step tasks

A step task measures one forward step of a model as a function over tensors the harness owns,
not a server. This is the MegaBench contract (`build(case) -> run(inputs)`), applied to real
checkpoints and run through HLS's stages unchanged. Whole-server behaviour is out of scope:
scheduling, batching policy, the wire and prefix reuse.

## The contract (`hls.step`)

The submission is a `step.py` exporting:

```python
def build(spec: dict, weights: dict[str, Tensor], tensors: dict[str, Tensor]) -> Callable[[str], None]
```

The harness's process imports it once and calls `build` untimed. `build` may compile kernels,
allocate its own workspace and capture graphs. For each call, the harness then:

1. writes the inputs into `tensors` in place;
2. synchronizes the device;
3. calls `step(op)`;
4. synchronizes the device again and reads the outputs.

The step time is the wall time between the two synchronizations. Every harness tensor keeps its
address for the life of the process, so pointers captured in `build` stay valid.

**How it fits HLS.** The served process is the harness's *step host*
(`tasks/megakernels/servers/step_host.py`), behind an ordinary request/response contract
(`StepContract`). Because of that, the deploy, drive and verify stages needed no change.

- **What travels over HTTP.** A request names a call: session, step, op, and the seed its inputs
  are drawn from. A reply carries the outputs the gate compares, plus `step_ms` and the step's
  `CLOCK_MONOTONIC` window.
- **How the host gets started.** The submission's `server.py` must be the stub `SERVER_STUB`,
  byte for byte. The rule is `AgentProducerSpec.fixed_files` and the package stage checks it. The
  stub runs the host from the task image (`/opt/hls-step/step_host.py`), and the host imports
  `/workspace/step.py`.
- **How it is scored.** `StepLatencySLO` prices `step_ms / budget`, not the HTTP round trip.

Core changes:

| File | Change |
|---|---|
| `src/hls/step/` | protocol, contract, SLO |
| `SubmissionContract.fixed_files` | new field |
| `AgentProducerSpec.fixed_files` | new field |
| package stage | `fixed_files` param |

The new key is left out of stage params when empty, so existing tasks' plans don't change.

## The LLM step (`tasks/megakernels/servers/unit_llm_step.py`)

The tensors are transformers 5.13.1's own layouts, the agent layer's version:

- **Weights:** `model.named_parameters()`.
- **State:** `StaticCache(config, max_cache_len)`, flattened to `state.<layer>.<attribute>`. This
  covers full attention, sliding window rings, linear-attention and mamba states, and the
  counters.
- **Inputs:** `input_ids [b, q]` and `cache_position [q]`.
- **Output:** `logits [b, vocab]`.

Generality comes from transformers' model code: it defines what the state means, and the step is
whatever the model's forward computes on these tensors. A CPU check confirmed that the static
cache plus the harness's flattening reproduce full-sequence logits to 1e-7 for:

- dense (qwen3, llama, mistral);
- MoE (qwen3_moe);
- sliding window (gemma3);
- linear attention (qwen3_next).

transformers 5.27 can't be the agent layer: it depends on `kernels`, which HLS's deny list names.

**A session:**

1. `setup`: the harness runs this alone, unscored. It prefills `L` random tokens per row with the
   model's own forward at the checkpoint's precision.
2. Then either `STEPS = 8` decode steps or one prefill step. Each is drawn from the session seed
   and step index, as teacher forcing on random tokens.

The verify role's reference runs the same unit in variant `reference`, which replays each
session from its own setup:

- **Precision.** It computes in float32 on the checkpoint's own weights (`upcast`). Each decoder
  layer's parameters are upcast only for the length of that layer's forward. The cache is float32
  and TF32 is off.
- **Prefill.** It runs in chunks and in row groups, each group through its own cache whose rows are
  copied in afterwards. That bounds memory, including transformers' torch scan for mamba layers,
  which materializes chunk-squared tensors per row.

**What a reply carries:**

- the full logits of `FULL_ROWS = 4` seeded rows;
- every row's log-sum-exp;
- every row's top-8 logits, sorted (values only, so a near-tie in order can't fail).

Each output is compared with `TensorToleranceVerifier` at two levels:

- **Per call:** within 4x the worst disagreement calibration saw (gross errors).
- **Per run:** the mean relative L2 error over all of the run's calls must stay within 2x the
  calibrated mean. This is `Tolerance.mean_rel_l2`, new in `hls.tensor`.

The mean bar is what catches a precision cut. Measured on Qwen3-0.6B decode (b=8, 1,024 cached
tokens, 8 steps), against the float32 reference:

| | rel L2 mean | rel L2 max | KL mean | top-1 agreement |
|---|---|---|---|---|
| bf16 (transformers' forward), random tokens | 0.018 | 0.032 | 5.0e-4 | 0.97 |
| decoder weights rounded through fp8, random tokens | 0.088 | 0.141 | 9.4e-3 | 0.84 |
| a middle layer skipped, random tokens | 0.216 | 0.403 | 7.6e-2 | 0.64 |
| bf16, natural text | 0.016 | 0.037 | 1.0e-3 | 0.97 |
| fp8 weights, natural text | 0.062 | 0.127 | 1.2e-2 | 0.91 |

With a per-call bar of 4x the worst bf16 case (0.13), the fp8 weights pass. The mean bar at 2x
(0.036) fails them. Random and natural tokens give the same separation, so random tokens are
enough.

**Baseline:** the unit in variant `baseline`. It is transformers' forward on the same tensors,
captured in one CUDA graph. It runs eagerly when a cache layer keeps host-side counters (sliding
layers), because a graph can't advance them.

The baseline is weak. On a static cache, transformers' SDPA path expands grouped KV heads over the
whole cache in every layer: on Qwen3-0.6B decode at b=8, L=2k, 56 copies of about 74 µs each make
8.5 ms of the step. Scores against it are therefore large.

The host runs one untimed warm-up session before serving. The baseline captures its graph there,
and a submission's lazy compilation happens there.

## Bundles

`step_<serve config>` is created for every plain decode or prefill serve config whose model meets
all of these:

- transformers 5.13.1 loads it unquantized;
- no draft model, adapter or quantized variant;
- not a diffusion or encoder-decoder LM.

That gives 430 bundles across 52 models. Each one waits for its model's tolerances in
`common/step_tolerances.json`, which `scripts/megakernel_step/calibrate.py` writes:

- **Equivalence:** the model's `StaticCache` path is checked against one cacheless forward, both
  chunked and whole. If the whole prefill differs, the model is rejected. If only the chunked one
  differs, the model is prefilled whole (`whole_prefill`, e.g. LFM2's conv layers).
- **Tolerance:** the baseline vs the float32 reference on up to three shapes per op (smallest,
  longest, widest), 2 sessions each. Per call, margin 4 on the worst case; per run, margin 2 on the
  mean.
- **Controls:** the same baseline with one middle layer skipped, and with every decoder weight
  rounded through fp8, must each fail the run as the verifier judges it.
- **Reproducibility:** the baseline must reproduce its own outputs.

Single-GPU bundles only, so far: the host places every tensor on one GPU. A bundle whose weights
plus state exceed 150 GiB waits as well.

`scripts/megakernel_step/smoke.py` serves a submission and the baseline through the host over
HTTP, compares every step with the reference and prints the step times.

## Resuming calibration

Run the sweep from the repository root in the calibration environment described in
`scripts/megakernel_step/calibrate.py`. Preview the queue before reserving a GPU.

```sh
python scripts/megakernel_step/sweep.py --dry-run
# Limit the run to selected models by repeating --model.
python scripts/megakernel_step/sweep.py --model smollm2_360m --model ernie45_03b
# Run the remaining queue.
python scripts/megakernel_step/sweep.py
```

The sweep selects single-GPU step configurations whose only missing prerequisite is
calibration, plus eligible configurations missing from the results file. It skips gated
and unknown-access checkpoints unless you pass `--include-gated`. Each operation runs in a fresh
process. If a worker crashes, the sweep records its exit code and continues. If the scheduler
stops the entire job, rerun the same command to pick up the first unfinished operation.
An unsuccessful operation makes the overall command exit nonzero. Inspect `_rejected` and the worker logs.
Use `--retry-rejected` to revisit failures, including previously failed equivalence checks.
Accepted operations are skipped even on retries.

Results replace `tasks/megakernels/common/step_tolerances.json` atomically after each operation.
Use one writer per file. For a separate trial, pass `--out PATH` on every invocation.
A new file starts from the repository tolerances. After reviewing the results and updating
the repository tolerances, regenerate and check the task modules.

```sh
python scripts/generate_megakernel_tasks.py
python scripts/generate_megakernel_tasks.py --check
python -m pytest tasks/megakernels/common/tests/test_step_sweep.py tasks/megakernels/common/tests/test_step.py
```

## Open items

- **Multi-GPU steps.** Placing weights and state across GPUs, and giving `build` the device map.
- **Quantized checkpoints.** The harness would hand over the packed weights as stored.
- **Draft or verify steps** for speculative decoding.
- **Models only transformers 5.27 knows.** These need a deny-list exception for `kernels`, or a
  layer without it.
- **Launch audit.** The host reports each step's window. The audit's kernel counts are not yet
  graded in any HLS stage, as for every kind.
- **Trust.** The step runs in the host's process, so its code could tamper with the clock or the
  sampled outputs. MegaBench accepts the same exposure. The reference and the gate run in the
  verify role, outside that process.

## Calibration status on 2026-12-12

The registry has 93 ready step tasks across 12 models. The five models below added 39
configurations. Decode and prefill both passed cache equivalence, baseline reproducibility
and both negative controls with two seeded sessions on NVIDIA GB300 using torch 2.11.0
and transformers 5.13.1. The target hardware for these bundles remains B200. Timing and
launch-budget enforcement on the target hardware remain unverified.

| Model | Newly ready configurations |
|---|---:|
| `ernie45_03b` | 10 |
| `smollm2_360m` | 6 |
| `granite31_1b_a400m` | 10 |
| `qwen3_8b` | 8 |
| `qwen3_32b` | 5 |

The default sweep still lists 33 eligible ungated models (66 operations). It skips
previously rejected operations unless explicitly retried. The run-wide mean-error check
was necessary to reject the FP8 control for both Qwen3 decode runs.

## Earlier results on 2026-12-11

**Calibrated** (`common/step_tolerances.json`), giving 54 ready step tasks:

| Model | Ops accepted | Note |
|---|---|---|
| qwen3_06b | decode, prefill | GPU smoke through the host passed: naive submission 16.6 ms, baseline 8.6 ms (b8, 2k) |
| lfm25_350m | decode, prefill | `whole_prefill` (conv layers) |
| qwen35_08b | decode, prefill | |
| smollm3_3b | decode, prefill | |
| qwen3_30b_a3b | decode, prefill | MoE: loose bars (per call 1.54, mean 0.147) |
| phi4_mini | decode | prefill rejected (large disagreement) |
| deepseek_v2_lite | prefill | decode rejected (OOM) |

**Rejected or not run:**

- falcon_mamba_7b: fails equivalence (4.49).
- granite40_h_1b: prefill OOMs in the baseline step; decode rejected.
- rwkv7_7b: crashes (`geqrf_cuda` in bf16), not recorded.
- The other ~36 non-gated models haven't been calibrated yet.
- Gated models need an HF token.

**Tests:**

- Step-related tests pass (126 passed, 1 skipped).
- The full suite was stopped at about 10% when the work paused. Failures seen so far:
  - `tests/instances/test_published_identity.py`: the megakernel tasks have no golden files. HEAD has none either (0 committed), so this predates the step work. It wasn't confirmed by a HEAD run, which was stopped.
  - `test_exec_server` oom_score.
  - `test_committed_fingerprints[multimodal_asr]`.
  - The no-provision-peak test, which is pre-existing on HEAD.

**Next:**

- Finish the full suite and compare it with HEAD.
- Calibrate the remaining models (background partition).
- Support recurrent and SSM models.
- Write a stronger baseline (GQA-aware attention rather than `repeat_kv`).
- Decide whether to retire the serve bundles.
