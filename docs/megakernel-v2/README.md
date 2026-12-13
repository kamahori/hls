# Megakernel V2 design catalog

[Operation boundaries and grading](../megakernel-bundles-v2.md) · [All models](catalog/) · [Standalone example](../megakernel-bundle-example.json) · [JSON schema](design.schema.json) · [Compiler](../../scripts/megakernel_step/v2/)

Every source entry has a V2 design. There are **1,725 candidate steps for 244 models and 42 operations**. Of these, 1,295 declare mutable state and 85 use multiple ranks. These are designs. Only the screened pilot below has an end-to-end CUDA evaluator.

The [offline provisioner](provisioning.md) plans captures for every operation. It uses real input data, held-out runs and injected faults to check the accuracy gate. The guide lists which models have built-in adapters and which still need a trusted capture provider.

The [OpenCode RL pilot](rl.md) runs 20 screened tasks on GB300. It supports token-level training records, grouped sampling, hidden-input CUDA grading and a held-out evaluation of the unmodified Qwen4 policy.

## Find a task

Edit [one source file per model](../../tasks/megakernels/models/). Each file provides checkpoint facts, default hardware and a `configs` map. Each configuration declares its `units`, axes and any weight or hardware overrides. The compiler expands these into one design per unit. Historical names in `alias` preserve the identity of existing profiles and never create extra tasks.

Each generated [catalog](catalog/) file holds a `shared` object and a `cases` map. Combine the two disjoint sets of top-level fields to get one complete source descriptor. The key is `MODEL.CONFIG.UNIT`. The `sources` field includes the original source IDs. For example, [Qwen3-8B](catalog/qwen3_8b.json) contains BF16, AWQ, FP8 and NVFP4 variants plus proposal and verification. [Qwen3.5-0.8B](catalog/qwen35_08b.json) combines paged and linear state. [Granite](catalog/granite40_h_1b.json) combines attention and Mamba. [Parakeet](catalog/parakeet_tdt_06b.json) separates the encoder and join. [Mimi](catalog/mimi.json) has window and streaming codec boundaries.

Run these commands from the repository root with its Python dependencies installed.

```sh
python -m scripts.megakernel_step.v2 --check
python -m scripts.megakernel_step.v2 --show qwen3_8b.bf16_b8_s2k.decode
python -m scripts.megakernel_step.v2 --show qwen3_8b.awq_b1_s2k.decode
python -m scripts.megakernel_step.v2 --export ../megakernel-v2
```

The exporter writes `MODEL/MODEL.CONFIG.UNIT/{bundle.json,AGENT.md,assets.json,references/}`. The [hardware folder](references/hardware/B200/) accepts additional Markdown. The [model notes](references/models/) are selected by model and weight format. Each note must name the exact pinned revision. The exporter hashes the bytes of every supplied file with SHA-256. Include the exact rendered brief and asset manifest in run provenance. Never include secret fixtures in the agent workspace. Use `--write` after intentional source changes and review the generated diff. The compiler runs offline. It imports the existing codec and vision shape definitions.

### Export the six pilot cases with concrete shapes

The [pilot bindings](pilot-bindings.json) cover SmolLM2-360M decode at batches one and eight, its 8K prefill, Qwen3-8B-AWQ decode, and Qwen3.5-0.8B hybrid decode at batches one and eight. Run the following in a separate output directory.

```sh
python -m scripts.megakernel_step.v2 --export ../pilot-packs --bindings docs/megakernel-v2/pilot-bindings.json
```

The optional file maps each selected design key to its required symbols. The exporter keeps the source in `bundle.json`, supplies the structural build dictionary in `spec.json`, and includes the latter in the asset hashes. The rendered tensor table uses the bound dimensions. The loader still needs the pinned weights, a reference graph, fixtures, calibration and hardware evidence. Supplying shapes does not change eligibility.

For the AWQ pilot use the actual packed GEMM weight tensors with group size 128, the stored zero points and scales, and the checkpoint's column permutation. For Qwen3.5 the three history columns are the latest three inputs to a width-four causal convolution. An adapter for a native four-column buffer can discard its oldest column after each call. Check the FP32 matrix state independently of the BF16 history and paged KV. When using the inactive-row probe, place an empty interval in the middle as well as at the end of the batch. Keep padding destinations at -1.

## What is fixed

- One resident operation per call. The Python entry point binds the four maps and returns a zero-argument callable. Implementation languages are unrestricted within the toolchain. Python is the binding for this design. A separately implemented native adapter must preserve the same ABI and measurement boundary.
- The harness allocates disjoint, contiguous row-major logical tensors unless the resolved layout explicitly declares physical padding, sharding, strides or tied read-only aliases. A descriptor gives a dtype followed by positive capacities. `bf16`, `f16`, `f32`, `i32`, `i64`, `u8` and `bool` mean bfloat16, float16, float32, signed integers, byte and Boolean. All index tensors are zero-based. Tensor shapes are global before partitioning. State shapes in the source JSON are per instance. The agent table shows the full logical shape. For each group, pass a flat entry named `GROUP.TENSOR` with a leading `instances` axis even when it equals one. At runtime `layers[i]` maps local instance i to the model layer ID. Use `instances` for the allocation size because the resolved layer list has different semantics from a source range.
- A decode session starts eight tokens short of the context bucket. Each of eight calls appends one token per sequence. Prefill starts empty and selects eight sorted positions per sequence including its last position. Inputs are teacher-forced. Selected positions address packed rows. Text refinement selects eight masked positions per row. These choices do not require generation, sampling or a server.
- Verification uses a four-token causal chain per sequence with a supplied ancestor mask. The harness forks recurrent destinations and reserves provisional pages. It never credits acceptance rate. Proposal uses one draft call. The design widths are 16 for DFlash, seven for DSpark and one for sequential heads. Confirm the proposed width, feature taps, shared weights and state against the pinned head. MTP uses the embedded head. Adapters use per-row scales and remain unmerged.
- Decoder layers with at most 256 new tokens use one token per row. Larger calls use one packed span. The KV axis gives the prior length. The layer computes the post-block residual stream from the supplied branch and residual. For the isolated latent MoE sublayer the router and latent projections are inside the boundary. Fixed-route experts receive IDs and coefficients. A capture must name the exact layer, normalization convention and representation.
- Media lengths and modality axes select fixtures. The agent receives preprocessed inputs as named in the descriptor. For joint streams each row advances one synchronized unit. Prompt conditioning and earlier codebooks are teacher-forced. For image-token guidance, conditional and unconditional rows are both in the batch. Solver axes select one evaluation at an early, middle or late schedule point, stratified across sessions. A rollout never multiplies single-call credit. The resolved graph must declare any additional mandatory heads, streams, padding masks, temporal history and guidance branches. Amend the source design if the checkpoint contradicts its boundary.
- The development session is public. Four independently seeded evaluation sessions use a disjoint split. Commit the generator, ordered input digests, snapshot digests, valid masks and schedule before evaluation. Shape buckets have separate calibration. Probes such as inactive rows, continuation after prefill, reordered slots, boundary crossings and clean scratch are correctness cases. When a probe needs more capacity, allocate a separate bucket. Keep the primary measurement shapes fixed.

## Bindings and readiness

A name starting with `$` is a required binding. The same symbol denotes one value throughout a descriptor. A literal width or dtype is a design choice to verify. No missing value is a wildcard.

| Namespace | Who supplies it | Examples |
|---|---|---|
| `$config` | Immutable checkpoint config and tensor inventory | Vocabulary, head dimensions, recurrent geometry, precision |
| `$fixture` | Versioned fixture builder | Samples, patch counts, actual prefix lengths and query lengths |
| `$layout` | State and partition adapter | Ordered instance-to-layer IDs, instance count, pages and table width |
| `$graph` | Verified reference implementation | Activation encoding, per-layer key transform |

A numeric layer pair is a half-open range in source records. A bound layer list enumerates the physical layer ID per logical invocation, including any repeated applications. A histogram fixes counts only. Resolve any shared storage explicitly. Paged windows use absolute pages, a logical start and a retained prefix. The default pool reserves two guard pages. For a recurrent fork the source and destination indices are distinct with two guards beyond both sets. Expand composite state into named components and check every component. Compression adapters must bind the mapping from logical entries to physical payloads, scales and indices, including write masks. A dense layout cannot stand in for a compressed checkpoint.

The V2 external language and state floating dtype defaults to BF16, with FP32 or FP16 for explicitly declared floating variants and FP32 for recurrent accumulators. The `weights` label selects an encoding family, including mixed or sparse rules. It does not assign that format to every operand. A `$config.precision` value requires an explicit operand map. The reference graph fixes any casts, scale reductions, tie rules, permutations and quantization boundaries. Check the packed variant's actual revision. Five source designs need an explicit quantized artifact or quantizer, covering [MAGI-1](catalog/magi1_45b.json) and [Nemotron Transcribe](catalog/nemotron35_transcribe.json). Two [RFdiffusion](catalog/rfdiffusion.json) records lack an immutable revision. The compiler keeps these blockers visible.

The `requires` array tracks evidence for each transition. [Resolution helpers](../../scripts/megakernel_step/v2/resolution.py) check structural bindings and hash commitments. They cannot certify artifact contents. Implementation, generator, gold, standard and baseline strings are stable identifiers to bind to code digests. They do not imply those implementations exist.

| Transition | Required evidence |
|---|---|
| Resolved | Pinned and accessible tensors, exact graph, fixture commitments, state and rank layouts, capacity check, execution environment and device profile. Reject all unresolved fields and unsupported operations. |
| Validated | Independent FP32 and deployment runs, reviewed per-tensor floors and ceilings, reproducible held-out positives and representative negative controls. |
| Ranked | Validated operator trace and rate profile, measured baseline and trusted launch and synchronization evidence. The eligibility list is frozen per hardware, GPU count and launch track before scoring. |

A design fingerprint excludes UI and source aliases. There are **1,710 distinct design fingerprints**. The 15 repeated entries are equivalent target verifications. Keep all provenance until resolution. Execution IDs additionally commit the real graph, tensors, hardware, software, fixture, cost and error-bound digests. Historical axes are superseded by these commitments. Deduplicate identical execution IDs before freezing denominators. A measured run also records the prompt, implementation under test, trusted evidence, baseline samples, time distribution and memory high-water mark.

## Executable conformance checks

| Module | What to verify |
|---|---|
| [checks.py](../../scripts/megakernel_step/v2/checks.py) | Derive writes from trusted maps, check every protected byte, compare each named output and changed state separately. The last dimension is one vector, so KV has a row per token and head. Check device dtype before converting BF16 values losslessly to FP32 for the CPU oracle. |
| [quantization.py](../../scripts/megakernel_step/v2/quantization.py) | PyTorch examples for affine nibbles, signed ternary, sparse indices, E4M3FN, E2M1, MX and NV scale grids. Use actual stored codes and scales. These examples use low nibbles first, nearest-even saturation, dequantization multipliers and an explicitly supplied scale. Bind any different checkpoint convention separately. |
| [scoring.py](../../scripts/megakernel_step/v2/scoring.py) | Compute attention pairs, shared-resource and interconnect bounds, latency percentiles, capped credit and fixed-denominator aggregation. Incomplete evidence invalidates a run. A recorded launch violation or wrong answer scores zero. An unvalidated cost model yields speedup only. |

Run `python -m pytest -q tasks/megakernels/tests`. The quantization vectors require PyTorch and run on CPU plus CUDA when available. They use no downloaded weights. These tests also exercise reduced fixtures across the catalog. Full-model calibration, isolated GPU evaluation and performance measurement are separate steps.
