# Megakernel bundles v2

**V2 design specification · 12 December 2026.** A bundle measures one inference operation on resident tensors. The system under test is the implementation of that operation. HLS owns the workload, allocations, reference, clock and verification. Every family uses the same invocation, including media and science. The existing [v1 tasks](megakernel-tasks.md) remain runnable during migration.

[Design catalog and commands](megakernel-v2/README.md) · [All 244 model files](megakernel-v2/catalog/) · [Worked Qwen3 manifest](megakernel-bundle-example.json) · [Migration inventory](megakernel-migration.csv) · [Inventory generator](../scripts/megakernel_step/plan.py)

## What changes

- Retire end-to-end serving from the v2 catalog. Keep tokenization, data loading, page allocation, scheduling, network transport, text sampling and decoding outside measured calls. A model's own encoder, decoder or codec is eligible as an explicitly named operation.
- Choose one boundary per bundle. A token, a block of candidates, a decoder layer, a video chunk and one solver evaluation are different choices. All must produce an observable output or state transition. A sequence of 100 solver calls gives 100 individual timing samples, never a hidden loop inside one call.
- Compare tensors and state to an independent FP32 implementation. Measure latency only for the specified computation. Require at most one kernel launch per participating GPU for the primary track. Register multi-launch work separately for development.
- The planner reads **2,047** source manifests in **17** kinds at `dac8118`. The **430** matched step/serve pairs reduce this to **1,617** source groups. Splitting draft from verification and speech encoding from decoding yields **1,725 candidate operations** across **42 operation names** before semantic deduplication. These counts describe the migration, not runnable v2 tasks.

### Source coverage

| V1 kind | Source bundles | Candidate steps | Migration |
|---|---:|---:|---|
| serve | 823 | 888 | 497 plain decode, 255 prefill, 2 adapter, 4 text refinement, 65 proposal/verification pairs |
| step | 430 | 0 additional | Merge into matching plain workloads and retain both source keys |
| layer | 215 | 215 | 159 full layers and 56 expert blocks |
| asr | 90 | 133 | Split 43 encoder/decoder or encoder/join pairs |
| tts | 114 | 114 | Frame, acoustic refinement or parallel synthesis |
| duplex | 13 | 13 | One simultaneous user/model chunk |
| codec | 60 | 60 | One window or streaming frame |
| audio | 45 | 45 | One acoustic model evaluation, frame or chunk |
| chat | 48 | 48 | 46 multimodal prefills and 2 speech outputs |
| omni | 6 | 6 | One image token or refinement |
| embedding | 18 | 18 | 16 embedding and 2 reranking |
| vision | 22 | 22 | Encoder, detection head, mask or tracking |
| generation | 59 | 59 | One denoising evaluation or streaming video chunk |
| robotics | 36 | 36 | Token, direct action chunk or action refinement |
| science | 31 | 31 | Field, denoiser or energy/force evaluation |
| biology | 27 | 27 | Sequence, structure or autoregressive step |
| timeseries | 10 | 10 | One forecast patch |
| **Total** | **2,047** | **1,725** | **Before deduplicating equivalent steps across variants** |

## One contract

```python
def build(spec, weights, inputs, outputs, state):
    # Compile, bind pointers and allocate declared workspace once.
    def step():
        # Read this call's inputs, write outputs and update declared state.
        ...
    return step
```

All four maps contain named device tensors with stable addresses. Export `build` from `step.py`. Each state entry uses the flat key `GROUP.TENSOR`. Prepend `instances` to the per-instance shape in the descriptor and index by local ordinal, including singleton groups. The resolved `layers` array maps ordinals to model layer IDs. The immutable `spec` dictionary holds dimensions, physical strides, dtypes, devices, layer and group descriptors, precision rules, scratch limit and communication topology. The operation and shape bucket are fixed at build time. Values, lengths, page maps, masks and state can change every call. Live lengths in device memory delimit valid elements within capacity. No host inspection of new requests before the timer starts.

- **Weights** are read-only, pinned by model, revision and logical name. Supply stored packed tensors, scales, zero points, sparsity indices, transforms and auxiliary weights separately. Tied parameters alias once. The harness can shard by rank according to the manifest.
- **Inputs** are read-only. The harness supplies contiguous tensors by default. Explicit strides, padding and view aliases are authoritative. Noise, timesteps, guidance, masks, candidate trees and any stochastic decisions are tensors supplied by the harness. Each fixture has a versioned generator and seed.
- **Outputs** are caller-owned buffers. Fill every required element. The harness invalidates them before each call. Specify valid ranges for ragged or padded outputs and exact lengths. No returned replacement tensors.
- **State** is the sole channel for information between calls. Scratch is private, charged to the workspace cap, and must be safe to discard between calls. Durable weight repacks count against capacity. No precomputation on secret inputs or persistent duplicate cache outside declared state.
- The Python entry point may bind compiled CUDA/C++, Triton, CuTe or other permitted tools. A future native adapter can expose the same descriptors, pointers and stream through `build/step/destroy` with an opaque handle. It must use the same timed boundary. V1 still requires a Python entry point. The agent never writes a v2 HTTP server.
- Default to one process per rank, device tensors local to the rank and a harness-created communicator. Specify replicated, sharded and reduced outputs, weight partition, global token order and allowed peers. All ranks start from a common barrier. Count communication kernels. A host barrier cannot hide an unfinished collective.

### Bundle definition and identity

The [example](megakernel-bundle-example.json) is a source descriptor. The [compiler](../scripts/megakernel_step/v2/compiler.py) generates a source descriptor for each candidate. The trusted resolver must bind its remaining fields to the checkpoint's model config, exact tensor catalog and formulas. Shape shorthand is `[dtype, dim0, ...]`, layer ranges are zero-based and half-open, and names are qualified by group and layer. A resolved descriptor must contain the following.

| Section | Required contents |
|---|---|
| Identity | Schema version, unit and granularity, model and auxiliary checkpoint revisions, layer slice, source aliases, license/access, immutable implementation and environment digests |
| Workload | Generator, input distribution and tensor tree, shape bucket and valid masks, ordered sessions, reset policy, development fixtures, hidden fixture commitments, selected output positions |
| Precision | Per-operand formats and packing, quantization graph, accumulation and epilogue, cache representation and output dtypes |
| State | Groups, physical tensors and strides, logical index maps, allowed writes, update semantics, reset, aliasing and ownership across ranks |
| Accuracy | Gold and standard implementations, per-output row axes, floors, ceilings, relative multipliers, discrete rules and validation evidence |
| Measurement | Device and topology profile, resource caps, warmup/repeat plan, launch budget, timing mode, cost terms, roofline confidence and aggregation weight |
| Agent | Generated contract, hardware notes, development driver, reference code and offline asset digests |

Hash the resolved execution and grading fields together with fixture commitments. Keep aliases, UI prose and historical scores outside the workload hash. Changes to reference, measurement or hardware invalidate comparable results. Publish the exact prompt and environment hash alongside each run. Declare all defaults in the resolved descriptor. Fail resolution on unknown formats, dimensions, missing artifacts, invalid sharding or unsupported state. Never silently substitute dense attention, a different precision or another checkpoint.

## Operation catalog

The CSV names the source keys and operations. A `+` separates independent bundles. Each has a separate invocation, reference and score. Resolve dimensions and model-specific heads from each card, axes and pinned config. Preserve checkpoint variants, conditioning, streams, precision, parallelism and context axes. Normalize v1 concurrency to simultaneous rows. Durations select fixture shapes or history positions. Loop counts select representative early, middle and late timesteps and never multiply one call's credit. Deduplicate identical resolved workloads even when different v1 loops or draft models produce them.

Notation uses B sequences, N new tokens, H hidden width, V vocabulary, K candidates, P selected output rows. Each row specifies the default boundary. Declare any named optional outputs actually required by the checkpoint before publication. Compare pre-sampling values. Teacher-force discrete history from the fixture, including previous codec streams. Freeze causal ordering and mask conventions in the unit.

### Language, layers and retrieval

| Unit | Read → write | State and cost |
|---|---|---|
| `decode` | One token per active sequence, absolute positions → logits [B,V] | Update each layer's state. Count one forward, historical reads and new writes. |
| `prefill` | Packed token spans, prefix lengths → logits [P,V] at supplied positions | Empty or nonempty prefix. Verify all state writes. Count causal pairs and only required output projections. |
| `adapter_decode` | Decode inputs plus pinned adapter and scale → adapted logits | Same state. Declare whether merging is legal. Charge persistent merged storage. |
| `propose` | Prefix features or tokens and draft inputs → one draft forward's logits or features | Separate draft/auxiliary state. One parallel block for block drafters, one token for sequential drafters. |
| `verify_block` | Fixed candidate tokens and ancestor mask → target logits for every candidate | Candidate writes use provisional slots. Acceptance and commit/rollback happen between steps. No credit for acceptance rate. |
| `text_refine` | Canvas IDs, mask and schedule step → logits at prescribed masked positions | No sampling or iterative unmask loop. Charge one masked forward. |
| `decoder_layer` | Packed hidden rows, positions, residuals → updated hidden rows and declared auxiliary outputs | Pin layer index and exact block boundary, including normalization and residual convention. Apply its state rules. |
| `experts` | Hidden rows, expert indices and mixing weights → combined output [N,H] | Fixed routing. Include dispatch, gather and exchange if specified. Count selected experts once per rank for weight traffic. |
| `embed`, `rerank` | IDs, masks, segment offsets or pairs → pooled vectors, declared lexical/late-interaction heads or scores | No autoregressive cache. Count encoder and required pooling/scoring heads. |

A full MoE layer computes its own router. Only `experts` receives fixed routing. For an isolated attention unit, use the same paged contract with Q, K, V input and attention output [N,heads,D]. Keep QKV projection and positional transformation boundaries explicit. This additional granularity has no separate v1 source. Speculative verification with identical candidates, target and masks counts once regardless of draft label.

### Speech, audio and multimodal inputs

| Unit | Read → write | State and cost |
|---|---|---|
| `speech_encode` | Features, lengths, task/language tags → encoder states or non-autoregressive frame logits | One encoder forward including any declared CTC head. For a correction model supply the base hypothesis. |
| `speech_decode`, `transducer_join` | Prior ID and encoder memory or selected acoustic frame → next logits, duration logits if applicable | Self-cache and read-only cross memory, or predictor state. One decoder or predictor/join update. |
| `speech_chunk`, `audio_chunk` | One packed frame/chunk, valid lengths, final mask → frame logits or embeddings and valid lengths | Advance stream history once. Include convolution tails, lookahead and offset. |
| `speech_frame` | Text/conditioning, previous codebooks or latent → next frame's codebook logits or latent parameters | One temporal update including declared depth heads. Teacher-force earlier codebooks. Also covers music and omni talkers. |
| `speech_refine`, `synthesize` | Noisy audio/latent and time → velocity, noise or mask logits. For parallel synthesis, phones, durations and source noise → waveform/mel | One refinement or one feed-forward synthesis. Include only declared heads and valid samples. |
| `duplex_chunk` | User frame, optional video and prior model streams → next text/audio logits or latent heads | Joint stream state. One synchronized chunk, no WebSocket or conversation timing. |
| `codec_encode`, `codec_decode`, `codec_frame` | Waveform → codes/latents, or codes/latents → waveform | Encode or decode one window. Frame mode carries decoder history and overlap buffers. |
| `audio_forward` | Windowed audio/features and masks → embeddings, class/speaker logits or separated samples | One model call. Freeze source order or specify deterministic matching. No downstream clustering. |
| `multimodal_prefill` | Token IDs, normalized pixels/audio/video, placement maps → selected logits or encoder features | Include declared modality encoder and projector. Update decoder cache where applicable. OCR and detection use pre-generation heads. |
| `image_token`, `image_refine` | Conditioning and prior tokens or noisy image latent → logits or latent update | One autoregressive image token or one image-head evaluation. |

### Vision, generation and other domains

| Unit | Read → write | State and cost |
|---|---|---|
| `vision_forward`, `mask`, `track_frame` | Normalized image/video, optional prompt embeddings → features, depth, raw boxes/classes or mask logits | No NMS. Tracking updates object memory and frame offsets. Charge only encoders inside the boundary. |
| `denoise`, `video_chunk` | Latents, timestep, conditioning and optional reference features → noise, velocity or next chunk prediction | One denoiser evaluation. Count both guidance branches when required. For causal video, read and append temporal state. |
| `action_token`, `action_chunk`, `action_refine` | Camera features, observation, instruction, optional action noise/time → token logits, action horizon or vector field | One policy forward or flow evaluation. Keep perception boundaries and history explicit. |
| `field_forward`, `field_update` | Grid, point cloud or observation tensors and forcing → predicted field, embedding or next-time values | One forward or one physical time increment with declared history shift. Include FFT, stencil or graph work. |
| `energy_force` | Positions, cell, types and neighbor indices → energy and forces | Fixed graph. Include force evaluation in the call. Charge derivative work if required. |
| `sequence_forward`, `sequence_refine` | Sequence IDs, masks, optional noisy features → profiles, logits or structural predictions | One sequence forward or masked refinement. Pin a single recycling iteration for iterative predictors. Autoregressive sequences use decode/prefill. |
| `structure_trunk`, `structure_refine` | Residue, pair, coordinate and time tensors → trunk representations or coordinate updates | One trunk pass or one refinement. Compare in fixed coordinates and ordering. Declare any recycle buffers. |
| `forecast` | Context windows, time features and masks → next patch or distribution parameters | One forecast forward. Write declared rolling state, if any. |

## State is part of the output

The harness allocates, populates and resets the pools. The implementation computes the transition. A state descriptor fixes the pre-call view, post-call view and write set per layer, slot and rank. Metadata is device-resident and read-only unless explicitly designated as output. Supply separate page tables per group when lifetimes differ.

**Ragged inputs.** `qo_indptr[B+1]` starts at zero, is monotone and ends at N. Sequence b receives tokens in its half-open interval. `seq_lens[B]` counts valid prior tokens, excluding the new chunk. Absolute positions start at that length unless a position transform is specified. New tokens see the permitted prefix and causal part of their own chunk. Default prefill selects up to eight sorted positions per sequence, always including its last valid position. Padding never becomes context. Give inactive rows an empty packed interval and no writable slots. At fixed capacity, set every `slot_mapping` entry after the live tokens to -1. Ignore the corresponding positions, input IDs and padded outputs. Keep prior lengths and block tables indexed by sequence, even for an empty row.

| Kind | Physical state | Meaning of one call |
|---|---|---|
| Paged KV | Per layer K and V [pages,T,kv_heads,D] by default, optionally HND | Read logical prefix through the table and append one K/V vector per new token per head. Specify pre/post-RoPE, normalization and cache dtype. |
| Sliding window | Window-specific paged table and logical start, or explicit ring with cursor | Read only the permitted recent prefix. Preserve retained entries. Write final window and cursor. Specify sink tokens, eviction and intra-chunk overwrites. |
| MLA | Compressed latent [pages,T,R] and positional key [pages,T,D_rope] | Append compressed values, with checkpoint-defined transforms. Do not silently materialize full K/V as the external interface. Sparse index state is a separate declared tensor. |
| Causal convolution | [slots,channels,history] and optional cursor | Shift or rotate history in documented order, including chunks shorter than history. History is typically kernel width minus one for unit dilation. |
| Recurrent | Per-layer named arrays with a leading slot dimension | Read one initial state and write the final state after all tokens in that sequence. Mamba-2 often uses [slots,heads,head_dim,state_dim]. Linear attention may use [slots,heads,Dk,Dv] plus normalizers. Pin exact orientation and dtype. |
| Stream or cross memory | Typed read-only encoder buffers or per-slot feature, offset, overlap and history tensors | Specify overwrite, append, shift or explicit index update for each tensor. Read-only cross memory cannot change. |

For paged attention, logical position p reads page `block_table[b,p // T]` at offset `p % T`. The table includes already reserved destination pages. A flat `slot_mapping[N]` gives physical token offsets `page*T + offset`. Validate both maps before execution. Use shuffled noncontiguous pages, partially filled pages, distinct sequence lengths and boundary-crossing cases. Share only immutable prefixes. The harness forks a shared tail before writing. Aliasing between live writable destinations is invalid. No address computation on padding sentinels. Reserve unused guard pages.

For recurrent models, `state_indices[B]` selects physical slots independently of batch order. Normal execution updates in place. Forks use separate read and write indices with immutable sources. The harness supplies a fully initialized state for every new sequence and manages snapshot reuse, allocation and rollback outside timing. A hybrid consumes the union of its groups. For Qwen3.5-0.8B that means six full-attention layers with paged KV and eighteen linear-attention layers with convolution and recurrent state. A Mamba hybrid substitutes its own recurrence. Never allocate historical KV for a recurrent-only layer.

**Hybrid example.** With B=2, prefix lengths [15,30], query lengths [2,1] and T=16, use `qo_indptr=[0,2,3]`, `positions=[15,16,30]`, `block_table=[[7,2],[4,6]]` and `state_indices=[9,3]`. Full-attention layers append at physical token slots [127,32,110]. The first sequence crosses a page boundary. Linear or SSM layers read slots 9 and 3, apply two ordered updates and one update respectively, and write those two final states. After swapping batch order on the next call, slot 3 follows the second sequence, now in row zero. A verifier should catch a row-indexed update even when logits happen to agree.

**Verification.** Before timing, snapshot the logical read set and initialize guards. After synchronization compare every new K/V entry at every layer, all updated recurrent and convolution slots, metadata outputs and normal outputs. Check unchanged regions bitwise, including retained prefix, unrelated slots, guards, weights and index maps. Use independent reference-side maps to locate the writes. A trusted device comparison may reduce this to error statistics. Do not accept statistics reported by the submission. Check packed values and scales together when a scale group spans tokens. For partial groups either seal the scale on first write or declare and verify the full affected group's requantization. No silent modification of old values.

Include a follow-up read probe after prefill, a stream reset, reordered rows, page or slot reuse and a continuation after a chunk boundary. For long episodes test both a common initial snapshot (isolates one step) and independent multi-step trajectories (exposes drift). An isolated test must be reproducible with fresh scratch. Keep verification and state restoration outside timing. Benchmark samples use the same validated code and workload distribution, with undisclosed validation interleaved. Account for cache warming when collecting timings.

### Worked call

The example has 36 layers, 8 KV heads and 128 elements per head. Its 8 sequences start with 2,040 tokens each. The first call uses `qo_indptr = [0,1,...,8]` and eight positions equal to 2,040. If the first sequence's logical page 127 maps to physical page 7, its first write is to slot 120 (offset 8), and its eighth to slot 127. The harness checks 36 pairs of K/V writes per sequence on each call, then advances the length. The 1,026 pages include two guards. This fixed-length fixture should be paired with a separate ragged bucket for boundary and reuse tests. The design sets a 20 GiB per-rank workspace limit and uses 16-token pages.

## Precision and correctness

Use the [offline preparation guide](megakernel-v2/provisioning.md) to capture inputs and test whether a gate detects expected mistakes. The experimental `pooled.v1` screen cannot enable ranking or change the public `reference_relative.v1` policy.

**Gold** evaluates the specified graph using FP32 PyTorch with TF32 disabled and fixed reduction, tie and random-input conventions. Upcast the checkpoint values actually provided. Compute from raw inputs or trusted snapshots, never from the submission's results. Allow layerwise loading and chunking if a small-case equivalence test passes. The **standard** implementation uses the specified deployment precision and identical fixtures. Maintain separate versions for mathematical gold, numerical standard and performance baseline. They can share code only after independent validation.

| Format | Required gold behavior |
|---|---|
| BF16, FP16, FP32 | Upcast stored operands, accumulate in FP32, apply prescribed storage casts at state boundaries. |
| AWQ, GPTQ, INT4/INT8 | Decode packing order, sign, group indices, scale and zero convention. Apply actual masks and permutations. |
| FP8, MXFP4, NVFP4 | Decode format-specific codes and scales, including shared exponents or two-level scaling. Pin saturation, rounding, block orientation and exceptional values. |
| Activation or KV quantization | Quantize then dequantize at each declared graph boundary, with specified static/dynamic scale reduction, rounding and accumulator behavior. Quantized cache reads consume the prior stored representation. |
| Ternary, sparse, low rank and adapters | Apply prescribed activation quantization, decode masks and indices, and evaluate factor or adapter paths with the declared scaling and merge rules. |

For example, a weight-only group with affine encoding uses `w = (unpack(q).float() - zero) * scale`. With quantized activations compute `xhat = dequant(quant(x.float()))` before the FP32 matmul. A packed checkpoint's gold never substitutes its uncompressed parent. For dynamic compression of a dense checkpoint pin the quantizer as part of the workload. Separate representation from arithmetic. Accept implementation-specific repacking within the memory cap. Numerical agreement cannot certify actual instruction selection. A native-instruction track would require an additional audit.

**An automatic rule with explicit escape conditions.** Provision gold G and standard S on identical seeded sessions. Compute baseline errors without the candidate A. For each output and mutable state tensor independently, flatten into documented rows and use

```text
e(X,G) = ||X-G||₂ / max(||G||₂, abs_floor * sqrt(numel))
call_limit(i) = max(relative_floor, 4 * e(S_i,G_i))
mean_limit    = max(relative_floor, 2 * mean_i e(S_i,G_i))
row_limit(i)  = max(relative_floor, 4 * quantile_0.999(row_errors(S_i,G_i)))
```

These multipliers are shared V2 defaults. Calculate the quantile by nearest rank. Use every valid row, including a separate row per token and KV head in the example. For a reference of all zeros, require the absolute floor to be positive. Use an explicit absolute floor in that tensor's units and a starting relative floor of 1e-4. Apply the same denominator rule to each row. Reject if a candidate exceeds any call limit, its mean exceeds the mean limit, or more than 0.1% of valid rows in any call exceed the row limit. Give every valid call equal weight within its operation and shape bucket. Empty optional outputs require an explicit empty-case rule. Reject missing or extra outputs, incorrect shapes/dtypes, nonfinite results, invalid masks and unexpected mutations. Check deterministic IDs, indices, lengths and packed codes exactly. For genuine ties publish a deterministic tie breaker or a bounded admissible set derived from gold. Check floating logits before discrete choices where possible.

Before assigning thresholds require a validated ceiling on normalized error for each output family and granularity. If the computed limits exceed it, **hold the bundle for review**. Never widen a limit in response to a submission. Test held-out seeds and an independent conforming implementation, then inject representative errors such as a skipped layer, altered quantization, wrong scale, missing final cache write, corrupted inactive page or wrong recurrent slot. For unstable routing compare router outputs and near-tie choices, or separate a fixed-routing expert task. Preserve the full-router task as pending if it cannot discriminate. V1 tolerances are useful evidence, not v2 thresholds. Cache calibration per fingerprint and rerun when math, fixtures, stack or hardware changes.

## Timing, launch audit and scoring

1. Reset inputs and state, warm the built implementation on disjoint fixtures, then synchronize every participating device. No preprocessing of timed inputs before this barrier.
2. Start a trusted monotonic timer, invoke a single `step()`, wait for all streams and participating devices and stop the timer. Include dispatch and communication. Exclude fixture generation, harness setup, allocations by the harness, oracle and verification. Every call starts with valid state. For repetitions replay full sessions or restore snapshots outside timing.
3. Validate complete per-device activity records. Count actual kernel executions, including graph nodes and device launches. For the primary track require at most one per participating GPU and evidence of the required computation on every active rank. Reject missing audit data, prestarted workers doing timed work, hidden transfers or off-device computation. Persistent cross-call work needs a separate protocol and is excluded here. The current in-process host and unaudited path are development-only.
4. Default to five warmup calls and 30 timed repetitions per fixture, randomized implementation order for paired baseline measurements, fixed clocks/profile where available and identical residency policy. Report median and p95, sample count, hardware, software, device count, memory high-water mark and audit evidence. Repeat unstable runs under a published jitter policy. An invalid harness run is retried and excluded from publication. A submission failure scores zero.

### Speed of light (SOL)

Derive work from the fixture and reference trace, never the candidate's profiler counters. Publish per-rank logical HBM bytes M, operation counts F by unit and precision, and required fabric transfers C per link/cut. Use the actual hardware profile for bandwidth and peak rates, including dense versus supported sparse throughput. One multiply-add is two FLOPs. Count operations sharing the same throughput resource by summing their times and take the maximum across independent resources.

```text
t_rank = max(M / HBM_Bps, max_resource(sum_format(F / peak_ops_per_s)))
t_sol  = max(max_rank(t_rank), max_cut(C / link_Bps))
efficiency = t_sol / median_step_seconds
speedup    = median_baseline_seconds / median_step_seconds
```

Use a declared streaming assumption. Count each distinct required weight or scale once per rank, logical inputs, outputs, compulsory state reads and final writes. Exclude avoidable intermediates. Distinguish shared physical prefix pages from repeated logical reads. Model cold HBM and cache-resident cases separately. This is an optimistic model, not proof of an absolute bound.

| Work | Terms to include |
|---|---|
| Dense projections and convolution | 2 × output elements × reduction width, adjusting for groups and actual output positions. Include embeddings by touched rows and declared LM head rows. |
| Attention | For each sequence with prefix L and q new tokens, count qL + q(q+1)/2 allowed causal pairs per head. Use the actual mask for windows, candidate trees, cross or sparse attention. For equal head dimensions charge 4D FLOPs per pair per query head. Count stored KV by KV heads. |
| MoE and compressed weights | Reference routing selects the union of active experts per rank, while compute follows all token/expert assignments. Include gates, scales, indices, padding required by the format and communication. |
| Recurrent, hybrid and streamed | Read and write each live state once per call, plus snapshot outputs if requested. Count projections, recurrence and convolution over valid tokens. Sum layer costs, with no sequence-length KV term for SSM layers. |
| Diffusion, vision, speech, fields and graph tasks | Trace declared operators at actual resolutions, guidance branches, edges, ensemble members and valid samples. Include transforms, nonlinear reductions, scans and force derivatives. Unsupported dominant operations make the model provisional. |

For Qwen3-8B B8 S2K the v1 estimate gives (15,136,811,008 + 147,456 × 8 × 2,048) / 8e12 ≈ 2.19 ms using its B200 bandwidth assumption. At 3 ms that gives about 73% modeled efficiency. This illustrates the arithmetic only. V2 includes exact per-call prefix lengths, physical storage, writes and output costs. Never reuse B200 rates for GB300 results.

**Ranking.** Publish raw latency, SOL efficiency and baseline speedup. Use SOL only for validated cost models. Flag efficiencies above 100% for review, preserve raw values and cap ranking credit at 1. Provisional models have a separate speedup table. No ranked score without correctness, reproducible measurements and launch evidence. For a valid task take the geometric mean of capped fixture efficiencies. A failed or unsolved task gets zero. Take the arithmetic mean across a model's fixed eligible tasks, then across models within each family, then across families. Report coverage separately. The fixed denominators ensure that dropping a slow task cannot improve the score. Lock eligible tasks and weights before submissions. Keep different hardware classes, device counts and launch tracks separate.

## Agent materials and migration

The [offline exporter](megakernel-v2/README.md) renders agent design packs for all 1,725 candidates. They include the operation boundary, read and write maps, a hardware guide, a binding checklist and asset digests. The [conformance tests](../tasks/megakernels/common/tests/test_v2_checks.py) exercise the gate, cache invariants and score calculation independently of model weights. These files are design artifacts. They do not register live tasks.

Generate the brief from the resolved manifest. Include mathematical boundaries, a complete tensor table, state diagrams and write examples, page and slot mappings, quantization rules, numerical metrics, scoring arithmetic, memory and launch limits, compiler versions and a runnable local fixture. Place architecture-specific notes under `/workspace/references/hardware/<device>/`, linked from the [hardware block](../src/hls/prompts/brief.jinja). Include capacities, throughput by dtype, occupancy, synchronization, interconnect and profiler examples, each tied to the measured device. Pin the uploaded asset digest. Show development inputs and expected results while keeping evaluation seeds private.

Reproduce the inventory from the repository root with `python scripts/megakernel_step/plan.py > docs/megakernel-migration.csv`. The generator only reads source manifests. The [coverage tests](../tasks/megakernels/common/tests/test_step_plan.py) check every source appears exactly once, matched aliases agree and every planned operation has a definition above.

### Runtime rollout after design

1. Connect the structural resolver to trusted checkpoint adapters and a measurement path beside v1. Implement dense decode and prefill first, with shuffled page tests and reference-state checks.
2. Add precision adapters, recurrent state, layer/expert and multi-device units. Validate each model's actual tensor inventory and transforms against its pinned checkpoint.
3. Migrate the remaining operation families using the same interfaces. Resolve any ambiguous model boundary before publication. Keep unresolved cases in the inventory with no score.
4. Track each new fingerprint through **design → resolved → validated → ranked**. Resolution requires all bindings and resources. Validation requires reference agreement, negative controls and regression tests. Ranking additionally requires a trusted audit, measured baseline and approved device/cost profile. Record blockers at each transition.
5. Freeze a deduplicated v2 catalog, archive old score tables and retire v1 serving entries only after the replacement mapping has been reviewed. Do not import v1 scores or readiness. The inventory, example and design do not change the live registry.
