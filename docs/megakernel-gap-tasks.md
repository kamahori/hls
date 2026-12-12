# Megakernel coverage cases

**83 design cases across 39 model cards and 26 operations.** These cases supplement the
[V2 design](megakernel-bundles-v2.md) at `0584a34`. They are unranked. Nothing here creates
a `task.py`, changes a V1 bundle, or grants a score.

The [migration](megakernel-migration.csv) already includes proposal, verification, image and
video denoising, expert blocks and many other operations. A **refinement** specifies a test
of an existing candidate. An **extension** changes its computation, shape regime, storage
or distribution, or uses a card with no candidate. Compare resolved fingerprints before
counting additional tasks. Multiple cases can share an implementation.

| Design file | Extensions | Refinements | What varies |
|---|---:|---:|---|
| [Attention](../scripts/megakernel_step/gaps/attention.json) | 9 | 0 | Ragged batches, shared pages, MHA, MQA, sinks, MLA, sparse index and gather, context parallelism |
| [State](../scripts/megakernel_step/gaps/state.json) | 12 | 1 | Gated DeltaNet, KDA, Mamba, recurrent and convolution carries, KV sharing, looped depth, cross-attention |
| [KV precision](../scripts/megakernel_step/gaps/cache.json) | 7 | 0 | FP8 scales, INT8, INT4, compressed latent, partial page requantization |
| [Weight and activation precision](../scripts/megakernel_step/gaps/precision.json) | 11 | 0 | FP16, W8A16, W4A8, block FP8, MXFP8, AWQ, NVFP4, rotation, INT2/3 and MXFP4 experts |
| [Speculation](../scripts/megakernel_step/gaps/speculation.json) | 5 | 7 | Seven native drafters, synthetic parallel heads, early exit, variable chains, branching and recurrent rollback |
| [Parallelism and routing](../scripts/megakernel_step/gaps/parallel.json) | 11 | 0 | Fixed vs learned routes, expert imbalance, mixed experts, TP2/4/8 and per-row adapters |
| [Generation](../scripts/megakernel_step/gaps/generation.json) | 2 | 7 | U-Net, cross, joint and linear DiT, video guidance, audiovisual prediction, streaming and VAE decode |
| [Other modalities](../scripts/megakernel_step/gaps/modalities.json) | 3 | 8 | Video and omni inputs, speech output, codecs, duplex, action flow, point clouds, molecular graphs, fields, proteins and forecasting |
| **Total** | **60** | **23** | |

## Read and validate a case

Run from the repository root with Python 3.12. The planner uses the standard library and local
manifests. It needs no model downloads, GPU, credentials or generated files.

```sh
python -m scripts.megakernel_step.gap_plan
python -m scripts.megakernel_step.gap_plan --case verify_tree
python -m scripts.megakernel_step.gap_plan --case prefix_fork
python -m scripts.megakernel_step.gap_plan --jsonl > /tmp/megakernel-gaps.jsonl
python -m pytest -q tasks/megakernels/common/tests/test_gap_plan.py tasks/megakernels/common/tests/test_step_plan.py
```

The [planner](../scripts/megakernel_step/gap_plan.py) emits one `megakernel_gap.v1` design
per case. The family supplies inputs, outputs, state, reference and cost. The case supplies
its shape, rank count, computation and a wrong implementation the verifier must reject.
Specific case rules override family defaults. A `base` selects provenance and checkpoint
metadata only. Read the actual variant when a bundle overrides its weights. Retain the
auxiliary checkpoint only for a native proposal. The verifier takes candidates from the
fixture and needs no drafter. NLLB has a model card but no source bundle because its context
is 1,024 and the smallest serving band is 2K. Its separate decoder case caps source memory
at 512 and requires at most 512 decoder tokens in the measured call.

The [CPU examples](../scripts/megakernel_step/gap_fixtures.py) produce the applicable
subset of packed offsets, page maps, ring cursors, tree masks, provisional slots and traffic
counts. An empty example means real component tensors or traces are still needed. The
examples use seed 17 for page placement. Hidden evaluation needs different committed seeds.
A pinned revision identifies the intended artifact. It does not establish access, memory fit
or implementation support.

## First implementation sequence

| Start with | What must pass before widening coverage |
|---|---|
| `gqa_mixed`, `prefix_fork` | 200 valid queries including a zero-length row. A fork shares 63 full pages but has four private tails. Compare every output and destination slot. |
| `mla_decode`, `mla_fp8`, `dsa_select`, `mla_gather` | Match compressed decode, then change storage only. Validate sparse selection separately from sparse evaluation so either can fail independently. |
| `hybrid_chunk`, `ssm_scan`, `kda_layer` | Check state after every chunk and again after row reorder. Compare against serial replay at identical quantization boundaries. |
| `eagle3`, `dflash`, `verify_tree`, `verify_hybrid` | Observe actual proposal tensors. Verify every branch, then force rejection, partial commit and full commit. |
| `int4_kv`, `w4a8`, `nv4` | Prove byte layout, scale application and activation rounding on exact examples and held-out traces. |
| `experts_local`, `ep_uniform`, `ep_hot`, `ep_empty` | Match the unsharded computation for each routing table, including ranks that receive no expert work. |
| `unet`, `dit_joint`, `video_cfg`, `vae_image`, `action_flow` | Capture one native component boundary at a time. Reject omitted conditioning, swapped temporal indices and full-loop outputs. |

P0 covers the first useful examples of a computation or correctness hazard. P1 widens
architecture or hardware coverage. P2 covers exploratory weight formats. These are suggested
priorities, independent of validation status.

## Common execution rules

Use the V2 resident-tensor interface. Measure one invocation with input preparation, allocation,
warmup, snapshot restoration and checks outside the clock. Start with one B200 per rank on one
node, 20 GiB private scratch per rank, five warmups, 30 measured repeats, one public and four
held-out sessions. Restore identical initial state between repeats. Report synchronized wall
time across ranks. Ranking requires a trusted trace enforcing at most one kernel launch per GPU,
including communication, and an approved speed-of-light cost model. Track multi-launch baselines
separately. Leave a design unresolved if it cannot fit or obey the launch budget.

For each case bind exact tensor names, strides, checkpoint components, model-specific dimensions,
fixture hashes, device topology and the native reference version before execution. Use independent
FP32 gold with TF32 disabled and a separate standard implementation at the declared precision.
Apply [V2 reference-relative checks](megakernel-bundles-v2.md#precision-and-correctness) to
each required output and state group. Require exact integer metadata, bitwise unchanged inputs,
unwritten slots and guards. Calibrate per-output limits with positive examples and the case's
`reject` control. Do not rank if a corrupted control passes. Compare both isolated snapshots
and continued trajectories. Keep traces and allocator decisions outside the timed implementation.

### Pages, recurrence and verification

- `heads` lists query heads, KV heads and query/key width. MLA uses expanded logical heads.
  `prefix` counts prior tokens and `query` counts new tokens. Prefix capacity is per row.
  Reserve all new pages before timing. Use 16-token NHD pages with physical page zero and
  the final page guarded. A table entry of -1 is invalid. Equal-length rows may have unrelated
  physical pages. For context parallelism the logical page number modulo rank count chooses
  its owner. Physical IDs in the example are global identifiers.
- A local window of W includes the current query. An append to a ring must preserve any
  historical entries still needed by earlier queries. A learned sink is an extra logit with
  zero value. For sparse selection, return the highest scoring valid positions in descending
  score order, breaking ties by lower position. Use fixtures with stable margins at the cutoff.
- The chain and tree workloads supply teacher-forced candidates. Bit j of a mask means node
  j is visible in addition to the prefix. In `verify_tree` node 6 sees 0, 2 and 6, giving
  mask 69. Node 7 sees 1, 4 and 7, giving 146. Siblings share positions but have distinct
  state slots. The two retained slot lists are [0,2,6] and [9,12,15].
- Remap accepted slots and deliberately overwrite released slots outside timing. The next
  call must agree with replay of the retained path only. For a recurrent model select the
  terminal snapshot or the original state on total rejection. A direct state check and this
  continuation probe catch errors hidden by matching logits. No acceptance rate enters the score.
- For optional prompt lookup and suffix fixtures, build proposals offline from the longest
  matching suffix of a teacher-forced prefix with an earlier nonoverlapping occurrence.
  Use the most recent tie, take up to eight following tokens and skip misses. Feed these
  chains through `verify_variable`. Text sampling, stochastic rejection and scheduler timing
  remain outside the V2 operation boundary.

### Precision rules for derived fixtures

Use real stored metadata for native checkpoints. The following explicit recipes are for
derived comparisons only. Treat experimental formats as controlled arithmetic workloads.
Do not present their output as quality measurements of a published checkpoint.

- Apply scale reduction on FP32 views of the supplied values. For signed b-bit integer
  groups let L = 2^(b-1)-1. Set s = max(abs(x))/L or 1 for an all-zero group. Round x/s
  to nearest even, clip to [-L,L] and store two's-complement codes in increasing channel
  order, least significant bits first. Store s as FP32. For affine INT2 include zero in
  [lo,hi], use s = (hi-lo)/3 or 1, z = clip(round(-lo/s),0,3) and decode (code-z)s.
  For signed INT4 the example group starts with -14,-12,-2,0 at scale 2 and bytes A9,0F.
- For the MXFP8 comparison, group 32 contiguous K values. For nonzero maximum magnitude
  a use exponent clamp(floor(log2(a))-8,-127,127). Store exponent+127 as E8M0.
  Use exponent zero for an all-zero group. Scale by 2^exponent, saturate normalized
  E4M3FN payloads at 448 and round to nearest even. Repeat online for each activation
  block. In `block_fp8` retain the checkpoint's weight scales and use a/448 or 1 for
  each dynamic activation group. Explicitly quantize the gated intermediate as well.
- Use the specified operand storage type for each projection. Unless the checkpoint pins
  another behavior, evaluate activation and gating in FP32 before casting into the next
  GEMM input. Check static and dynamic scales separately. Check packed KV codes on
  non-boundary fixtures. Use finite inputs with zeros, signed extrema and a distinct
  outlier per group. For `int4_repack` the oracle requantizes only the live part of the page after
  each token. Put an outlier at offset 15, the second new token. The first query output must remain
  unchanged even if the final stored scale and bytes differ.
- For generated adapter factors and multi-head projection matrices use independent
  zero-mean normal draws with standard deviation 1/sqrt(input width), stored in BF16.
  Freeze draws per tensor in the resolved fixture. These cases measure computation only.

### Distribution and media

For top-8 routing, source rank slices are contiguous. Expert e belongs to e modulo R.
The four-rank uniform, hot and empty cases send respectively [512,512,512,512],
[1664,128,128,128] and [1024,1024,0,0] assignments to destination ranks. All have
2,048 assignments. Hold input hidden rows and weights fixed. Track the number of unique
experts touched separately, since routing skew can change weight traffic too.

For generative media, retain the native prediction parameterization and the pipeline's input
scaling. Bind the exact scheduler and component subfolder before capturing traces. Feed both
guidance branches as inputs to a single timed forward where specified. Compare each branch
before mixing. The two VAE cases consume decoder-space latents. A streaming video refinement
at the same time position replaces its provisional entries and leaves history unchanged.
Scientific and action models use fixed observations and a single update. No simulation or
control loop is inside the measurement.
