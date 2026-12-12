# Offline V2 fixture preparation

The [provisioner](../../scripts/megakernel_step/v2/provision/) takes a pinned graph and real upstream inputs, records a deployment run and an FP32 run, and checks whether the inputs distinguish correct implementations from known mistakes. This is a development screen. It has no authority to activate a task, approve a tolerance, or issue a performance score.

All 1,725 catalog entries have a plan. The generated `plan.json` includes the symbolic input and output shapes, persistent state, source checkpoints, schedule and required controls for each step. The final control list is recomputed after binding, so a resolved quantized graph can add requirements. The 42 operation recipes identify sources for the inputs and require specific fault checks. The planner routes 131 shapes to the causal model adapter, 53 to the media adapter and 1,541 to a caller-supplied capture provider. These counts describe the code path that will be tried. Model loading, graph checks and validation can still fail. The seven source records missing a checkpoint pin or a quantization artifact cannot be bound.

## Run a case

Keep the private directory outside the agent workspace. Use a fresh directory per catalog revision and environment. The planner only needs the project's normal Python environment. Capture, calibration, inventory and verification use PyTorch and safetensors. Media capture also uses Pillow for images or soundfile and soxr for audio. The pilot used PyTorch 2.11.0+cu130 and Transformers 5.13.1 on a GB300.

Run from the repository root. Set `HUB` to an offline Hugging Face hub directory with complete snapshots at the catalog revisions. Include the tokenizer files, config and weight shards. Set `TEXT` to a directory of disjoint UTF-8 documents with enough tokens for all rows in each session. The files should come from different underlying records. Files cut from one recording, book, prompt or trajectory must stay on the same side of each split.

```sh
P=scripts.megakernel_step.v2.provision
ROOT=../trusted-v2
KEY=smollm2_360m.bf16_b8_s2k.decode
python -m "$P" plan --root "$ROOT" --hub "$HUB"
python -m "$P" text --root "$ROOT" --hub "$HUB" --documents "$TEXT" --key "$KEY" --fit 6
python -m "$P" calibrate --root "$ROOT" --key "$KEY"
python -m "$P" audit --root "$ROOT" --key "$KEY"
```

Repeat `--key` to reuse a loaded checkpoint. For media use `media` in place of `text` and supply a directory of images, speech clips, or documents for MiniLM. The directory must contain only files appropriate to the model. The adapter samples whole documents into disjoint groups before drawing windows. With six fit sessions, supply at least 13 files. The default of eight fit sessions requires at least 15. Larger batches can require many files per session. Text windows for verification supply a teacher-forced chain, with every position provisional. A draft proposal boundary needs a separate producer.

For a catalog sweep omit `--key` on `calibrate` and `audit`. Each command writes a full JSON report, then exits nonzero if any case needs work. An individual retry writes its report in the case directory. Run the full audit before generating the inventory.

```sh
python -m "$P" audit --root "$ROOT"
python -m "$P" inventory --root "$ROOT" --hub "$HUB"
```

Read `inventory.csv` for the status and outstanding prerequisites of each case. The snapshot check is a local availability hint. The loader must still check shard completeness and architecture. The inventory also writes `input-stats.json` in each audited bank. It reports count, mean, population standard deviation, RMS, extrema and zero fraction for each input across calibration calls, including physical metadata and padding. Fields starting with `initial/` describe the live prefix or recurrent state of each instance at the start of calibration sessions. These exclude unused slots, guard pages and history outside the active window. An empty prefix contributes no values. Use these diagnostics to investigate scale errors. Independent samples from these marginal statistics would lose the correlations of a real capture.

| Status | Meaning |
|---|---|
| Planned | Input roles, state layouts, graph rules and fault requirements identified |
| Pending | No complete private capture index |
| Captured | The producer wrote a session set. No numerical claim yet |
| Review | A reference, integrity, sensitivity or calibration check failed |
| Screened | All development checks passed on this specific capture set. Ranking remains disabled |

## What a producer supplies

Run `python -m scripts.megakernel_step.v2.provision capture --provider my_site.pipeline --root "$ROOT" --key "$KEY"` with a trusted Python module installed in the provisioning environment. Never source the provider from a submission. The module defines `source(design, args)` returning a [Source](../../scripts/megakernel_step/v2/provision/jobs.py). One factory can dispatch on the model, graph, boundary and workload axes for an entire model family.

- Bind every symbol using the pinned config, tensor inventory, graph and capture. The producer receives the resulting concrete spec. Supply producer, weights, graph, runtime and dataset provenance. Record immutable revisions and content hashes, including any auxiliary weights and quantizer.
- Give each session a split and the IDs of all source records used before augmentation. Capture correlated inputs together. The [tap helper](../../scripts/megakernel_step/v2/provision/producer.py) snapshots an actual module's arguments before mutation. The [expert helper](../../scripts/megakernel_step/v2/provision/experts.py) keeps hidden rows, top-k IDs and mixing coefficients together. For a solver step record the real state and conditioning at the same time. For a decoder record the real prefix state.
- Pass one map of semantic inputs per call to `produce`. It builds packed positions, prior lengths, selection arrays, page tables and slots. Supply the active logical prefix as `prior` with shapes `[instances, prior_tokens, ...]` or `[instances, batch, ...]`. Include every slot tensor even when the initial value is a defined zero. For special schedules, shared prefixes or inactive rows supply a validated [Session](../../scripts/megakernel_step/v2/provision/capture.py) directly.
- A step function accepts `(inputs, state)` and returns outputs plus newly written logical rows in layer order. Persistent targets are named `GROUP.TENSOR` with shape `[instances, writes, ...]`. The adapter owns the mapping between the module and the physical layout. Compare only valid output rows using explicit Boolean prefix masks. State destinations are derived from the maps. The deployment and gold trajectories each start from a copy of the same captured state, then consume their own writes.
- Supply native outputs in the ABI dtype. Gold floating outputs are FP32. Persistent writes go through the specified storage dtype before the next call. Deterministic discrete fields stay exact. Pure, single-precision stateless modules can use `module_pair` to derive both roles from one source. Packed or mixed-precision graphs need an explicit implementation of casts, QDQ, accumulation, scales and state. A dequantized parent model is never a substitute for missing checkpoint semantics.
- [Automatic interventions](../../scripts/megakernel_step/v2/provision/mutations.py) cover accessible inputs and history. Supply internal controls like bypassing a block or perturbing packed scales as `mutants`. Inspect `policy.faults(spec)` after binding. Missing or ineffective witnesses cause review.

For instance, this provider pattern uses the same original module for both roles. The site supplies the checkpoint loader and real sample iterator corresponding to its model.

```python
from scripts.megakernel_step.v2.provision.jobs import Source
from scripts.megakernel_step.v2.provision.producer import module_pair, produce


def source(design, args):
    model, bindings, provenance, samples = load_site_model_and_samples(design, args)

    def sessions(spec):
        pair = module_pair(model, spec, device=args.device)
        for sample in samples:
            yield produce(
                spec, sample.split, sample.source_ids, sample.seed,
                sample.inputs, masks=sample.valid_masks,
                mutants=sample.internal_controls, **pair,
            )

    return Source(bindings, provenance, sessions)
```

## Screening and replay

`pooled.v1` is a private screening policy alongside the original `reference_relative.v1` arithmetic. Never silently substitute its thresholds in a ranked execution. Each private index contains one development session, at least two fit sessions, at least two validation sessions, four test sessions and optional sensitive and structural sessions. The [RL pilot](rl.md) adds disjoint training sessions with `--train` and optionally `--training-documents`. Development, training, validation and test examples cannot contribute to fitted limits. Split on source identity before running the producer. Keep private captures, decisions and observations outside public packs.

1. For each distinct output and each state instance collect relative L2 errors on valid last-axis vectors across all calls in a session. Normalize using a minimum reference RMS of 1e-12. For a residual layer also divide the error by the norm of the update from the incoming hidden plus residual. For slot state use the change from the previous gold state. This exposes identity shortcuts when the update is small. Check KL divergence on logit vectors. Compare discrete values exactly.
2. Fit each mean, nearest-rank P99 and worst-row limit from the largest corresponding fit-session statistic. P99 reduces to a maximum for small sets. Initial multipliers are 2 for relative errors and 4 for KL with floors of 1e-4 and 1e-6 respectively. The development ceilings on those three statistics are 0.15, 0.4 and 0.8. A ceiling breach holds the case. These defaults are experimental. Six fit sessions cannot establish a production false-rejection rate.
3. Check every expected positive against the frozen bounds. Compare the worst ratio across all metrics, tensors and instances to one. Exercise zero outputs, residual identity, stale writes and the required graph faults. Fault outputs replace the affected fields on the first call, with rounded gold elsewhere. Each fault must trigger at least one categorical mismatch or exceed a numerical limit by a factor of 1.5. Keep the strongest witness for each fault. Weak controls and failed positives need investigation. Never loosen limits in response to a candidate.
4. Save the private gate, manifest IDs and decision digest. Audit reloads the safetensors by SHA-256, verifies the design, bindings and index, recomputes the decision, and checks the withheld native runs. The audit reproduces stored evidence. It does not re-execute the original graph. Trust in that graph requires independent checks appropriate to the architecture.
5. The [replay helper](../../scripts/megakernel_step/v2/provision/replay.py) takes an externally committed decision digest and a trusted transport. The worker receives only the initial state and successive inputs. The verifier checks the returned input snapshot, all outputs, every layer's new rows and every protected byte. It mirrors non-guard storage and remaps physical pointers for an additional stateful test. It never needs native predictions to score a candidate. The transport must enforce isolation, immutable weights, buffer identity and launch accounting.

## GPU development run

Eighteen cases used 13 sessions each on one GB300 per allocation. Seven cases passed screening and eleven need review. Text came from non-overlapping groups of repository documentation and code. Vision and codec smoke inputs came from the pinned [image fixtures](https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/tree/4539dd3e9faa39d54e606b4c875f85c7561f5423) and [LibriSpeech sample](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a). These are small development corpora.

| Result | Cases |
|---|---|
| Screened | SmolLM2 and ERNIE B8 decode, MiniLM B1 embedding, EnCodec B1 encode and decode at one and ten seconds |
| Native replay outside the limits | SmolLM2 B1 decode, ERNIE B1 decode, Depth Anything B1 |
| Ceiling or replay issues | SmolLM2 and ERNIE 8K prefill, Qwen3 verification, Qwen3.5 hybrid decode and prefill |
| Additional undetected controls | Granite MoE decode and Qwen3 BF16 and AWQ decode |

The SmolLM2 B8 CUDA candidate completed 56 decode calls in an isolated Docker worker. Reversing the physical page pool preserved the error ratio. The maximum numerical ratio was 0.926. This exercises the functional contract only. The audit found no captures for the other 1,707 catalog entries. Missing architecture-specific producers, source data, confirmed graphs, target hardware and independent launch audit remain separate pieces of work.
