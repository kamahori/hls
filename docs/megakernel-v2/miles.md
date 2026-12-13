# Qwen4 CUDA completion with Miles

The [one-tray recipe](../../scripts/megakernel_step/v2/rl/miles_smoke/run.sh) runs GRPO against four real megakernel environments. Each prompt asks for a missing CUDA expression. A trusted host inserts the answer into a private, working implementation. The policy sees the question and local variable names. There is no coding agent or shell in the rollout.

## Prepare the inputs

Start with the [private pilot setup](rl.md#prepare-a-private-run) through sealing. Keep the same `RUN` and `HUB` variables. You need the sealed bank, independent commitment, model cache, pinned compiler/verifier image and a working Docker GPU runtime. Use the same host Python environment with `wandb==0.31.3`.

Provide one directory under `$STARTERS` per row. Each needs a single-launch `launch.json` and `step.cu` containing exactly one literal `HLS_EXPR`. Replace the corresponding expression in a known-good submission and put parentheses around the marker. Keep these full solutions and all bank files outside the checkout. The host checks a positive control for every starter before launching Miles.

| Directory | Task | Example location for the marker |
|---|---|---|
| `minilm` | `minilm_l6.bl1x32.embed` | `v += (HLS_EXPR);` in a warp sum over offsets 16 through 1 |
| `smol` | `smollm2_360m.bf16_b8_s2k.decode` | `v = (HLS_EXPR);` in a warp maximum over the same offsets |
| `qwen` | `qwen3_embedding_06b.bl1x32.embed` | `v[e] = (HLS_EXPR);` using the gate and up activations `gg[e]` and `uu[e]` |
| `encodec` | `encodec_24k.dec_a1s_b1.codec_decode` | `return x>0.f? x : (HLS_EXPR);` in ELU |

Use a clean checkout of [Miles at the tested commit](https://github.com/radixark/miles/tree/83898e5c09258a151e2507d9fcd9b66edf66fa5a). The pinned ARM64 image needs the Python portion of [SGLang PR 55220](https://github.com/sgl-project/sglang/pull/55220). Archive the exact diff privately. The launcher checks its SHA-256 before applying it inside a disposable container. If the PR changes, use the archived version. These dependencies are specific to this Qwen4 setup.

```bash
umask 077
export MILES="$RUN/miles" SGL_DIFF="$RUN/sgl-q4.diff"
export STARTERS="$RUN/miles-starters" OUT="$RUN/smoke-001"
git clone --no-checkout https://github.com/radixark/miles.git "$MILES"
git -C "$MILES" checkout --detach 83898e5c09258a151e2507d9fcd9b66edf66fa5a
curl --fail --location https://github.com/sgl-project/sglang/pull/55220.diff -o "$SGL_DIFF"
docker pull radixark/miles@sha256:df9bfd0911d75c6fbdeb8764ea14065d52afe1ca7029245e068a69efc9e496e6
```

## Run one tray

Run from the HLS checkout. Choose a fresh output directory for each run. The tested host had one four-GB300 tray, 128 CPUs and 880 GiB of RAM allocated. The trainer and SGLang share devices 0 and 1. Device 3 grades submissions and device 2 stays unused. The launcher requires a one-node allocation with devices numbered 0 through 3 in that order. The two distributed checkpoints take about 66 GiB each. Allow extra room for compilation caches and at least 110 GiB of temporary optimizer storage on the Docker volume filesystem.

```bash
srun --nodes=1 --ntasks=1 --gpus=4 --cpus-per-task=128 --mem=880G --time=02:00:00 \
  bash scripts/megakernel_step/v2/rl/miles_smoke/run.sh
```

The host verifies the bank commitment and generates train and eval prompts. The container runs offline, converts the pinned Qwen4-35B-A3B checkpoint, and trains decoder blocks 36-39, final normalization and output head with Adam at 1e-5. The six updates use four draws per task at temperature 1.15 and a 56-token limit. Set `STEPS` to change the number of updates. Miles evaluates eight draws per task before and after training.

The [reward hook](../../scripts/megakernel_step/v2/rl/miles_smoke/hls_rm.py) strips an inline backtick wrapper. The host limits expressions to the variables and functions in [cases.py](../../scripts/megakernel_step/v2/rl/miles_smoke/cases.py). Invalid expressions, compilation errors and wrong answers earn zero. Infrastructure failures abort the run. A passing answer earns the normal gated SOL reward on two training sessions selected with seed 1337. Within the run, identical source, launch configuration, profile and seed share a measured grade per task and split.

After the final weight check the launcher stops the training container and regrades every pre/post draw on the test split, including duplicates and invalid answers. Held-out scores never enter training. The checkpoint check verifies tensor bounds, unchanged input embeddings and changed output head weights. The model-only checkpoint omits optimizer and RNG state. This check does not exercise a restart.

## Inspect a run

* `$OUT/metrics.csv` contains per-round and per-task results. `success` is the passing fraction, `strict` removes inline backtick normalization, and `mean_sol` includes zeros. `heldout_pass` covers the unseen input sessions.
* `$OUT/wandb/` holds an offline scalar run reconstructed from all reward events and trainer metrics, including the final evaluation. Sync that directory's `offline-run-*` with an authenticated W&B client. Keep the native worker runs in `$OUT/exp/wandb/`, raw samples, launch logs, grades and test evidence private.
* `$OUT/ckpt/smoke_last4/` holds the trained weights. Inspect `grader.log`, `convert.log`, `train.log` and `verify.log` if a stage fails.

To recompute the CSV without a GPU, run the following command using the same update count. Add `--wandb` to generate a fresh offline scalar run.

```bash
python -m scripts.megakernel_step.v2.rl.miles_smoke report --out "$OUT" --steps "${STEPS:-6}"
```

## Observed six-update smoke run

| Task | Correct before | Correct after |
|---|---:|---:|
| MiniLM warp sum | 3/8 | 8/8 |
| SmolLM2 warp maximum | 6/8 | 8/8 |
| Qwen3 gated activation | 3/8 | 1/8 |
| EnCodec ELU | 8/8 | 8/8 |
| Total | 20/32 | 25/32 |

Mean SOL reward rose from 0.02588 to 0.03117. All 64 evaluation draws retained the same pass/fail outcome on four unseen input sessions per task. The six training batches had 5, 7, 8, 7, 11 and 12 passes out of 16. The Qwen3 task had zero passes across all 24 training draws.

This is a fixed-prompt overfit check. The 160 draws produced just 15 distinct CUDA submissions. Among correct answers the mean SOL reward for each task moved by less than 0.1%. Shared hardware also affected timings. The observed gain came from more correct completions. A performance optimization experiment needs multiple correct implementations with measurably different costs and fresh timing trials.
