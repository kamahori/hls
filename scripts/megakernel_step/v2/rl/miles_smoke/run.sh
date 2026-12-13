#!/usr/bin/env bash
# Run under one Slurm step. All paths refer to private host storage.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?use srun}" "${RUN:?pilot root}" "${HUB:?HF hub}" "${OUT:?fresh run directory}"
: "${MILES:?Miles checkout}" "${SGL_DIFF:?pinned SGLang patch}" "${STARTERS:?private starter templates}"
steps=${STEPS:-6}
[[ $steps =~ ^[1-9][0-9]*$ ]]
here=$(dirname "$(realpath "$0")")
repo=$(git -C "$here" rev-parse --show-toplevel)
export PYTHONPATH="$repo:$repo/src:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
image=radixark/miles@sha256:df9bfd0911d75c6fbdeb8764ea14065d52afe1ca7029245e068a69efc9e496e6
model=$(realpath "$HUB/models--Qwen--Qwen4-35B-A3B")
snapshot=snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
test -f "$model/$snapshot/config.json"
[[ $(git -C "$MILES" rev-parse HEAD) == 83898e5c09258a151e2507d9fcd9b66edf66fa5a ]]
git -C "$MILES" diff --quiet HEAD
echo "e9437511f629d4caaac195983b56220df3e793b056d73ff5e0c68d5a9eeeb4f6  $SGL_DIFF" | sha256sum --check
mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
if [[ ${#gpus[@]} != 4 || ${CUDA_VISIBLE_DEVICES:-} != 0,1,2,3 || ${SLURM_JOB_NUM_NODES:-1} != 1 ]]; then
    echo "Expected a single four-GPU tray with devices 0,1,2,3" >&2
    exit 1
fi

out=$(realpath -m "$OUT")
mkdir "$out"
mkdir "$out"/{ckpt,cache,exp,ipc,recipe}
cp "$here"/{train_subset.py,hls_rm.py,launch.sh,convert.sh,check_weights.py} "$out/recipe/"
host=(python -u -m scripts.megakernel_step.v2.rl.miles_smoke --root "$RUN/banks" --hub "$HUB"
      --out "$out" --steps "$steps" --commitment "$RUN/commitment" --starters "$STARTERS" --gpu-uuid "${gpus[3]}")
grader=
cid=
cleanup() {
    if [[ -n $cid ]]; then docker stop -t 10 "$cid" >/dev/null || true; fi
    if [[ -n $grader ]]; then
        kill "$grader" 2>/dev/null || true
        wait "$grader" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM
"${host[@]}" serve >"$out/grader.log" 2>&1 &
grader=$!
until [[ -f $out/ipc/ready ]]; do
    kill -0 "$grader" || { echo "Check $out/grader.log" >&2; exit 1; }
    sleep 2
done

# No bank, GPU control socket, verifier evidence, or solution mounts inside Ray.
cid=$(docker run -d --rm --pull=never --network none --security-opt=no-new-privileges \
  --gpus '"device=0,1"' --shm-size=200g --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$model:/q:ro" -v "$(realpath "$MILES"):/root/miles:ro" -v "$out/exp:/exp" -v "$out/ipc:/ipc" \
  -v "$out/recipe:/recipe:ro" -v "$(realpath "$SGL_DIFF"):/sglang.diff:ro" \
  -v "$out/ckpt:/ckpt" -v "$out/cache:/runtime" -v /offload \
  -e HF_HUB_OFFLINE=1 -e HF_HOME=/runtime/hf -e HF_MODULES_CACHE=/runtime/modules \
  -e Q="/q/$snapshot" -e STEPS="$steps" -e TOKENIZERS_PARALLELISM=false -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  -e RAY_USAGE_STATS_ENABLED=0 -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 -e NCCL_IB_DISABLE=1 \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e MASTER_ADDR=127.0.0.1 \
  -e TORCHINDUCTOR_COMPILE_THREADS=1 -e TRITON_CACHE_DIR=/runtime/triton -e TORCHINDUCTOR_CACHE_DIR=/runtime/inductor \
  -e PYTHONPATH=/root/miles:/root/Megatron-LM:/recipe \
  -e WANDB_MODE=offline -e WANDB_SILENT=true -e WANDB_DISABLE_CODE=true -e WANDB_DISABLE_GIT=true \
  -e WANDB_CONSOLE=off -e WANDB_DIR=/exp -e WANDB_PROJECT=hls-megakernel \
  -w /root/miles --entrypoint /bin/bash "$image" -c 'sleep infinity')
docker exec "$cid" bash -ec '
    echo "127.0.0.1 $(hostname)" >> /etc/hosts
    cd /sgl-workspace/sglang
    git apply --include="python/*" /sglang.diff
'
docker exec "$cid" bash /recipe/convert.sh >"$out/convert.log" 2>&1
docker exec "$cid" bash /recipe/launch.sh >"$out/train.log" 2>&1
docker exec "$cid" python3 /recipe/check_weights.py >"$out/verify.log" 2>&1
cleanup
trap - EXIT INT TERM
# Test grades are computed only after the training container is gone.
"${host[@]}" audit --wandb
