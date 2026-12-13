#!/bin/bash
set -euo pipefail
cd /root/miles
export PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0
export SGLANG_HEALTH_CHECK_TIMEOUT=600
export SGLANG_DISABLE_MULTIMEM_AG=1
export RAY_memory_monitor_refresh_ms=0
export RAY_ADDRESS=127.0.0.1:6379
export MILES_SCRIPT_EXTERNAL_RAY=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
# Start a fresh local Ray cluster in this isolated container.
ray start --head --port 6379 --node-ip-address 127.0.0.1 --num-gpus 2 --num-cpus 80 --object-store-memory=10000000000 --disable-usage-stats --include-dashboard=false
model="$(python3 miles/utils/external_utils/model_args_utils.py qwen4-35B-A3B)"
read -ra ma <<< "$model"
steps=${STEPS:-6}
python3 train.py "${ma[@]}" \
 --hf-checkpoint "$Q" --ref-load /ckpt/qwen4-35B-A3B_torch_dist \
 --prompt-data /exp/train.jsonl --input-key prompt --label-key label --apply-chat-template \
 --apply-chat-template-kwargs '{"enable_thinking":false}' --rollout-shuffle \
 --custom-rm-path hls_rm.score --num-rollout "$steps" --rollout-batch-size 4 \
 --n-samples-per-prompt 4 --rollout-temperature 1.15 --rollout-max-response-len 56 \
 --rollout-stop ';' --num-steps-per-rollout 1 --balance-data \
 --eval-interval "$steps" --eval-prompt-data hls /exp/eval.jsonl --eval-input-key prompt --eval-label-key label \
 --n-samples-per-eval-prompt 8 --eval-temperature 1.15 --eval-max-response-len 56 \
 --advantage-estimator grpo --kl-loss-coef 0 --kl-loss-type low_var_kl --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28 \
 --optimizer adam --lr 1e-5 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
 --use-wandb --wandb-mode offline --wandb-group hls-miles-smoke --wandb-dir /exp --wandb-project hls-megakernel \
 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
 --expert-model-parallel-size 2 --expert-tensor-parallel-size 1 --sequence-parallel \
 --micro-batch-size 1 --max-tokens-per-gpu 2048 \
 --rollout-num-gpus-per-engine 2 --sglang-tp-size 2 --sglang-ep-size 2 \
 --sglang-linear-attn-prefill-backend flashinfer --sglang-moe-runner-backend triton --sglang-chunked-prefill-size 2048 \
 --sglang-disable-radix-cache --sglang-mem-fraction-static 0.47 --sglang-disable-flashinfer-autotune --sglang-disable-decode-cuda-graph --sglang-disable-prefill-cuda-graph \
 --router-health-success-threshold 1 --router-health-check-interval-secs 15 --router-health-failure-threshold 40 \
 --attention-dropout 0 --hidden-dropout 0 --attention-softmax-in-fp32 --accumulate-allreduce-grads-in-fp32 \
 --update-weight-buffer-size 8589934592 --actor-num-nodes 1 --actor-num-gpus-per-node 2 --num-gpus-per-node 2 \
 --train-memory-margin-bytes 3221225472 --offload-train-target disk --offload-train-disk-dir /offload \
 --colocate --model-name qwen4_exp --qkv-format thd --linear-attention-backend flashqla \
 --custom-model-provider-path train_subset.provider \
 --rollout-health-check-interval 300 --rollout-health-check-timeout 300 --distributed-timeout-minutes 30 \
 --save /ckpt/smoke_last4 --save-interval "$steps" --no-save-optim --no-save-rng --no-load-optim --no-load-rng --use-rollout-routing-replay
