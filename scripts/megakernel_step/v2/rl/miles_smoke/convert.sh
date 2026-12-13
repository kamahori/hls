#!/bin/bash
set -euo pipefail
cd /root/miles
export CONVERT_KEEP_PP1=1
MODEL_ARGS_LINE="$(python3 miles/utils/external_utils/model_args_utils.py qwen4-35B-A3B)"
read -ra MODEL_ARGS <<< "$MODEL_ARGS_LINE"
torchrun --standalone --nproc-per-node 2 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$Q" \
  --save /ckpt/qwen4-35B-A3B_torch_dist --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1
