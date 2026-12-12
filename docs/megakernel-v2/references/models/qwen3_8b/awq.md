# Qwen3-8B AWQ pilot

This note covers the packed checkpoint `Qwen/Qwen3-8B-AWQ` at revision `4da05a8edb55c6046cce958586c33b61da07bb79`. Use the original tensor names from both safetensors shards. The embedding and `lm_head.weight` are distinct BF16 tensors. The checkpoint has 903 tensors, including 252 groups of three AWQ tensors.

## AWQ GEMM storage

For a linear projection with input width K and output width N, use `qweight[K,N/8]` and `qzeros[K/128,N/8]` as packed int32, with `scales[K/128,N]` in BF16. The least significant nibble comes first. The eight serialized nibbles represent logical columns 0, 2, 4, 6, 1, 3, 5, 7 within each block. This holds for weights and zeros. The zero point is stored directly.

```python
shift = (0, 16, 4, 20, 8, 24, 12, 28)[j % 8]
q = (qweight[i, j // 8] >> shift) & 15
z = (qzeros[i // 128, j // 8] >> shift) & 15
weight_ij = (q - z) * float(scales[i // 128, j])
```

The mathematical weight above uses input-major indexing. A PyTorch linear weight uses the transpose. The pilot gold multiplies the difference by the stored scale in FP32, with TF32 disabled. The deployment comparison casts reconstructed weights to BF16 and runs BF16 projections. A fused implementation can apply scales directly in the reduction. Check the numerical result and all appended state. Cache storage is BF16.

## Attention and history

There are 36 layers, 32 query heads and eight KV heads of width 128. Apply per-head Q and K RMS normalization before RoPE, with epsilon 1e-6 and RoPE base 1000000. Use the split-half rotation. Store the rotated K and unrotated V. The deployment path uses BF16 projection outputs and rotary tables. Gold computes in FP32 and rounds persistent writes to the declared storage format.

For B1 S2K, prefill 2,040 fixture IDs with the supplied weights to produce the initial snapshot, then append eight teacher-forced tokens in separate calls. The harness shuffles physical pages and may remap the history between calls. A random cache is useful for address testing only. It changes the distribution of numerical errors.
