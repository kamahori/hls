# Megakernel tasks: the chat workstream (VLM, OCR, omni, embeddings)

This extends [megakernel-tasks.md](megakernel-tasks.md) with what the `chat` workstream built: an embeddings
contract and task kind, video and text-only inputs for the chat kind, and a route for multimodal
checkpoints that ship their own modeling code. Validation figures are in the last sections.

## What was built

### HLS core

| File | What |
|---|---|
| `src/hls/core/embedding.py` | `EmbeddingPayload` (modality `embedding`): per text a dense vector, optionally BGE-M3's lexical weights and late-interaction score; per document a reranker score. Registered from `hls.core.payloads`, so traces and stored answers round-trip. |
| `src/hls/spec/embeddings.py` | `EmbeddingsProtocol`: `POST /v1/embeddings` (OpenAI's request and reply; `heads` + `query` for a multi-head model) and `POST /v1/rerank` (`query` + `documents` -> `results[].relevance_score`). Strict decode: indices 0..n-1, one width, finite numbers, token-id keys. The generic HTTP driver serves it unchanged (one request per batch of texts). |
| `src/hls/verify/embeddings.py` | `EmbeddingAgreementVerifier`: per text cosine >= `min_cosine` (norm-free), sparse cosine >= `min_sparse_cosine`, scores within `score_atol` with no inversion of pairs the reference separates by more than that; run-level top-k retrieval agreement (each text's 10 nearest other texts of the run, server vs reference) >= `min_topk_agreement`. A reply covering the wrong number of texts fails. |
| `src/hls/core/video.py` | `VideoPayload` (modality `video`): a clip as its sampled JPEG frames plus their rate (frame k at k/fps). |
| `src/hls/spec/wire.py` | `OmniChatProtocol` renders a `VideoPayload` as a `video_url` part, `data:video/jpeg;base64,<f0>,<f1>,...` (vLLM's multi-frame form); the omni brief says so. |

### Blocks (all under `tasks/megakernels/common/`)

| Block | Module | What it builds |
|---|---|---|
| contract `embeddings` | `embed.py` | `RequestResponseContract` + `EmbeddingsProtocol` (embed or score mode, heads from the `heads` axis) |
| dataset `text_pairs` | `embed.py` | `TextPairsDataset`: PG-19 (the serve kind's pinned commit) cut into windows of exactly L tokens of the checkpoint's tokenizer (special tokens counted; a window is trimmed until it re-tokenizes to at most L), shuffled and dealt B per request. BGE-M3 `heads=all` requests add a 32-token excerpt of one window as the query; reranker requests are the excerpt wrapped in Qwen3-Reranker's prompt plus B documents (one the excerpt's own window) wrapped in its document template, about L tokens a pair. |
| verifier `embedding_cosine` | `embed.py` | `EmbeddingAgreementVerifier` against `HFEmbedReference` (`servers/embed_hf.py`: `modules.json` pooling -- CLS, mean, last token -- and normalization at the checkpoint's precision; BGE-M3's `sparse_linear.pt` / `colbert_linear.pt` as FlagEmbedding computes them; Qwen3-Reranker's P(yes) over (no, yes) at the last position) |
| scorer `embed_latency` | `embed.py` | `SloLatencyScorer` on `RequestLatencySLO` (per-request JCT) against the baseline's credit. `call_latency` stays the tensor workstream's. |
| baseline `vllm_embed` | `embed.py` | `servers/server_vllm_embed.py`: an in-process `vllm.LLM` (pooling runner) speaking `EmbeddingsProtocol`; BGE-M3 as `BgeM3EmbeddingModel` (`token_classify` -> lexical weights, `token_embed` -> multi-vectors), the reranker as `Qwen3ForSequenceClassification` over no/yes; `--quantization fp8` for `prec=fp8` |
| images `media_embed` | `embed.py` | the media locks (vLLM 0.28 / transformers 5.17); baseline image `megakernels-media-chat-baseline` holds the embedding servers |
| dataset `video_prompts` | `chat.py`, `chat_data.py` | `VideoQADataset`: NExT-QA open-ended test questions (`lmms-eval/NExTQA@a0d7729e`), one per video, videos from `VLM2Vec/nextqa-rawvideo@b454fdb1`, sampled at provision time with PyAV: `vid=8f` = 8 frames one every 4 s (t = 2..30 s), `inp=video30s` = 60 frames at 2 fps |
| dataset `text_prompts` | `chat.py`, `chat_data.py` | `TextQADataset`: Natural Questions open (`google-research-datasets/nq_open@5dd9790a`, validation), text alone |
| images `media_video` | `chat.py` | the media images with `harness_on_reference=True`: provisioning decodes video, and PyAV is in the reference image, not the harness's |
| dataset `multimodal_prompts` | `chat_remote.py` | `ImageQADataset` with the config's task prompt: Florence-2 `<CAPTION>` / `<OD>` on VQAv2 photos, `<OCR>` on DocVQA pages; DeepSeek-OCR `Free OCR.` on DocVQA pages; a VQAv2 question for `op=understand` |
| verifier `agreement_vs_remote_reference` | `chat_remote.py` | `OracleAgreementVerifier`: token F1 (words, numbers, `<loc_N>` tokens) of each reply against `RemoteChatReference`'s own answer, mean >= 0.9. A caption, a box list or a page transcript has no single dataset answer, so the gate is agreement with the checkpoint's greedy output. |
| baseline `hf_chat_remote` | `chat_remote.py` | `servers/server_hf_chat.py`: a batching transformers server around `servers/chat_remote.py`, the module the oracle decodes with |
| baseline `vllm_chat_remote` | `chat_remote.py` | stock `vllm serve` for a remote-code checkpoint vLLM implements natively (DeepSeek-OCR, its mode as `--mm-processor-kwargs`) |
| images `chat_remote_legacy`, `chat_remote_vllm` | `chat_remote.py` | `locks/chat-remote-legacy.{in,txt}`: transformers 4.46.3, tokenizers 0.20.3, huggingface-hub 0.36, timm, einops, addict, easydict on torch 2.11 (the transformers the checkpoints' code was written for; transformers 5 refuses Florence-2's config). `_vllm` pairs it (reference) with the media vLLM baseline. |

The `chat` kind's `input_of` / `plan` gained `video`, `text`, `caption`, `detect`, `ocr`, `ocr_page` inputs,
their request counts, output caps and brief paragraphs; `HFChatEngine` reads `VideoPayload`s (frames with
`VideoMetadata(fps, frames_indices=range(n))`, `do_sample_frames=False`, so timestamps match vLLM's).

**Remote-code image policy.** The code that runs is the snapshot's own, at the commit the model card pins,
loaded with `trust_remote_code=True, local_files_only=True` from the provisioned mount (every role has
`HF_HUB_OFFLINE`); nothing is fetched at load. The image pins the library versions that code was written
against (`chat-remote-legacy`). `servers/chat_remote.py` routes by `model_type`; adding a model is a route
there plus its model type in `MODEL_TYPES` (the generator reads it).

### Generator changes (`scripts/generate_megakernel_tasks.py`)

- Embedding section: `embed_latency`, `vllm_embed`, `media_embed`; kind `embedding` (assembler `embed.assemble`).
- Video configs get `media_video`; Qwen3-Omni video configs get the pending `answer_vs_reference_omni_video`.
- Remote-code model types (`servers/chat_remote.MODEL_TYPES`) get `agreement_vs_remote_reference` and the
  vLLM (`VLLM_REMOTE_ARCHS`) or transformers baseline.
- Fix: omni generation configs (`op` in genstep / imagegen / genimg384) now really get `tensor_step` +
  `generation_prompts` + `call_latency` and kind `omni` (the old code set kind `chat` first, so they never
  matched) -- 6 bundles handed to the tensor workstream. `op=speechout` gets the pending contract
  `omni_speech_out`.

## Validation

HLS's substrates do not start on the development host, so each path was run by hand, as the earlier smoke
tests were: the task module's own dataset (`corpus()` / `write_rows`), protocol (`encode_request` /
`decode_response`), oracle engine and verifier logic, with the baseline server on one B200 under Slurm, in
venvs built from (or overlaid on) the locked images. Scripts and logs: `/scratch/keisuke/hls-smoke-chat/`.

### Embeddings (oracle on CPU against the libraries; oracle vs vLLM 0.28 baseline on a B200, 16 requests each)

Oracle against the models' own libraries (CPU, 10 texts): MiniLM-L6 vs sentence-transformers cos 1.0000000;
gte-modernbert 0.9999987; Qwen3-Embedding-0.6B 0.99984 (bf16; batched vs single 0.99984); BGE-M3 vs
FlagEmbedding `BGEM3FlagModel`: dense 1.0, lexical weights max abs diff 3.6e-7 with identical token sets,
ColBERT score diff 2.4e-7; Qwen3-Reranker vs its model card's recipe max diff 5.8e-4 (bf16).

| Bundle | min cos | top-10 agreement | other | requests passed |
|---|---|---|---|---|
| minilm_l6 bl1x32 / bl256x128 | 0.999999 / 0.999998 | 1.0 / 0.9985 | | 16/16, 16/16 |
| gte_modernbert bl64x512 / bl8x8192 | 0.999992 / 0.999988 | 0.998 / 1.0 | | 16/16, 16/16 |
| qwen3_embedding_06b bl32x128 / bl8x4096 | 0.99951 / 0.99966 | 0.983 / 0.985 | | 16/16, 16/16 |
| qwen3_embedding_06b precfp8_bl32x128 (vLLM dynamic FP8) | 0.9817 | 0.916 | | calibrates the FP8 bar |
| bge_m3 bl1x64_headsall / bl32x256_headsall | 0.999999 / 0.99995 | 1.0 / 0.9986 | sparse cos >= 0.99997, ColBERT score err <= 0.001 | 16/16, 16/16 |
| bge_m3 bl4x8192_headsdense | 0.99983 | 1.0 | | 16/16 |
| qwen3_reranker_06b pairs1x1024 / pairs32x1024 | | | max score err 0.005 / 0.040, no inversion | 16/16, 15/16 at atol 0.02 |

The bars (`embed.BARS`) are set from these: about twice the measured gap below 1 (e.g. Qwen3-Embedding bf16
0.998, FP8 0.97 with top-10 0.85, reranker atol 0.06). The dataset was checked for lengths: windows land at
L tokens or a few under (MiniLM 32-35 before the re-tokenization trim was added; after it, never above L,
e.g. gte-modernbert 8x8192 7953-8192).

### Video and text (Qwen3-VL-2B-Instruct; oracle HFChatEngine, baseline vLLM 0.28 `vllm serve`)

- `qwen3_vl_2b/vid8f_b1`: 144 NExT-QA videos sampled at provision (PyAV, 347 s). Oracle on 64 test requests,
  batched vs single 7/8 identical; vLLM with `--media-io-kwargs {"video":{"num_frames":-1,"fps":0.25}}`:
  0 errors, p50 95 ms; word F1 reference 0.146, baseline 0.150 (ratio 1.024 >= 0.98), 58/64 answers identical.
- `text_prompts` (the gemma3n_e4b/inptext_b1 module): Gemma 3n is gated (manual), so the dataset and the
  oracle's text-only path were validated on the ungated Qwen3-VL-2B weights through that module: reference
  0.1355, vLLM 0.1358 (ratio 1.002), 55/64 identical. Gemma 3n's own oracle path is the one its ready image
  bundles already use.

### Remote code (transformers 4.46.3 overlay = `chat-remote-legacy`; B200)

- Florence-2-large (`hf_chat_remote` baseline, same code): caption_b1 agreement 1.000 (64/64 identical),
  detect_b16 0.987 (50/64 identical; 16 lanes batch differently from the oracle's 8), ocr_b1 0.998 (47/48);
  oracle batched == single 8/8 each. Same figures on transformers 4.49 and 4.46.3.
- DeepSeek-OCR base_b1 (`hf_chat_remote` with `--mode base`): 16/16 identical to the oracle.
  Transformers 5.17 cannot load Florence-2's remote config (`forced_bos_token_id`), hence the legacy image.
- DeepSeek-OCR tiled_b8 against vLLM 0.28 (default "Gundam" mode): agreement 0.981 (12/24 identical; the
  rest differ in layout markup or where repetition control stops), bar 0.9. vLLM 0.28 cannot serve the base
  mode: its placeholder count reads module constants, so `--mm-processor-kwargs` with base sizes fails every
  request ("Attempted to assign 273 multimodal tokens to 903 placeholders"); base configs use the
  transformers server.

## What is still pending in this scope, and why

| Bundles | Waiting for |
|---|---|
| qwen3_omni_30b inpvideo30s_b1 / _b4 (2) | `answer_vs_reference_omni_video`: HLS's `Qwen3OmniReference` reads image, audio and text parts only; a video path for it needs validating on the 70 GB checkpoint (not downloadable here: /scratch had about 12 GB free). The dataset and wire are ready. |
| nemotron3_nano_omni (6) | remote code; vLLM 0.28 serves the architecture (`NemotronH_Nano_Omni_Reasoning_V3`), but the oracle route is not written or validated: the checkpoint is 66 GB |
| lfm3_omni_2b (3) | remote code written for transformers >= 5.19 (its config says 5.19.0.dev0), so it needs the newer lock stack the lead is building; vLLM 0.28 has no Lfm3Omni architecture, so also a transformers baseline on that stack |
| kimi_audio_7b (2) | its own package (`kimia_infer`, from GitHub, not on PyPI with hashes); vLLM 0.28 serves `MoonshotKimiaForCausalLM` |
| bagel_7b_mot understand_b1 / _b8 (2) | its GitHub code (no package); vLLM 0.28 serves `BagelForConditionalGeneration` |
| janus_pro_7b understand_b1 (1) | the `janus` package (GitHub); transformers' native Janus needs the converted checkpoint (`deepseek-community/Janus-Pro-7B`), not this one |
| ming_lite_omni / ming_flash_omni_2 speechout (2) | `omni_speech_out`: a spoken reply (the talker) does not fit a text-out contract |

Handed to the tensor workstream: bagel genstep (2), janus genimg384 (2), ming imagegen (2) -- kind `omni`,
`tensor_step` + `generation_prompts` + `call_latency`.

## Notes for the merge

- Shared files touched: `blocks.py` (pending lines removed for `embeddings`, `text_pairs`, `embedding_cosine`,
  `video_prompts`, `text_prompts`, `multimodal_prompts`; added pending `answer_vs_reference_omni_video`,
  `omni_speech_out`; reworded `answer_vs_domain_reference`), `assemble.py` (imports `chat_remote`, `embed`;
  kind `embedding`), `references.py` (`HFChatEngine` video branch), `chat.py`, the generator, and
  `tests/test_megakernels.py` (image-name assertions accept the new `megakernels-media-*` images; the
  "video is not an input" assertion now uses an unknown input).
- HLS core: `hls/core/payloads.py` imports `hls.core.embedding` and `hls.core.video` at its end (modality
  registration); `hls/spec/wire.py` `OmniChatProtocol` renders video.
- New images: `megakernels-media-chat-baseline` (media-baseline lock + embedding servers),
  `megakernels-media-remote-{baseline,reference}` (`locks/chat-remote-legacy.txt`).
