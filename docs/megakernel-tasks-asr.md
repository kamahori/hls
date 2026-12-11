# Megakernel tasks: the ASR workstream

This workstream wires the pending `asr` bundles. It covers the offline ASR models transformers
5.17 does not load, the streaming ASR configs and the speech-translation configs. The rest of the
family is described in [megakernel-tasks.md](megakernel-tasks.md).

## What was built

### HLS core: a streaming mode for the ASR contract

These are small additions. Existing tasks are unchanged.

**Wire: `AudioStreamProtocol`** (`src/hls/spec/wire.py`)
- One unary HTTP request per audio chunk:
  `POST /v1/audio/stream {stream_id, chunk_index, final, audio_b64, sample_rate, language}`.
  `audio_b64` is the chunk alone, as a PCM16 WAV.
- The reply is `{"text": <transcript of the stream so far>, "token_ids"?: [...]}`. Every chunk
  therefore has a partial result whose latency is measured, and the reply to the final chunk is
  the final transcript.
- The server keeps per-stream decoder state. A stream never has two chunks in flight.
- The stream identity comes from the turn envelope's metadata, which the dataset renders.
- Why not a websocket or a chunked upload: httpx sends a request body completely before it reads
  the response, so a chunked upload cannot time partial results. HLS has no websocket
  transport. Per-chunk requests reuse HLS's multi-turn session machinery unchanged: one session
  is a lane of streams, one turn is one chunk.

**Pacing: `RealTimeChunks`** (`src/hls/spec/workload.py`)
- This is an `InterTurnDelay`. `InterTurnDelay` gains a hook, `due_at(turn, now, turn_metadata,
  clock)`. It returns None by default, which keeps the reactive think time.
- `Driver._session` calls the hook for every turn. Chunk `k` of a stream is due `k *
  chunk_sec` after the stream's first chunk, and is sent when due or as soon as the previous
  reply arrives, whichever is later.
- The due time is stamped as the event's `t_planned_send`.

**Latency: `StreamChunkLatencySLO`**
- This is `RequestLatencySLO` measured from when the chunk was due, not from when it was sent:
  `r = (t_recv - t_due) / target_ms`. A server that falls behind real time therefore pays for
  its backlog.
- The `chunk_latency` scorer block is `SloLatencyScorer` over this SLO. It gives the geometric
  mean speedup of per-chunk latency over the baseline. The budget is one chunk of audio, which
  is provisional, as every budget is.

**Metric: `StreamWERMetric`** (`src/hls/verify/metrics/asr.py`)
- Final chunks are scored `1 - WER` against the stream's transcript.
- Partial chunks are scored with `prefix_accuracy` against the transcript of the utterances that
  ended at least `lag_sec` (2 s) before the end of the audio sent so far. Words of the utterance
  still being spoken cost nothing. A partial with no finished utterance yet is not scored.
- The value is the mean of the final mean and the partial mean.
- A server that holds every word back for the final chunk keeps its final score but loses the
  partial half (unit test).

**Speech translation**
- `AudioTranscriptionProtocol.target_language` is optional. It is sent as `target_language`
  only when set, and the brief documents it.
- `BLEUMetric` is HLS's existing smoothed `sentence_bleu`, reduced by mean, in
  `hls/verify/metrics/omni.py`.

### Task side (`tasks/megakernels/common/`)

| Module | What it holds |
|---|---|
| `asr_datasets.py` | `AudioStreamDataset`: LibriSpeech clips of 22.5 to 30 s made of utterances of at most 12 s, the same corpus and commit as `AudioClipDataset`, with utterance end times, cut into `chunk_ms` chunk turns. Each turn carries `stream_id`, `chunk_index` and `final`, plus a fixed one-message `messages` stub so the driver never stitches a lane's history. `SpeechTranslationClipDataset`: FLEURS `en_us` speech from the parquet conversion at commit `d5f215a4`, joined into clips, with the n-way-parallel `de_de` sentences from the TSVs at commit `70bb2e84` joined in the same order. |
| `asr_references.py` | `ToolkitASRReference`: the offline greedy oracle, decoded by a toolkit module in `servers/`. `StreamASRReference`: groups the trace's chunk requests by stream, decodes each stream chunk by chunk (`decode_streams`, `batch_size` streams in lockstep), and answers every chunk with its stream's transcript so far. A missing chunk is decoded as silence. |
| `asr_toolkit.py` | `TOOLKITS` (model to toolkit, options and locks), the blocks, the image sets, and the streaming assembler (`assemble_stream`, which `asr.assemble` dispatches to for the stream contract). |
| `asr.py` (edited) | The speech-translation contract, baseline flag, request counts and brief. The toolkit baseline wording in the brief. |

Blocks provided, with the pending `_P` lines removed from `blocks.py`:

| Role | Block | Builds |
|---|---|---|
| verifier | `wer_vs_domain_reference` | `ReferenceRelativeVerifier(WERMetric, ToolkitASRReference)`, floor 0.98 |
| baseline | `nemo_server`, `asr_toolkit_server` | `servers/server_asr_toolkit.py --toolkit <tk>` |
| images | `asr_toolkit` | the toolkit's reference image and baseline server image (`locks/asr-<tk>-*.txt`) |
| contract | `audio_transcription_stream` | `RequestResponseContract(/v1/audio/stream, AudioStreamProtocol)` |
| dataset | `asr_audio_stream` | `AudioStreamDataset` (test `max(16, 2*st)` streams, dev `max(8, st)`) |
| verifier | `wer_vs_stream_reference` | `ReferenceRelativeVerifier(StreamWERMetric, StreamASRReference)`, floor 0.98 |
| scorer | `chunk_latency` | `SloLatencyScorer` (the tenant's SLO is `StreamChunkLatencySLO`) |
| baseline | `asr_stream_server` | `server_asr_toolkit.py --stream`, or `server_vllm_realtime.py` (Voxtral) |
| dataset | `ast_audio` | `SpeechTranslationClipDataset`. 5 s clips: test, validation and train splits, `min_fill` 0.5, 64/12 requests. 30 s clips: test and validation splits, 160/24 requests. |
| verifier | `bleu_vs_reference` | `ReferenceRelativeVerifier(BLEUMetric, HFASRReference(target_language="de"))`, floor 0.95 |

Three names are left pending on purpose for the other workstreams' kinds: `domain_server`,
`domain_stack` and `stream_latency` (duplex). The streaming ASR configs use `chunk_latency`
instead.

### Servers (`tasks/megakernels/servers/`)

- **`server_asr_toolkit.py`**: one baseline server for every toolkit, offline or `--stream`. It
  decodes through the same module as the oracle and batches whatever is in flight.
- **`asr_stream.py`**: the `StreamTranscriber` interface (`open`, and `step(states, chunks,
  finals)` over any subset of open streams), plus `decode_streams` (the oracle's lockstep
  schedule).
- **Toolkit modules**:
  - offline: `asr_nemo.py`, `asr_funasr.py`, `asr_hf_next.py`
  - streaming: `asr_stream_nemo.py`, `asr_stream_hf.py`, `asr_stream_moshi.py`
  - Voxtral: `server_vllm_realtime.py` (vLLM 0.35's Realtime API behind the chunk protocol)
- **`asr_hf.py` / `server_hf_asr.py`**: gain `target_language` for Canary translation.

### Generator

- `asr_blocks`: a model in `TOOLKITS` gets `asr_toolkit` images and the `nemo_server` or
  `asr_toolkit_server` baseline.
- Streaming configs get `wer_vs_stream_reference` and `chunk_latency`, plus `asr_stream_server`
  and `asr_toolkit` when their model is wired.
- `asr_toolkit.PENDING` overrides blocks of the models that wait for something precise.

## Validation

Each toolkit was run on its real pinned checkpoint, and every GPU run went through Slurm. The
end-to-end checks run the task module's own pieces:
- the dataset renders rows into items;
- the verifier's reference answers every request;
- HLS's `Driver` drives a live baseline server over the task's contract, with
  `HTTPArtifactClient`, `RealTimeChunks` pacing and the real request timing;
- the task's metric scores the baseline against the reference, and the SLO's ratios are
  summarized.

The script is `/scratch/keisuke/asr-work/main/stream_e2e.py`, driven by `e2e_case.sh`. The
streams are 48 LibriSpeech clips of 22.5 to 30 s from `AudioStreamDataset.corpus()`.

### End-to-end checks

| Task | Slurm job | Reference | Batch 1 vs batched | Driven through the baseline | Metric: reference / baseline |
|---|---|---|---|---|---|
| `citrinet_1024.a30s_b16` (NeMo CTC) | 28824 | 48 clips at batch 8 | 7/8 identical | 48 requests, 0 errors, 48/48 replies equal the oracle's | WER accuracy 0.960 / 0.960, PASS |
| `parakeet_eou_120m.chunk160ms_st64` (NeMo cache-aware) | 28824 | 7,974 chunks in 30 s | 353/353 identical | 48 live streams in 30.2 s (real time), 0 errors, 7,974/7,974 replies equal | final 0.911, partial 0.978 (887 scored); baseline identical, PASS. Chunk r median 1.8 (server median 93 ms per chunk) |
| `nemotron35_asr_streaming.chunk160ms_st64` (transformers cache-aware) | 28825 | 7,974 chunks in 207 s | 353/353 identical | 0 errors, 7,974/7,974 equal | final 0.962, partial 0.965, PASS |
| `nemotron35_asr_streaming.chunk1120ms_st1` | 28825 | 106 chunks | 53/53 identical | 0 errors, 106/106 equal | final 0.979, PASS. Chunk r median 0.08 |
| `voxtral_realtime_4b.chunk480ms_st16` (oracle transformers; baseline vLLM 0.35 Realtime API) | 28825, 28851 | 928 chunks in 62 s | 120/120 identical | 16 live streams in 29.7 s, 0 errors, 861/928 partials and 16/16 finals equal to the oracle's | final 0.981 / 0.981, PASS. Chunk r median 0.30 (139 ms per chunk). vLLM needs `--attention-backend FLASH_ATTN` on Blackwell: its causal Whisper encoder refuses FlashInfer. |

Notes on the table:
- The transformers baseline for `nemotron35_asr_streaming` at 64 streams is slow: 1.1 s per
  chunk, about 7 times slower than real time. Streams at different positions step as separate
  sub-batches. It is a valid baseline for a speed score, but a weak one (see risks).

### Engine checks by the toolkit helpers

These ran on 16 LibriSpeech test-clean clips of 26 to 30 s, unless noted.

**Offline toolkits**
- **FunASR, `sensevoice_small`**, job 28796:
  - WER 4.8%, with `use_itn`.
  - FunASR is not batch-invariant: batch 1 differs from batch 8/16 on 2 of 16 clips, by one word
    each. Batch 8 and batch 16 agree. The oracle fixes its batch size at 8.
  - Server: 16 concurrent requests, 13/16 identical to the batched oracle, with the same drift.
- **transformers 5.27, `omniasr_ctc_1b`**, job 28797: WER 3.7%, batch 8 == batch 1, server 8/8
  identical.
- **transformers 5.27, `granite_speech_nar`** (remote code), job 28798: WER 2.7%, batch 8 ==
  batch 1, server 8/8 identical.
- **NeMo, Citrinet**: WER 4.3% on CPU and on a B200 (job 28814), batch 8 == batch 1.

**Streaming toolkits**
- **Parakeet EOU** (NeMo cache-aware):
  - Final transcripts match NeMo's own `conformer_stream_step` loop token for token.
  - Batch 8 vs batch 1: 1 of 2,765 partial results differs.
- **moshi, `kyutai_stt_1b`**, jobs 28802, 28808, 28811:
  - Streaming WER 5.1%.
  - Batch 16 vs batch 1, reversed order and 64 concurrent streams: 0 of 5,522 partials differ.
  - The `--stream` server matches the oracle on 5,522/5,522 partials and 16/16 finals, paced and
    unpaced.
  - moshi's numerics depend on the slot capacity, so the oracle and the server both run 64
    slots (`options={"slots": "64"}`).
- **transformers streaming** (job 28804), batch 8 == batch 1 on every clip:
  - Nemotron streaming WER: 4.4% at 160 ms, 4.1% at 560 ms, 3.6% at 1120 ms.
  - Voxtral WER: 1.9% at 480 ms.
  - Both match transformers' own streaming decode, and the Voxtral prompt matches the
    mistral-common processor.

### Speech translation

`canary_1b_v2`, job 28805:
- FLEURS en to de clips built by `SpeechTranslationClipDataset.corpus()`: 300 clips at 30 s
  (22.6 to 30 s) and 106 clips at 5 s (2.7 to 5 s).
- Oracle (`asr_hf.Transcriber(target_language="de")`, which is `HFASRReference`) sentence BLEU:
  0.319 at 5 s and 0.252 at 30 s. The translations are fluent German.
- Batch 8 vs batch 1:
  - Texts identical on 15/16 clips at 5 s and 8/16 at 30 s: bf16 batching drift.
  - The mean BLEU moves by at most 5%: 0.335 vs 0.319 at 5 s, 0.250 vs 0.252 at 30 s.
  - That is why the BLEU floor is 0.95, not WER's 0.98.
- The transformers baseline (`server_hf_asr.py --target-language de`) through the protocol: 16
  concurrent requests, BLEU 0.252 against the oracle's 0.252 (ratio 1.003). All 16 texts are
  equal to one of the oracle's decodes.

### Locks

Every lock was compiled with `hls images lock-pip ... --server` using uv 0.11.16, and the
validation venvs were installed from the compiled `.txt` with `--require-hashes`.

| Lock | Pins | Notes |
|---|---|---|
| `asr-nemo-reference` | `nemo-toolkit[asr]` 3.0.0, transformers 5.17, torch 2.11 | `packaging` and `fsspec` are unpinned (lightning needs older ones). Built from source: antlr4. |
| `asr-funasr-reference` | funasr 1.4.29 | Built from source: jieba, oss2, antlr4. |
| `asr-moshi-reference` | moshi 0.2.13, torch 2.9.1 | moshi needs torch < 2.10. |
| `asr-hfnext-reference` | transformers 5.27.0 | datasets 5.2. |
| `asr-vllm-realtime-baseline` | vLLM 0.35.0 | torch 2.14, transformers 5.25.1. |

The image layers declare their `source_builds` (`Toolkit.source_builds`).

## Still pending

| Bundles | Waiting for |
|---|---|
| `nemotron35_transcribe` (5) | Two things: a vLLM 0.35 baseline image, since vLLM 0.35 serves the architecture natively but needs torch 2.14 and transformers < 5.26; and a B200 run of the 67 GB checkpoint. Its transformers 5.27 oracle path (`asr_hf_next.py`) was checked only on the meta device: config, processor, 32.4B-parameter model build and prompt. The checkpoint was not downloaded because the disk was full. The FP8 and NVFP4 configs also need `megakernels_quant`. |
| `canary_qwen_25b` (3) | A second checkpoint mount. The NeMo SALM names its LLM by hub id, and loading it needs `Qwen/Qwen3-1.7B`'s config and tokenizer (`asr_nemo.py` option `llm=`). It also needs a run on the 5 GB weights: the module was checked against the checkpoint's safetensors header only (1,718 keys and shapes match), for lack of disk. |
| `multitalker_parakeet` (4) | A second checkpoint: the `nvidia/diar_streaming_sortformer_4spk-v2.1` diarizer the model is gated by. It also needs an overlapped multi-speaker stream dataset, per-speaker transcripts on the wire, a cpWER metric, and a decoder that batches any subset of streams: NeMo's `SpeakerTaggedASR` steps a fixed batch with a shared step counter. |
| `whisper_v3_turbo.decstep_*` (2) | `tensor_step`, which is left to the tensor workstream. |

### Risks
- **Weak streaming baselines.**
  - The transformers streaming baseline for `nemotron35_asr_streaming` is far slower than real
    time at 64 streams. Its NeMo `.nemo` file would batch like Parakeet EOU (93 ms per chunk at 48
    streams), but NeMo 3.0.0's support for it is untested; the model card asks for NeMo main.
  - The streaming baselines are batching Python servers. The budget of one chunk of audio is
    provisional until each baseline is measured.
- **Batch drift.** FunASR, Canary (bf16) and NeMo Citrinet (1 of 8) are not fully
  batch-invariant. The oracles fix their batch size; the relative floors absorb the drift
  measured above.
- **Partial-result ground truth.** It uses utterance end times and a 2 s lag, not word times.
  The first e2e rows were mostly single 25 s utterances, which leave nothing to score, so the
  dataset now takes utterances of at most 12 s (`max_utterance_sec`). Every stream then holds 2
  to 9 utterances: 913 streams, against the 768 that st256 needs.
  A rerun of `parakeet_eou_120m.chunk160ms_st64` on 64 such streams (job 28855) gave these
  results:
  - 5,200 of 10,231 partials scored.
  - Reference = baseline: final 0.848, partial 0.942. PASS.
  - 10,293 of 10,295 replies equal the oracle's.
  - Server batched over 64 live streams: median 141 ms per chunk. It fell behind real time, with
    chunk r median 74.
- **HFASRReference gains a `target_language` field** (None by default). This adds a key to the
  reference fingerprint of the existing ASR tasks.
