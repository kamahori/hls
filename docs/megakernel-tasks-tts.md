# Megakernel tasks: TTS and full-duplex speech (workstream `tts`)

This adds two kinds to `tasks/megakernels/`: `tts` (text in, speech streamed out) and `duplex`
(full-duplex conversations), and implements HLS core's `DuplexSessionContract`, which was a stub.

Ready now: **18 bundles** (15 `tts`, 3 `duplex`) over 4 models; 99 TTS and 10 duplex bundles stay pending:

| Model | Bundles | Family / backend | Gates |
|---|---|---|---|
| `kokoro_82m` (hexgrad/Kokoro-82M) | 6 (`ph20/100/400` x `b1/b32`) | `kokoro` package | audio vs the oracle's seeded synthesis (30 dB) |
| `csm_1b` (sesame/csm-1b, gated click-through) | 3 (`frame_st1/8/32`) | transformers 5.17 `CsmForConditionalGeneration` | greedy codes + codec audio (25 dB) |
| `parler_mini` (parler-tts/parler-tts-mini-v1) | 6 (`t10s/t60s` x `b1/8/32`) | `parler_tts` 0.2.3 | greedy codes + codec audio (35 dB) |
| `moshiko` (kyutai/moshiko-pytorch-bf16) | 3 (`frame80ms_conv1/8/32`) | `moshi` 0.2.13 | duplex greedy ids, frame lag |

Every other TTS and duplex bundle is pending with a per-model reason in its model card
(`TTS_PENDING` in `common/tts.py`, `DUPLEX_PENDING` in `common/duplex.py`; summary below).

## The `tts` kind (`common/tts.py`)

A config is a target speech length (`t10s`, `t60s`, `t10min`; `ph<N>` for the phoneme-driven
models, N characters of text; the `op=frame` configs are 10 s requests) and the requests in flight
(`b`, or `st` for the streaming configs). Blocks:

| Role | Block | What it builds |
|---|---|---|
| contract | `tts_stream` | `RequestResponseContract` + HLS's `TTSStreamProtocol` over http-sse; for a model with codes, `return_codec_codes` at its own width (`codec_groups`) and codebook size |
| dataset | `tts_text` | `TTSTextDataset` (`common/tts_data.py`): LibriTTS `dev.clean` (the commit `tasks/multimodal_tts` reads, via the `dev` config so only that split downloads), consecutive utterances joined until the target -- measured as the human reading's own duration, or in characters for `ph` -- in `lanes` closed-loop sessions |
| verifier | `tts_greedy_codes` | `GreedyCodesVerifier` (`common/tts_gates.py`): every served code teacher-forced through the oracle on the served prefix; a flip is a code that is not the oracle's argmax by more than 0.5 nats; fails over 2 % pooled or 10 % in one reply (64+ codes) |
| verifier | `tts_codec_audio` | `CodecAudioVerifier`: the streamed audio against the oracle's decode of the reply's own codes, log-mel PSNR (HLS's `logmel_psnr_db`, at the model's rate) >= the model's floor, length within 0.2 s |
| verifier | `tts_text_audio` | `TextAudioVerifier`: for a codeless (parallel) model, the audio against the oracle's own synthesis of the text with its noise seeded, same PSNR test, length within 0.25 s |
| scorer | `slo_latency` | `SloLatencyScorer` on `RequestLatencySLO` (time to the last audio frame) |
| baseline | `tts_server` | `servers/server_tts.py --family F`: the model's own package behind `TTSStreamProtocol`, batching what is in flight when the family batches (`Synth.batched`), whole utterance then streamed in 480 ms frames |
| images | `tts_<family>` | one locked image per family for baseline and reference (`TTS_STACKS`): `locks/tts-kokoro.txt`, `locks/media-reference.txt` (CSM), `locks/tts-parler.txt` (5 sdist-only packages built with setuptools from `cuda-setuptools`) |

**Why not HLS's own TTS gates.** `TtsReportFaithfulnessVerifier` grades a *sampled* decode by the
distribution the server reports (Qwen3-TTS samples all 16 codebooks), and `CodecFidelityVerifier`
is fixed to that codec's 24 kHz / 12.5 Hz. A megakernel task pins a deterministic decode instead
(greedy codes for the autoregressive models, a seeded noise source for the parallel ones), because
it grades a faster implementation of the same computation, so the gates are a greedy teacher-forced
gate (as the serve kind's token gate) plus a generalized codec/audio gate on HLS's log-mel PSNR.

**One oracle for every family.** `servers/tts_synth.py` holds a `Synth` per family:
`synthesize(texts, max_frames)`, `decode(codes)`, `teacher_force(texts, codes) -> greedy gaps`.
The oracle (`TTSSynthReference` / `TTSSynthEngine`, `common/tts_reference.py`: `Generate`,
`DecodeCodes`, `TeacherForce`) and the baseline server import the same module, so they prompt,
decode and vocode identically. Families:

- `kokoro`: `KPipeline(lang_code='a')` G2P + `KPipeline.infer`, voice `af_heart`, speed 1, every
  segment after `torch.manual_seed(0)` (the iSTFTNet source draws a random phase and noise).
  Non-autoregressive, so the audio gate compares against the oracle's own synthesis. The spaCy
  model misaki downloads at first use is pinned in the lock (`en-core-web-sm` wheel URL).
- `csm`: transformers `generate(do_sample=False, depth_decoder_do_sample=False)`, speaker 0;
  codes are the 32-codebook frames before the all-zero end frame; teacher forcing runs the backbone
  over text + served frames (codebook 0 at the position before each frame) and the depth decoder
  over `[0, c0..c30]` with that position's hidden state (its head scores codebooks 1..31). A snapshot
  that keeps transformers shards under `transformers.safetensors.index.json` (sesame/csm-1b) is read
  through a link directory that presents them under the names `from_pretrained` reads.
- `parler`: fixed description (voice "Jon"), the text as prompt, greedy on 9 DAC codebooks under the
  delay pattern; served codes are the undelayed frames the package hands its DAC decoder (captured
  at the decoder); teacher forcing rebuilds the delayed decoder input (BOS before each codebook's
  first frame) and scores codebook k of frame t at position t + k. The frame cap never passes 3,500
  frames (the decoder's 4,096 positions less the prompt), so `t60s` requests are cut at about 40 s.

## The `duplex` kind (`common/duplex.py`) and HLS's `DuplexSessionContract`

**HLS core** (`src/hls/spec/duplex.py`, `spec/contracts.py`, `artifact/artifact_client.py`):

- `DuplexSessionContract(ArtifactContract)`: `path="/v1/duplex"`, `transport="websocket"`,
  `protocol: DuplexStreamProtocol`.
- `DuplexStreamProtocol(WireProtocol)`: one conversation is one request. Client -> server: `start`,
  one `audio` message per frame (base64 PCM16, 24 kHz, 1,920 samples), `end`; server -> client: one
  `frame` per input frame (`audio`, `text`, `text_token`, and `codes` under `return_codec_codes`),
  then `done`. `decode_session` validates order, frame length and code range (a malformed session is
  an `ArtifactProtocolError`), and returns an `Envelope` with the model's audio (`AudioPayload` with
  `codec_codes`), its text, and `metadata["frame_lag_ms"]`: per frame, receive time minus the send
  time of its input frame. `trace_growth`/`stream_packet_bytes` are defined so `bounds_for` works.
- `WebSocketDuplexClient(ArtifactClient)`: sends the user's audio **in real time** (frame k at
  k x 80 ms) while reading the server's frames; `make_artifact_client`, `packet_wire_bytes` and
  `trace_growth` dispatch it for a `DuplexSessionContract`. Readiness is unchanged: a `POST` of the
  probe to the path, which the server answers 400.
- `DuplexFrameLagSLO(RequestLatencySLO)`: `r = mean frame lag / target_ms` per session, so
  `SloLatencyScorer` scores geometric-mean lag speedup over the baseline. (Named for duplex so it
  does not collide with the `asr` workstream's `stream_latency`; it is generic over any reply that
  records `frame_lag_ms`.)

Uses the `websockets` package, which the harness already has (through uvicorn) but `pyproject.toml`
does not name directly; the client imports it lazily.

**Blocks**: contract `duplex_session`; dataset `duplex_dialogue` (`DuplexDialogueDataset`: the
user's side of a 30 s turn-taking conversation, one LibriTTS speaker's consecutive utterances as
turns, each followed by 3 s of silence for the model, 1 s lead, padded to 30 s; 24 kHz); verifier
`duplex_tokens` (`DuplexTokensVerifier`); scorer `duplex_latency`; baseline `moshi_duplex`
(`servers/server_duplex.py`); images `duplex_moshi` (`locks/duplex-moshi.txt`: moshi 0.2.13 needs
torch < 2.10, so torch 2.9.1).

**The session decode** (`servers/duplex_moshi.py`, `Sessions`): per input frame, Mimi streaming
encode (never reset mid-session), one `LMGen.step` with `use_sampling=False`; the frame's `codes` are
the step's sampled ids (text token + 8 depth-transformer codes, in the delayed domain, read from
LMGen's hooks); the step's undelayed output, once the slot is past `max_delay`, is Mimi-decoded into
the frame's audio (silence before). Live sessions share one batched streaming state (`exec_mask` for
idle slots, a per-slot reset for a new session) -- the baseline batches live calls. The server warms
the step's CUDA graphs at startup.

**The gate** (`DuplexTokensVerifier`): the oracle (`DuplexReference`/`DuplexEngine`, `TeacherForce`)
encodes the user's audio with its own streaming Mimi, undelays the served ids (model stream k at
timestep tau = step tau + delay_k; the user stream runs one step ahead, as `LMGen`'s cache writes
it) and runs the checkpoint's own `LMModel.forward` over the whole session; every id the forward does
not mask is scored. Flip = gap > 0.5 nats; fails over 1 % pooled or 3 % in one session.

## Validation (B200 via Slurm; by hand, since HLS's substrates do not start on this host)

`val_tts.py` / `val_duplex.py` (scratchpad): build the task from its bundle, start the baseline
server on the real checkpoint, drive dataset requests through HLS's own client
(`HTTPArtifactClient` / `WebSocketDuplexClient`) and the task's protocol, run the task's verifiers
with the oracle in-process, then perturb the replies.

| Model (checkpoint run) | Baseline drive | Honest replies | Perturbed replies (all fail) |
|---|---|---|---|
| Kokoro (hexgrad/Kokoro-82M @f3ff357, locked stack: torch 2.11 + kokoro 0.9.4) | `ph100_b32`, 32 texts; `ph400_b1`, 8 texts | audio gate passes (worst 111 dB on the oracle's own GPU); deterministic on repeat | noise -20 dB: 12 dB; time-stretch 1.08: 10 dB + length; another reply's audio: 10 dB |
| CSM (eustlb/csm-1b @fef3206, media-reference stack) | `frame_st8`, 16 texts of 10 s, batched 8 | 0 flips of 114,112 codes; codec audio worst 32.4 dB; batch-8 vs single codes identical | 5 % codes replaced: 54 % flips, 17.6 dB; noise: 7.8 dB; stretch: 11.5 dB + length; another reply's audio: 0.9 dB |
| Parler mini (parler-tts-mini-v1 @0392b94, locked stack: torch 2.9.1 + parler-tts 0.2.3) | `t10s_b8`, 16 texts, batched 8 | 0.13 % flips (313 / 235,872, all within the 2 % / 10 % ceilings); codec audio worst 53.2 dB; deterministic on repeat | 5 % codes replaced: 18 % flips, 22.5 dB; noise: 8.7 dB; stretch: length; another reply's audio: -0.3 dB |
| Moshiko (kyutai/moshiko-pytorch-bf16 @2bfc9ae, locked stack: torch 2.9.1 + moshi 0.2.13) | `frame80ms_conv8`: 12 sessions of 30 s, 8 live at once; `conv1`: 3 sessions | 0 flips of 40,308 ids (conv8) and 10,077 (conv1); mean frame lag 18-36 ms at conv8, 15 ms at conv1 (budget 80 ms); the server's ids (conv1) equal an offline batch-1 replay for all 375 steps | 5 % ids replaced: 27 % flips; another session's ids: 1.9-2.3 % pooled and over 3 % per session; the package's default sampled decode: 6-34 % per session |

Calibration of the audio floors (per-utterance log-mel PSNR, a run fails on its worst utterance):

- Kokoro, `tts_text_audio`, floor **30 dB**: honest variants -- another noise seed 41.4 dB worst
  (median 42.3), the oracle on CPU vs on a B200 38.3 dB worst -- against another voice 9.5 dB, speed
  1.05 10.5 dB, -30 dB noise 13.1 dB, the weights rounded through bf16 16.8 dB worst (24 texts).
- CSM, `tts_codec_audio`, floor **25 dB**: the baseline's audio against the oracle's decode of the
  same codes 32.4 dB worst (cuDNN's TF32 convolutions); 5 % of codes replaced 17.6 dB.
- Parler, `tts_codec_audio`, floor **35 dB**: honest 53.2 dB worst; 5 % of codes replaced 22.5 dB.
- The greedy ceilings (2 % pooled / 10 % per reply for TTS; 1 % / 3 % for duplex) sit well above the
  honest batched baselines (0-0.13 %; 0 % for Moshi after the server's warm-up) and below every
  perturbation. A first duplex run without warm-up showed 0.33 % pooled / 0.65 % worst session.

Batched greedy decodes do not replay a batch-1 decode exactly (CSM's did; Parler's diverged after
0-4 frames for 3 of 4 texts, Moshi's batch-2 offline replay after 14 steps): bf16/fp32 batch
numerics move argmax near-ties. That is why every gate teacher-forces the served prefix rather than
comparing against a free-running oracle.

Not exercised: HLS's provision/drive/verify stages themselves (the substrates cannot start here),
the image builds from the new locks (the venvs were installed from the locks' pins; uv refused the
lock hashes of triton 3.5.1 under `--index-strategy unsafe-best-match`, so validation installed the
same pins without hashes), the long configs (`t60s`, `ph20`, `frame_st32`, `conv32`) beyond plan
construction, and the gated originals (sesame/csm-1b's transformers shards are read through the
same code; validated on the ungated eustlb/csm-1b, whose shards have the same byte sizes).

## Pending, and why

Model-level reasons (verbatim in each model card's `waiting_for`; `TTS_PENDING` / `DUPLEX_PENDING`):

| Model | Bundles | Why |
|---|---|---|
| `llasa_1b`, `orpheus_3b` | 6, 3 | the codec decoder is a second checkpoint (XCodec2, SNAC): needs a second checkpoint mount; the LM side is plain transformers |
| `f5_tts`, `melotts`, `maskgct`, `dia2_2b` | 4, 4, 4, 4 | second checkpoints (Vocos, BERT, w2v-bert + 4 Amphion parts, Mimi), plus repo-only code (melo, Amphion, dia2) or a reference clip per request (F5, MaskGCT) |
| `magpie_tts`, `fastpitch_hifigan` | 6, 4 | `.nemo` checkpoints: a NeMo image (shared need with the `asr` workstream's NeMo models) and a second checkpoint (NanoCodec, HiFiGAN) |
| `qwen3_tts_06b` | 5 | the Base checkpoint clones a voice from a reference clip per request, which `TTSStreamProtocol` does not carry |
| `vibevoice_15b` | 4 | next-token diffusion (fixed-noise latent oracle) and a reference voice per speaker |
| `kyutai_tts_16b` | 3 | an oracle replaying moshi's TTS state machine (script words forced at the model's own padding decisions); voices are a second repo |
| `chatterbox` | 6 | chatterbox-tts 0.1.7 pins torch 2.6.0 (no Blackwell build) |
| `cosyvoice3`, `indextts25`, `spark_tts` | 8, 6, 6 | repository-only code (not on PyPI) to vendor into an image; voice prompts per request (CosyVoice, IndexTTS); flow oracles at fixed noise; CosyVoice's `flowstep` configs need the tensor-step contract |
| `zonos3_mini` | 6 | Zyphra's zonos3 library is not on PyPI |
| `kani_tts2` | 6 | a non-transformers LFM2 variant plus a NeMo NanoCodec in another repo |
| `higgs_tts3` | 6 | its architecture is not in transformers 5.17 and Boson AI's package is not on PyPI |
| `fish_s2_pro` | 6 | dual-AR fish_qwen3_omni needs the fish-speech stack and a dual-AR greedy oracle |
| `xtts_v2` | 2 | XTTS vocodes GPT latents, not codes: the codec gate needs an oracle that reruns the GPT on served codes |
| `personaplex_7b` (duplex) | 3 | NVIDIA's moshi fork with persona / voice prompts on the wire; gated |
| `hibiki_zero_3b` (duplex) | 3 | a source-language (fr/es/pt/de) speech dataset and hibiki's end-of-stream handling; the moshi backend loads it |
| `minicpm_o_45` (duplex) | 4 | remote-code duplex API (1 s chunks, audio + video), its own backend and oracle |

The cheapest next steps: a second checkpoint mount in HLS (unlocks Llasa and Orpheus at once, the
same code path as CSM/Parler; and F5 / Dia2 / Melo partly), and a `voice`-clip field on
`TTSStreamProtocol` (Qwen3-TTS Base, F5, CosyVoice, IndexTTS, MaskGCT, VibeVoice).

## Changes to shared files

- `common/assemble.py`: `tts` and `duplex` kinds registered.
- `common/blocks.py`: removed the pending `tts_stream`, `tts_text`, `duplex_session`,
  `duplex_dialogue` lines (now provided by `common/tts.py` / `common/duplex.py`).
- `scripts/generate_megakernel_tasks.py`: `tts_blocks`, `duplex_blocks`, `other_waiting` (per-model
  reasons into model cards and bundle status).
- `common/tests/test_megakernels.py`: `test_every_ready_task_module_builds` gets a branch for the
  tts and duplex kinds (their own images, http-sse / websocket).
- HLS core: `src/hls/spec/duplex.py` (new), `spec/contracts.py` (the stub replaced),
  `artifact/artifact_client.py` (the websocket client and its dispatch).
- `tests/test_reachability.py::test_every_task_module_is_reachable_from_a_catalog_tasks_module`
  lists `servers/server_duplex.py` and `servers/server_tts.py` as orphans, as it already lists the
  base branch's `server_hf_asr.py` / `server_vllm_asr.py` (image-copied scripts no module imports).
