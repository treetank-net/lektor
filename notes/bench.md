# Benchmarks (measured)

Everything here is **measured** by us unless marked otherwise. Corpus: `bench/corpus-pl.txt`, 30 Polish lines
(short replies, numbers and times written as digits, foreign names, two very long lines, a tongue twister).
Outputs and logs: `~/.cache/lektor-bench/out/<run>/` (laptop), `jmpc:~/.cache/lektor-bench/out/` (jmpc).
Listening page: `~/.cache/lektor-bench/listen/index.html` (`bench/make_listen_page.py`).

Columns:
- **RTF** = synthesis seconds ÷ seconds of audio produced. Lower is better; < 1 = faster than real time.
- **first line** = seconds to synthesise line 0 (24 chars) in full; **first chunk** = seconds to the first streamed
  audio chunk (Pocket only). Lower is better; this bounds per-cue latency in a live mode.
- **WER** = word error rate of Whisper medium (int8, CPU) transcribing the synthesised lines against the input text,
  after lowercasing and stripping punctuation. Lower is better (0 = every word recognised). It is a proxy for
  intelligibility, not for naturalness. Digits in the input ("7:45", "1968", "250") make it pessimistic for every
  voice alike: Whisper may write the spoken number differently from the input.
- **chars/s** = input characters per second of audio (speech rate at speed 1; higher = faster speaker). Piper's
  numbers include its leading/trailing silence; lektor trims it (gosia: 12.2 here vs ~16 after trimming).
- **RSS** = peak resident memory of the process, MB.

## Laptop (i7-1265U, 10 cores / 12 threads, no GPU, 30 GB), 2026-12-21

| voice | engine | RTF | first line s | WER | chars/s | RSS MB | load s |
|---|---|---|---|---|---|---|---|
| gosia (f) | Piper medium, ONNX | 0.051 | 0.11 | 6.4 % | 12.2 | 295 | 0.4 |
| darkman (m) | Piper medium | 0.115 | 0.30 | 10.7 % | 12.4 | 297 | 0.8 |
| mc_speech (f) | Piper medium | 0.051 | 0.08 | 5.6 % | 16.4 | 254 | 0.5 |
| reference.wav clone | Pocket TTS pl 6L fp32, **1 thread** | 0.68 | 2.5 (first chunk 0.18) | 8.6 % | 11.1 | 1214 | 42.7* |
| reference.wav clone | Pocket TTS pl 6L int8, **1 thread** | 0.44 | 1.9 (first chunk 0.08) | 13.3 % | 11.4 | 1176 | 1.9 |

\* first load includes downloading the weights from Hugging Face.

Notes:
- Pocket ran on one thread by accident (pocket_tts resets torch's thread count while loading; fixed in
  `bench_pocket.py`). Even so it is faster than real time on one laptop core. Re-run with 4 threads pending.
- Pocket voice = the model card's own reference clip (a Polish audiobook reader), i.e. a cloned voice.
- int8 is 1.5× faster than fp32 but Whisper misread more of its lines (13.3 % vs 8.6 %); listen before choosing.
- Published for comparison (model card, other test set, "desktop CPU"): Pocket pl RTF 0.21 fp32 / 0.11 int8,
  WER 8.5 % / 8.7 %. Not directly comparable with ours.

## jmpc GTX 970, quick run 2026-12-21 22:51–22:59 (owner-approved, Encode paused and resumed)

Measured. RTF = synthesis time ÷ audio length (lower is faster, < 1 is faster than real time).

| job | result |
|---|---|
| Demucs htdemucs, GPU, 5 min of film | **27 s wall** incl. model load (laptop CPU: 7:27), RSS 2.6 GB |
| Chatterbox Multilingual, default voice, 10 corpus sentences | RTF **1.32**, load 16.5 s, first line 6.4 s, peak VRAM 3258 MB (of 4096), 11.8 chars per audio second |
| Chatterbox per-line test, 10 film cues | RTF flat 1.33, mapped 2.50 (one line took 27 s), perline 1.55 |

Prosody follow-through (Pearson correlation between the original actor's line and the Polish line, 10 lines,
higher = follows the original more; `bench/prosody.py score`):

| variant | loudness | pitch level | pitch range |
|---|---|---|---|
| flat (built-in voice) | −0.23 | 0.28 | −0.12 |
| mapped (actor voice, exaggeration from loudness) | −0.27 | 0.36 | −0.47 |
| perline (the cue itself as the voice reference) | **0.36** | **0.99** | **0.78** |

Caveat: with 10 lines these are rough. The pitch-level correlation of "perline" mostly reflects that each line
inherits its speaker's voice (Johnny low, Barbra high), not line-by-line intonation; pitch range (0.78) is the more
telling number. The resemble-perth watermarker needs `pkg_resources` (setuptools < 81); the bench scripts fall back
to perth's DummyWatermarker.

## Chatterbox Multilingual on the laptop, 2026-12-21 23:20–23:43 (measured)

RTF = synthesis seconds per second of audio, lower is better (1.0 = real time). Same 3 Polish sentences, default
voice, `nice -n 19`. Noisy: an Android emulator from another session was using ~165% CPU at the same time.

| Variant | load | RTF per sentence | RTF w/o 1st | peak RAM |
|---|---|---|---|---|
| PyTorch CPU (`bench_chatterbox.py --device cpu`) | 47 s | 33, 36, 36 | 36 | 6.6 GB |
| ONNX Runtime CPU, LM q4 (`cbx_onnx_bench.py --ep cpu`) | in 1st | 69, 37, 14 | 24 | n/m |
| ONNX "OpenVINO GPU", LM q4: **fell back to CPU** | 171 s decoder | 58, 27, 18 | 22 | n/m |

For comparison: GTX 970 (jmpc) RTF 1.3.

- **The Iris Xe was not used.** OpenVINO said "Device GPU is not available": the laptop has no working OpenCL
  driver for Gen12. Only `intel-opencl-icd-legacy1` 24.35 is installed, which covers older generations; the main
  `intel-opencl-icd` is removed (only its .icd file remains, and the library is missing). clGetPlatformIDs returns -1001.
  To try the iGPU, install the current Intel compute-runtime (intel-opencl-icd + intel-igc-core-2 + libigdgmm12).
- **The onnx-community ONNX export cannot speak Polish.** Its text embedding has 2352 rows, but the multilingual
  tokenizer (same ids in ResembleAI's `grapheme_mtl_merged_expanded_v1.json`, 2454 tokens) maps ą ę ś ż ź ć ń to
  2360–2366, so the Gather crashes. For the timing above the bench strips those diacritics (same token count).
  Fix: copy the 2454-row `text_emb` from the PyTorch checkpoint into embed_tokens.onnx (not done).
- Estimate: per-line dub of the 2:00–8:00 scene (~2.5 min of speech) at RTF 25–35 ≈ 1–1.5 h on the laptop CPU,
  vs ~4 min on the GTX 970.
