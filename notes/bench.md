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
