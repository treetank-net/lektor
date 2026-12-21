# Prior art: how existing tools fit speech into subtitle slots

Read from source on 2026-12-21 (shallow clones / sdists in `~/.cache/lektor-bench/src/`), except where marked
"from README".

| tool | text-side fit | audio-side fit | measured or estimated duration | engines | diarization / separation | LLM |
|---|---|---|---|---|---|---|
| **FastDub** 3.9.1 | none | `atempo`, unbounded; whole track sped up if it overruns the film | measured (after TTS) | pyttsx3 (OS voices, RHVoice), tortoise | none; manual `!:voice` markers | none |
| **VideoLingo** (local clone, `~/projects/personal/VideoLingo`) | LLM "trim" prompt exists, but the second trim is **commented out** ("No longer perform secondary trim") | groups 1–5 lines into chunks, speed factor per chunk, accept ≤ 1.2, max 1.4; overruns are **cut off** | **estimated before TTS** by syllables (en/zh/ja/fr/es/ko); other languages, Polish included, fall back to word count × 0.22 s | edge, OpenAI, Azure, fish, GPT-SoVITS, F5 (302 API), custom | Demucs (vocals), WhisperX | translation, summary, terms |
| **open-dubbing** (Softcatalà) | none | ratio = measured dub / window, rounded up; window extended to the **start of the next speech** (detected); speed ≤ **1.3**, then it stays too long | measured | Coqui, MMS, Edge, OpenAI, **CLI template** (`command` + `output_pattern` in JSON), **HTTP API** (`GET ?voice=&text=`) | Demucs + **pyannote** + voice gender classifier | none (NLLB / Apertium MT) |
| **pyvideotrans** | none | audio speed-up with rubberband (max rate setting, default 50) **and video slow-down** (PTS, max 10×), clip by clip | measured | many, incl. F5, CosyVoice, GPT-SoVITS, Edge | Demucs/UVR options | translation (Ollama etc.) |
| **subtoaudio** (from PyPI page) | none | tempo / speed change | measured | Coqui | none | none |
| **TTS Audio Suite** (ComfyUI, ex ChatterBox SRT Voice, from search) | none known | SRT timing modes (stretch / pad) | measured | Chatterbox (multilingual from v3.3), F5, others | none known | none known |

## What this tells us

1. **Nobody closes the loop on the text side.** Every tool fits by changing playback speed, and pyvideotrans even
   slows the video down. VideoLingo had an LLM trim step and switched it off. Its estimator also has no Polish rule,
   so for Polish it would count words. The only safe fit is to measure the synthesised audio and shorten the
   **text**, which is lektor's core idea, and it is unclaimed.
2. **Speed caps converge on about 1.2–1.4×**: VideoLingo accepts 1.2 and tops out at 1.4, open-dubbing stops at 1.3.
   That matches the rule of thumb that above roughly 1.3× synthetic speech starts to sound hurried. Lektor:
   speed-up ≤ 1.15 by default and ≤ 1.3 hard; past that, shorten the text.
3. **open-dubbing already has "codecs"**: a TTS backend that is just a command template in JSON, and one that is a
   custom HTTP API. It proves the idea works. Lektor would standardise on the **OpenAI `/v1/audio/speech` shape**,
   which many local servers already speak, plus a command template like theirs.
4. **"Window until the next speech" (open-dubbing)** beats "window until the next subtitle" (FastDub, VideoLingo):
   subtitles often end before the actor stops talking, and voice activity detection on the original track finds
   the real gaps. Lektor gets this from MagneticPlayer's Whisper/Silero timings when available, otherwise from an
   ffmpeg `silencedetect` pass.
5. **The dubbing tools are heavy**: Demucs, pyannote, WhisperX and torch in one environment. That is exactly the
   install pain the ffmpeg-style design avoids. Lektor should treat separation and diarization as optional
   external steps too.
6. Ducking: FastDub's `sidechaincompress` with the voice as the key is the simplest good mix. The dubbing tools
   replace the vocal stem instead (Demucs), which is the dubbing path.

## Second look (2026-12-21 22:05, after owner: "integrate, don't rewrite")

Read from the same clones (`~/.cache/lektor-bench/src/od`, VideoLingo local clone).

- **open-dubbing** (Softcatalà, Apache-2.0, 0.2.3, last commit 2025-07-08) already does most of the dub path that
  lektor re-implemented this week: pyannote diarization, a voice gender classifier, a voice per speaker chosen by
  gender (`assigned_voice`), Demucs, faster-whisper, NLLB/Apertium MT, TTS backends incl. OpenAI-compatible,
  CLI-template and HTTP API. Its review loop: every utterance lives in `utterance_metadata_XXX.json` (start, end,
  speaker_id, text, gender, translated_text, assigned_voice, speed, for_dubbing, hash); edit the JSON and run with
  `--update` to re-render only what changed. Part of a family with **subdub-editor** (web editor) and
  **dubbing-service** (web service). Input is always ASR (no existing-subtitle input), no LLM translation, no
  lektor mix (it replaces the vocal stem), no text-side fitting.
- **VideoLingo**: summary + terminology pass (`terminology.json`), translation with previous **and following** lines,
  two passes (faithful, then reflect → expressive), every step logged to `output/log/*.xlsx|json`.

Reinvented here and available there: diarization (ours: ECAPA + clustering; theirs: pyannote), gender (ours: pitch
split; theirs: classifier), voice-per-speaker casting, OpenAI/CLI TTS codecs, film context pass, an editable
per-line metadata file. Still unclaimed: existing subtitles as input, LLM translation with film context for
voice-over, the lektor mix (duck, keep the original), shortening the text after measuring the synthesised audio.

### Diarization without a token: sherpa-onnx (measured 2026-12-21, laptop CPU, nice 19)

Scene 2:00–8:00 of the DVD clip (Demucs vocals, 360 s; 57 subtitle lines: Johnny, Barbra, a radio announcer).
sherpa-onnx 2.0.4, pyannote segmentation 3.0 (ONNX, 6 MB, GitHub release, no token) + 3D-Speaker ERes2Net
embeddings (26 MB). Each subtitle line gets the speaker with the largest overlap; errors counted by hand.

| method | clusters | wrong lines (of 57, lower better) | notes |
|---|---|---|---|
| sherpa, threshold 0.5 (default-ish) | 25 | n/a (over-split) | every few lines a new speaker |
| **sherpa, threshold 0.9** | 4 | **2** (Barbra's "He'll hear you…", "Johnny!" put with Johnny's spooky voice) | radio its own speaker; Johnny's "They're coming to get you" voice its own cluster |
| sherpa, 3 speakers given | 2 used | 2 (same lines) | radio merged into Johnny |
| ours, ECAPA + clustering 0.3, min 15 s | 3 | about 8 | short shouts misassigned |

Time: about 2 minutes for 6 minutes of audio (RTF ≈ 0.33). Two final screams got no speaker (no speech segment).
Conclusion: use sherpa-onnx (threshold ~0.9) as the token-free diarizer, both in lektor and as a patch for
open-dubbing's pyannote step; retire proto/diarize.py's clustering.
