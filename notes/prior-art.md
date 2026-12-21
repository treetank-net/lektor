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
