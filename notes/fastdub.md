# FastDub: how it works (read from source)

Source: PyPI sdist `fastdub-3.9.1` (homepage github.com/ndenissov/FastDub), read 2026-12-21. Core code is about 1,700
lines of Python; the parts that matter are `dubber.py`, `audio.py`, `voicer.py` and `ffmpeg_wrapper.py`. The PyPI
metadata gives no licence field (the older PyFastDub pages said MIT; not re-checked).

## Pipeline

1. **Parse SRT** with a hand-written regex parser and chardet for the encoding. Other formats go through
   `ffmpeg -i x.vtt x.srt` first.
2. **TTS for every line**, cached as `md5(text + voice).wav`. There are two engines:
   - `pyttsx3`: the OS voices (SAPI5 on Windows, eSpeak/eSpeak-ng on Linux, NSSpeech on macOS) plus RHVoice voices,
     which the project links to. This is the default and the reason it is called "fast": it uses classic,
     non-neural TTS.
   - `tortoise-tts`: neural with presets, very slow (Tortoise is known for minutes per sentence on a GPU;
     **estimate**, not measured here).
   - **Voice switching inside the text**: a line starting with `!:<voice name>` switches the voice from that line
     on. That is how it handles several speakers, by hand.
3. **Fitting** (`audio.fit`):
   - free time = the gap before the line + the line's duration + the gap after it;
   - if the clip is longer than the free time, `atempo` speeds it up to fit exactly, with no upper limit (atempo is
     chained for factors above 2);
   - the clip is then padded with silence in front: it starts at the subtitle start when it fits, otherwise it is
     centred by `--align` (default 2, meaning half the spare time in front);
   - the clips are **concatenated sequentially** with a running `total_duration_ms`, so an overrun eats into the next
     line's leading gap;
   - if the whole track ends up longer than the film, **the entire track is sped up uniformly** with `atempo`.
4. **Mix**:
   - `sidechaincompress` with the voice as the sidechain key (`level_sc` 0.8 by default, parameters passed through)
     plus `amix`;
   - or a plain `amix`;
   - then an mkv mux that copies the video, puts the new audio as the default track and the original as the second,
     and adds the subtitles. A watermark option re-encodes the video.
5. **Extras**: YouTube download and upload, and translation through the `translators` package (web translation
   services, one line at a time, no context).

## Assessment against the lektor design

| aspect | FastDub | lektor plan |
|---|---|---|
| engines | 2, built in (pyttsx3, tortoise) | external "codecs": OpenAI-style HTTP or a command template |
| duration fit | audio speed-up only, unbounded, so a long line can turn into chipmunk speech | text shortening by an LLM, using the measured duration, then a bounded speed-up |
| placement | sequential, drift propagates | absolute times, can move into actors' pauses (Whisper timings) |
| text for speech | raw subtitle text (tags, numbers, abbreviations as-is) | normalisation: numbers, abbreviations, names, interjections dropped |
| translation | line by line, no context, web services | the context batches from the MagneticPlayer subtitle plan |
| ducking | sidechaincompress (good idea, keep) | the same, or a volume envelope driven by the known cue times (more predictable) |
| cache | md5(text, voice) per line (good, keep) | the same plus engine, model and speed in the key; resumable |
| progress | tqdm for people | `--progress json` for MagneticPlayer |
| deps | pydub, pyttsx3, chardet, rich, tqdm (+ tortoise = torch) | stdlib + ffmpeg/ffprobe |

**Conclusion**: FastDub is a small, readable proof that the subtitles → TTS → atempo → sidechain → mux pipeline works.
What it lacks is exactly the part where the quality comes from: a neural voice, text adaptation, fitting on the text
side, and absolute timing. Turning it into a thin wrapper would mean rewriting `voicer.py` (the engines), `audio.fit`
and `dubber.dub_one`, which is most of the core. Writing lektor fresh is simpler. Worth taking from it:
`sidechaincompress` with the voice as the key, the md5 cache, and voice switching for dubbing (lektor would get it
from diarization or an LLM instead of manual `!:` markers).
