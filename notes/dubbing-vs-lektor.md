# Dubbing vs lektor: what each needs

Status: structure and reasoning written 2026-12-21. Costs get filled in from `notes/bench.md` (measured) and
`notes/tts-landscape.md` (published) as they come in.

## The three products

| | **lektor** (Polish voice-over) | **"UN-style" voice-over** | **dubbing** |
|---|---|---|---|
| what the viewer hears | the original track ducked (~-12 to -18 dB under speech), one narrator reading the translation | the same, but per-speaker voices (male/female), the original audible underneath | the original voices **removed**; new voices per character, ideally the actors' own timbre, emotion and timing |
| voices | 1, a neutral reader (the convention is deliberately flat) | 2–4 generic voices, chosen by speaker gender or cluster | 1 per character, cloned from the original |
| who speaks | not needed | needed: diarization or gender per line | needed: diarization plus character identity across the film |
| original audio | kept, ducked | kept, ducked | music and effects stem only (vocal separation) |
| timing tolerance | loose: may start a little late and skip lines, viewers expect it | loose | tight: must start and end with the mouth (lip-sync is a stretch goal) |
| emotion | none wanted | little | essential, or it sounds like a robot over a drama |
| text | condensed (lektors condense a lot) | condensed | full, must match the length of the mouth movements |
| failure mode | one too-fast line | a wrong gender here and there | a wrong voice, wrong emotion, leftover original voice, sync drift: all very visible |

## Pipeline pieces and who needs them

| piece | lektor | voice-over | dubbing | tool options (local) |
|---|---|---|---|---|
| subtitles (target language) | ✔ | ✔ | ✔ | MagneticPlayer: download, Whisper, LLM translation |
| speech timing on the original (VAD, word times) | helps | helps | ✔ | Silero VAD / Whisper word timestamps (already in MP) |
| text adaptation + measured fit loop | ✔ core | ✔ | ✔ (harder: fixed length) | LLM via the "codecs" |
| TTS, one voice | ✔ | | | Piper (CPU), Chatterbox, XTTS |
| TTS, several voices / cloning | | ✔ (presets) | ✔ (zero-shot cloning from ~6–10 s of the actor's clean speech) | Chatterbox, XTTS-v2, F5, CosyVoice (see landscape) |
| speaker diarization | | ✔ | ✔ | pyannote (HF token, gated model), or cheaper: gender classifier per line, or the LLM guessing from the dialogue |
| vocal separation | | | ✔ | Demucs htdemucs / UVR MDX models; heavy |
| emotion transfer | | | ✔ | Chatterbox "exaggeration", reference-clip based models (cloning from the same line carries emotion) |
| mix | ducking (sidechain) | ducking | music+effects stem + new voices, room reverb match | ffmpeg |

## How hard each is, in practice

- **Lektor** is the sweet spot. Every piece exists and is cheap, the convention forgives imperfections, and Polish
  viewers already accept it. Most of the quality comes from the text (condensing, normalisation) and the fit loop,
  not from the voice model. A Piper voice is acceptable to many people; Chatterbox-class makes it pleasant.
- **Voice-over with 2–4 voices** is a small step up. The only new piece is "who speaks": a gender guess per line is
  enough. That could be an audio classifier on the original line, or the LLM reading the dialogue, which often knows
  from grammar: Polish past tense is gendered ("zrobiłem" / "zrobiłam"), and the translator already has to decide
  it. Ducking stays, so leaks are fine.
- **Real dubbing** multiplies the cost and the ways to fail:
  1. Separation leaves artefacts. Music and effects with the voice cut out sound "holed" in dense scenes, and
     Demucs on a whole film is a heavy job (see bench).
  2. Diarization of a film (overlaps, whispers, off-screen voices) is error-prone, and each error is an audible
     voice swap.
  3. Cloning needs clean reference audio per character. Separated vocals carry reverb and artefacts that the
     clone copies.
  4. The text must match the original length closely, which pushes the LLM into the lip-sync translation problem
     (published research: duration-aware MT, arXiv 2508.08550).
  5. Licensing: cloning actors' voices for personal viewing is a legal grey zone. Publishing it is not grey.

## Recommendation

1. **v1: lektor** (one voice, ducking, fit loop) as the product.
2. **v2: voice-over** with a male and a female voice. The gender per line comes from the translation step: the LLM
   marks it, and MagneticPlayer's translation plan already wants a gender/register mark.
3. **Dubbing as an experiment mode** behind external steps: `--separate demucs-cmd`, `--diarize pyannote-cmd`,
   `--clone`. Same CLI, same codecs, no heavy dependencies in lektor itself. Judge it on one or two public-domain
   films before promising anything.
