# lektor: design (draft)

Status: draft 2026-12-21, updated as research lands. Nothing here is built yet, except what `proto/` shows.

## One sentence

`lektor` turns a video plus subtitles into an extra voice-over audio track: one narrator in the Polish "lektor"
style by default, a few voices, or an experimental dub. Like ffmpeg, it ships no models: speech, language models,
separation and diarization are external "codecs" it finds and calls.

## Position (owner, 2026-12-21)

A **standalone speech processor for films**: video + subtitles (or speech recognition) in, one new audio track out.
Whether that track is a lektor or a dub is the user's choice per run; both are first-class, on one pipeline:

| mode | voices | original speech | needs |
|---|---|---|---|
| `lektor` | one narrator (any voice, cloned or stock) | kept, ducked under the narrator (−14 dB, owner: OK) | TTS |
| `voiceover` | one per gender (pitch + LLM) | kept, ducked | TTS ×2 |
| `cast` | one per character, cloned (added 2026-12-23) | kept, ducked: the actor's own playing stays audible | diarization, cloning TTS; no separation |
| `dub` | one per speaker, cloned from that speaker's own lines (diarization) | replaced: accompaniment from separation + new voices | separation, speaker codec, cloning TTS |

The modes are rungs of rising accuracy and cost (owner, 2026-12-23): from the traditional lektor up to a dub. **The full dub is
the goal**; `cast` is an accepted half-way step. Each rung reuses the one below: the script and the clips made for `cast` go into `dub`,
which adds separation, more takes per line and stricter checks (same voice, melody, ending).

## Context (owner, 2026-12-21: "Whisper is accurate, but the situation gets lost")

The text stage must know the film, not just the line:
1. **Context pass**: one LLM call over the whole subtitle file → synopsis, characters (gender, pronunciation), glossary,
   register (`--context auto`, or a user file; `--about` adds what the user knows). Every script batch gets it.
2. **Translate and adapt in one pass** from the source-language subtitles (`--src English`), so the adaptation still
   sees the original; translating first and adapting a translation loses nuance.
3. **Who speaks**: diarization labels or SDH "NAME:" labels go with each line (grammatical gender, addressee).
4. **What happens**: SDH tags (`[door creaks]`, `♪`) are kept as context, never read; when the subtitles have none,
   an audio-event model on the separated accompaniment (PANNs / AST / BEATs / YAMNet, or CLAP with a text label set)
   can tag scenes (radio, scream, engine, storm). Later: audio-description lines read in long silences.
5. Neighbouring lines from the previous batch are passed as read-only context.

## Goals and non-goals

- Goals: good-sounding lektor from any subtitles on ordinary PCs; fully local possible; one small install (Python
  stdlib + ffmpeg/ffprobe); scriptable (MagneticPlayer, shell, other players); resumable; honest progress.
- Non-goals for v1: lip-sync dubbing, bundling models, a GUI, cloud accounts handled by lektor itself (a cloud
  codec is just another URL with the user's key).

## CLI

```
lektor run   VIDEO [--subs FILE|auto] [--lang pl] [--voice PROFILE] [--llm PROFILE|none]
                   [--timings words.json] [--mode lektor|voiceover|dub]
                   [--duck -14dB] [--max-speed 1.15] [--out OUT.mkv | --audio-only OUT.m4a]
                   [--progress json] [--cache DIR] [--dry-run]
lektor script  SUBS --llm P [--lang pl] -o SCRIPT.json   # only the text stage (adapt, normalise, condense)
lektor say     SCRIPT.json --voice P -o DIR               # only synthesis + fit loop
lektor mix     VIDEO DIR -o OUT                           # only the mix
lektor serve   [--port 8790]                              # HTTP for players and the browser extension
lektor codecs                                             # list detected backends (like ffmpeg -codecs)
lektor voices  [--voice P]                                # list voices a backend offers
```

The stages are separable so a player can run the cheap text stage early, users can hand-edit `SCRIPT.json`, and
the extension can call `serve` per cue.

## Codecs (backends)

A profile names a transport and its options, in `~/.config/lektor/codecs.toml` or on the command line.

| kind | transports | contract |
|---|---|---|
| `tts` | `openai` (POST `{base}/v1/audio/speech`, body `{model, voice, input, speed, response_format:"wav"}`), `cmd` (template with `{text_file}` `{out}` `{voice}` `{speed}`, or text on stdin), built-in `piper` shortcut (runs the `piper` CLI if installed) | returns a WAV; lektor measures it with ffprobe |
| `llm` | `openai-chat` (`/v1/chat/completions`: Ollama, LM Studio, llama.cpp, vLLM, cloud keys), `cmd` (`claude -p …`, `codex exec …`), `none` | JSON in, JSON out (schema given); validated |
| `separate` | `cmd` (e.g. a demucs CLI) | writes vocals / accompaniment WAVs |
| `diarize` | `cmd` | writes RTTM or JSON speaker turns |
| `vad` | built-in (ffmpeg `silencedetect`), or `--timings` from the caller (Whisper/Silero words) | speech intervals |

Detection (`lektor codecs`): `piper` on PATH, `ollama` on 11434, LM Studio on 1234, well-known TTS servers on their
default ports (probe `/v1/audio/speech` or `/v1/models`), `claude`/`codex` on PATH. Results are cached.

**CPU is the compatibility path (owner, 2026-12-21).** Every bundled model server must run on plain CPU, on any
architecture, even if slowly; a GPU is an accelerator, never a requirement. `tts_server.py --device auto` picks
cuda → xpu → mps → cpu. Measured for Chatterbox Multilingual: RTF 1.3 on a GTX 970, ~25–36 on a laptop i7-1265U
CPU (PyTorch and ONNX Runtime; `notes/bench.md`). Lighter engines (Piper, Pocket, Supertonic) stay usable in real time on CPU.

## Pipeline

1. **Ingest**: parse SRT/VTT/ASS (ffmpeg converts the rest); strip tags and speaker dashes; keep the timings.
2. **Script** (LLM, batched with context, like MagneticPlayer's translation plan):
   - merge short consecutive cues of one speaker into one reading unit;
   - mark cues to drop (interjections, "Tak.", "Hej!", names being shouted: audible in the original);
   - normalise for speech: numbers, dates, times, currencies, abbreviations ("dr" → "doktor"), Roman numerals;
   - names: a pronunciation spelling for the TTS ("Johnny" → "Dżoni"), kept in a per-film glossary;
   - in voiceover/dub mode: speaker gender (male/female/unknown) per unit;
   - a first condensation to a target length from the slot (chars ≈ slot seconds × the voice's measured
     chars-per-second; the rate is calibrated per voice on its first ~20 lines).
   Without an LLM (`--llm none`), rule-based normalisation (numbers via a small Polish number speller) and no
   condensation.
3. **Say + fit loop** per unit:
   - synthesise → measure the duration `d`; slot `s` = from the unit start to the next speech start (VAD/timings), or
     to the next unit start, capped;
   - `d ≤ s`: done; `d ≤ s × max_speed`: apply `atempo` (or the TTS's own speed parameter, which sounds better);
   - otherwise ask the LLM to shorten to `round(len × s × max_speed / d × 0.95)` characters, re-synthesise, up to
     2 rounds; if it still doesn't fit, allow up to `hard_max_speed` (1.3) and push the start up to 0.5 s earlier
     into silence; log it as "tight".
   - Cache key: hash(text, voice profile, engine, model, speed). Re-runs only redo changed units.
4. **Place**: absolute start times (not sequential concatenation), so one long unit can't shift the rest.
   Overlaps resolved by moving the later unit forward when there is silence, else trimming the speed budget.
5. **Mix** (ffmpeg, one filter graph):
   - voice track = units placed with `adelay`, `amix` (normalize=0);
   - ducking: a volume envelope from the known unit times (`volume=enable='between(t,a,b)'` with ramps), or
     `sidechaincompress` with the voice as the key; the envelope is more predictable and needs no tuning;
   - output: mkv with the original video copied, new track `language=pol`, title "Lektor (lektor)", default flag
     optional; or audio-only for players that load external tracks.
6. **Progress**: one JSON line per event: `{"stage":"say","done":120,"total":840,"tight":3,"eta_s":95}`.

## Modes

- `lektor`: 1 voice, ducking −14 dB, condensation on, interjections dropped.
- `voiceover`: 2 voices (male/female) from the script's gender marks.
- `dub` (experimental): separate → accompaniment + new voices per speaker (diarize), cloning from per-speaker
  reference clips when the TTS codec supports cloning; no ducking, voice replaces voice.

## MagneticPlayer integration

- The agent detects `lektor` on PATH (`lektor codecs --json`) and offers "Make lektor" on a title page and as an
  after-download step; it passes the aligned subtitles, `--timings` from its Whisper pass when present, and the LLM
  backend the user picked for translation (`--llm`).
- It runs `lektor run … --progress json` as a task (pause = SIGSTOP/SIGCONT, cancel = SIGTERM; cache makes resume
  cheap) and adds the result as an extra audio track (or keeps the audio-only file next to the video).
- MagneticPlayer keeps no lektor code beyond this call.
- Track titles must match the player's audio-kind rule (`lekt|lector|voice.?over|\bvo\b` → lector; "dubbing" →
  dubbing; server `mp_mpv.py`, phone `AudioSheet.kt`), so the phone's remembered `lector|pl` choice picks the new
  track automatically. lektor writes `title="Lektor (lektor)"`, `language=pol`; dub mode writes `title="Dubbing (lektor)"`.

## Browser extension mode

See `notes/chrome-extension.md` and `notes/realtime.md`. The extension reads subtitles from the page, and either
speaks with in-browser TTS or calls `lektor serve` on localhost (`POST /say {text, voice, max_s}` → WAV), which
reuses the same script and fit logic per cue with a lookahead window.

## Cast (owner, 2026-12-21)

- Natural text first: the narrator reads whole sentences in the film's own pace; no squeezing lines into telegraphic
  fragments to win half a second. Run-on subtitle cues become one unit.
- Lektor mode may use a small cast instead of one voice: each speaker (diarization or SDH label) gets a narrator of
  their gender, and two speakers of the same gender get different voices, so back-and-forth dialogue stays readable.
  This is not cloning: matching the actor's timbre 1:1 is the dub mode.

## Intonation director: situation first (owner, 2026-12-22 17:35, for later)

Not "the dub actor does what the original actor did" (the actor's melody copied onto Polish, even simplified by an
agent), but a director's decision: the agent first states the situation (who speaks to whom, what they want, what
the scene around is: lines before and after with speakers), then decides how a good Polish dubbing actor would say
the line there, and only then writes the melody score. The actor's melody is a reference for energy and pace: keep
what serves the situation, change what in Polish would mean something else (a rise that sounds like a question; a
taunt that sounds like help). Goal: neither stiff ("drętwo") nor pushy ("nachalnie"). Case that showed it: line 54
cut before "They're" reads "Coming for you, Barbra" = "I'm coming for you (to help)", the opposite of the taunt.

## Dub translation needs a length budget (owner, 2026-12-22 18:46)

Line 42: "Do you remember one time when we were small, we were out here?" (13 words, ~2.8 s of speech) became
"Pamiętasz, jak byliśmy tu mali?" (9 syllables). No melody adaptation can fit a long rambling English line onto a
short Polish one: the shape has to be squeezed (wide jumps per syllable) or the Polish stretched (drawl). A dub
translation (unlike lektor) should aim at roughly the original's syllable count and keep its phrase breaks
(isochrony), e.g. "Pamiętasz, jak kiedyś, jako dzieci, przyjeżdżaliśmy tutaj?". The translator prompt should get the
actor's syllable count and phrase lengths per line.

## Input hygiene found by listening (owner, 2026-12-22 17:49-18:46)

ASR cues from archive.org are off: 9 of 14 started after the first word, one held the next line's first words (42),
one a sound effect (42), one another speaker's shout missing from the cues (59, "John!"), one a noise after the last
word (38). Fixed in bench: clip = the aligned words (not the cue), words spelling the neighbouring cue dropped, another
speaker cut by pitch (> 12 st over the speaker's median), last word ends with its voice, pitch frames without harmonics
(HNR < 2 dB) dropped. Full fix: our own ASR + diarization + speaker-embedding check per segment.

**Edge whispers the last vowel (found 2026-12-22 21:00).** At the end of a sentence Edge's Polish voice drops into
creak (~70 Hz) and then whispers the last vowel ("północ(y)", "Barbar(o)"): loud, but with no pitch, so no pitch
re-synthesis can put a director's end tone on it (end tones right before voice swap: 10 of 14; "o" of "Barbaro"
inaudible after the swap). Fix: ask Edge for the line with a trailing " i" and cut the audio at that word's
boundary; the last word is then voiced to its end. End tones right after the voice swap: 6 of 14 -> 14 of 14 by
sign (`ends.py`: last 0.12 s minus the 0.35 s before; 54 only -0.5 st).

## The product: one command which makes sense without a conductor (owner, 2026-12-30 13:00)

The owner on `listen/aktor`: "quite good for dubbing untouched by a human", but the parts must become a finished product, not pieces which make sense only while an LLM conducts all of them.

`lektor dub FILM --subs FILE -o OUT.mkv [--llm CMD] [--script SCRIPT.json]`

Every stage reads and writes one project folder, has a default which needs no LLM and no hand, and can be run again alone. An LLM or a person may only OVERRIDE a file, never be needed to join two stages.

| Stage | Writes | Default without an LLM | Today |
|---|---|---|---|
| read | lines.json (who, when, English), voices / background | separation, word times, diarization | separation and word times automatic; who, times, radio typed by hand in `scene_full.T` |
| act | actor.json (stress, pauses, mood) | `actor_read.py` | automatic |
| write | script.json | Polish subtitles given: `direction.plain` | LLM + editor's pass; `--no-llm`: `bench/plain_script.py` from Polish subtitles |
| speak | takes | `script_goals.py`, `xvoice_run.py` | automatic; base voice samples (POOLT) chosen by hand |
| direct | corrected takes, choice.json | `direct.py`, `scene_script.py` | automatic |
| fit | out.mkv | `fit_scene.py` + mix | automatic, but the list of leftover English scraps in `scene_full.mix` is typed by hand |

Done when: a scene we have NEVER tuned on goes from film + subtitles to a dubbed file with one command and no edit in between, and the owner finds it as good as this one. Until then no new melody research, except the played lines (own sample of the actor, `script_goals.py`).

## The choices (2027-01-02)

One path, four independent choices: `--mode`, `--engine`, `--voice`, `--preset`. In `lektor`: `WORKS` = which mode goes with which engine and whose voices it takes (a new pair is one line there, plus the code which does it), `PRESETS` = what each preset fills in, `settings` = flags over preset over the project, `modern` and `modern_flags` = the only places which know the older names.

A measurement which changes no decision is not made. So `--checks none` and `broken` go another way from the recordings to the film (`bench/quick_take.py`, for a voice-over `voiceover.py quick`): no scores, no comparing with the actor, no melody correction, no bank of Polish lines, no LLM judging; stages `act` (without an LLM), `mix` and, without `--rounds`, `second` fall out. What stays: separation, recognising where each line is spoken, cutting what Chatterbox says after the last word, fitting to the film.

In `project.json`: `mode`, `engine`, `sample_length`, `takes`, `retries` (= `--rounds`), `checks`; what is usual is left out.

## Voice match: how alike, and how much sample (built 2026-12-31)

`lektor dub FILM -o OUT --voice-match full|half|low --sample-length shortest|short|medium|long` (a new project: full, medium); later `lektor match PROJECT [full|half|low] [--sample LENGTH] [--engine E]`, then `lektor run PROJECT`.

**`--voice-match` = how alike the voice is to the actor**, steered by moving the character's FINISHED recordings (stage `voice`; untouched copies in `learn/run/clean_whole`), so another setting needs no new recording: `full` not at all, `half` by 1 semitone of pitch and .5 of formants, `low` by 2 and 1. Sizes come from what an ear tells apart (`notes/voice-steps.md`: about 1.95 of pitch, 1.73 of formants). Each character always goes one way (`out/match/ways.json`), chosen so that the nearest two end furthest apart. A move which would put a man above about 162 Hz, or a woman below 205, is the careful one: .5 and .5, 1 and 1 (the owner: Tom, 185 Hz, two up is a touch too high). On six lines, before that limit: likeness .44 / .35 / .24, each step lower in 6 of 6. `lektor apart` gives a character a number by hand (1 up, 2 down at most) in the same way. The metrics are in `learn/run/match.json`.

**Until 21:30 of 2026-12-31 the SAMPLE was moved instead** (.5 and 1 semitone). Dropped: the steps were under the ear's threshold and the generator did not carry the pitch over. The two tables below are from that way.

Trial (`bench/apart_try.py`, Harry and Tom, six lines each, one take, the same draw; cosine to the actor's other film lines, higher = closer; ranges 95 %):

| moved by | likeness Harry / Tom | Harry-Tom (lower = easier to tell apart) | each with himself Harry / Tom | recordings with a broken phrase |
|---|---|---|---|---|
| nothing | .53 / .44 | .43 | .72 / .66 | 2 of 12 |
| 0, the same handling | .51 / .44 | .41 | .71 / .64 | 0 of 12 |
| .5 st = `half` | .48 / .37 | .32 | .71 / .61 | 0 of 12 |
| 1 st = `low` | .37 / .24 | .25 | .70 / .64 | 0 of 12 |
| 2 st | .20 / .10 | .19 | .71 / .69 | 0 of 12 |

The handling alone changes nothing that can be measured (.009, -.014 to .033). 0 over .5 st by .052 (.030 to .071), .5 over 1 st by .118 (.097 to .137), lower in 11 and 12 of 12 lines.

**Proof on the whole scene** (`bench/like_scene.py`, 2026-12-31 21:00; 27 recordings of three men, one take each, the same draw and length; likeness = cosine to the actor's other film lines, higher = closer; ranges 95 %, drawn over the lines):

| setting | likeness, all (nearest other man) | Harry / Ben / Tom | one voice Harry / Ben / Tom (higher = steadier) | between characters (lower = easier to tell apart) | recordings with a broken phrase |
|---|---|---|---|---|---|
| `full` | .43 (.20) | .53 / .32 / .45 | .73 / .52 / .67 | .26 | 7 of 27 |
| `half` | .39 (.19) | .52 / .29 / .36 | .76 / .53 / .66 | .25 | 6 of 27 |
| `low` | .31 (.20) | .41 / .26 / .24 | .73 / .57 / .66 | .23 | 5 of 27 |

`full` over `half` by .041 (.023 to .061, 20 of 27 lines), `half` over `low` by .083 (.063 to .103, 27 of 27), `full` over `low` by .124 (.094 to .155, 27 of 27): all three steps proven, for each of the three men the mean falls at each step, and the voice stays as steady as before. The steps are not even: the first is half of the second, and for Harry it is hardly there (.53 to .52). Price: at `low` 3 of 27 lines (0, 36, 37) are nearer to another actor than to their own (0 at `full` and `half`). Directions chosen: Harry and Ben down, Tom up. `full` is without the handling, `half` and `low` with it. Broken phrases are single takes before any retry; the difference between 7, 6 and 5 proves nothing. Not known: how it sounds to the owner.

**The first try: what the sample is made of** (now only `sample_from` in `project.json`, kept for work on the accent).

| setting | sample | likeness | takes with broken words |
|---|---|---|---|
| `full` | only the actor's film lines, the line itself last | .45 | 0 of 6 |
| `half` | the actor's film lines + one other Polish line of ours | .42 | 0 of 12 |
| `low` | only Polish lines of ours | .37 | 0 of 12 |

On the whole scene (`bench/like_scene.py`, 27 recordings of three men, one take each, the same draw and length; ranges = 95 %, drawn over the lines):

| setting | likeness to the actor (nearest other man) | one voice Harry / Ben / Tom | height off the actor | recordings with letters off > 12 % |
|---|---|---|---|---|
| `full` | .43 (.20) | .73 / .52 / .67 | 1.5 st | 4 of 27 |
| `half` | .39 (.18) | .76 / .57 / .70 | 2.9 st | 4 of 27 |
| `low` | .37 (.17) | .74 / .64 / .73 | 3.5 st | 6 of 27 |

`full` over `low` by .060 (.034 to .085) and over `half` by .043 (.019 to .066): proven here. `half` over `low` by .017 (-.006 to .037): NOT proven, so there are two proven steps, not three. The whole way down is short (.43 to .37, another man is at .20): at `low` every line was still nearest to its own actor. Price of `low`: the height follows the actor less. Not known: whether an ear hears the difference. The Polish lines come from a bank: two to four clear lines of each character are spoken first the full way and kept only without one lost word. A sample must never hold the sentence to be spoken (lost words in 7 of 24 takes with it, 0 of 24 without). Tried and dropped as knobs: X-Voice's pull (cfg 1-6: .49-.51), more passes, a voice changer (it copies the sound of the old recording, raises the pitch by 2.7 semitones, and loses words from the second pass on).

**`--sample-length` = how much sample X-Voice gets, time against steadiness** (until 2027-01-02 `--voice-sample`; `voice_match.py` still has the old names, in brackets below). `lektor match PROJECT` prints the numbers; they are in `learn/run/match.json`.

| level | sample given to X-Voice (all cleaned by Sidon, the film line always last) | time of one take, GTX 970 with its heat pauses | what it gives |
|---|---|---|---|
| `shortest` (fastest) | the film line itself; 7 steps of 2 passes | 4 times less than 16 steps of 3 passes, same sample (15 s against 64) | words whole on four lines; **known fault: a slightly metallic gleam now and then** (the owner heard it in one of three lines) and the wandering voice of `short` |
| `short` (fast) | the film line itself | 0.4-1.5 min at 32 steps, 0.35-0.75 at 16; it uses 7, about 2.6 times less | closest to the single line, the voice wanders between lines |
| `medium` (balanced) | a low and a middle line of the actor + the film line | 1-2 min at 32 steps, 0.9-1.25 at 16; it uses 10, about 1.7 times less | steadier voice, height still followed |
| `long` (high) | the same + more calm lines, up to 16 s + the film line | about 3.5 min at 32 steps, 1.3-4 at the 16 it uses | on four lines as steady as `medium` or a little better; not yet proven to be worth its time |
| old flag `--voice-sample off` | one constant sample, then a voice changer | | the older way; the voice changer brought an English accent |

The lines of the constant part are chosen by the program: 1.5-7 s long, the least typical quarter of the speaker's lines left out, then the most typical one of the low third and of the middle. A speaker with fewer than three usable lines gets the film line alone.

**The numbers and how far to trust them** (`bench/voice_same_check.py`, `bench/voice_match_check.py`; 88 clips, one actor, so other films are still to be checked):

| number | better | checked | do not use it for |
|---|---|---|---|
| one voice: cosine between different lines, Polish against Polish | higher | another random draw moves it by .01 at most; a line of another man told apart in every case; balanced above fast in 99 % of drawn sets of lines | different sets of lines; fewer than 5 lines; without `kept` |
| kept / height off: the actor's rises between lines left in ours; distance from his pitch | kept near 1, off near 0 | ways H and I, rejected for speaking calmly, get kept -.05 to .3; the accepted ones .9 to 1.1 | |
| himself (nearest other actor) | higher | Ben .48-.56, other men .18-.19 | small differences: it compares Polish with English |
| words: no broken phrase (speech recognition; the worst 10 letters in a row, broken from 40 % off, short lines from 10 % of all) | more | names the lost phrases of the cellar scene which the mean over a recording hid; 1 false alarm in 29 clips the owner had judged | proof of good pronunciation or accent |

A warning is printed when a number is bad or cannot be trusted. The choice of takes uses `one voice` (against the best take of the same line) and the height; it cannot reject a line, only prefer.

**`lektor apart PROJECT WHO=SEMITONES ... | off` = telling similar characters apart** (the owner's idea, built 2026-12-31). The character's SAMPLE is moved, pitch and formants together, before the generator reads from it; one constant number per character, the same in all lines, kept in `project.json` (`voice_apart`); a semitone up or down at most (the owner's ear: more stops sounding natural; one listener, two characters). Off unless asked for: Harry and Tom, whose two actors are alike in the film, are told apart in Polish without it. Trial, six lines each, Harry down and Tom up by 0 / 1 / 2 / 3 semitones: likeness between them .43 / .25 / .19 / .19 (lower = easier to tell apart), each with himself unchanged (.66-.72), likeness to the actor Harry .53 / .37 / .20 / .13, Tom .44 / .24 / .10 / .06. The price is therefore likeness to the actor. When the program should propose it by itself is not known: Harry-Tom at .43 (between single lines) did not need it, so the limit lies above that.
