# Fitting clean clips into the film (2026-12-30, `bench/fit_scene.py`, page `listen/dopasowanie`)

Nobody has listened yet. Everything below is measured against the original film's sound of the NotLD scene (56 lines), or marked as a guess.

## Found on the way
- **The present mix has the voice about 10 dB too loud against the film.** `scene_full.mix` in "one" mode assumes clips with a level of .05 (`u = .05`); the clips of `pick-llm` have .12-.26. The sum then went over the limit and the whole film was turned down by 8.6 dB.
- **Demucs takes the film's noise away together with the voice.** Under speech the separated background has 18 dB less noise floor than the film.
- Of the six hand-listed "leftover English scraps" the detector confirms three places (69.7-71.3, 211.2-213.0, 229.3-230.0 s) and clears three (44.3, most of 207.9-209.2, 258.2): neither detector hears speech and there is no voiced tone, so the original sound now stays. The hand note calls 44.3 a loose "Well...", so listen there. The radio's murmur at 66.4-69.7 s has .1 s of voiced tone left in. The detector also adds short word ends.

## What is measured, what is done
| Measured on the original voice | Done to the clip | Limits |
|---|---|---|
| spectrum in third octaves, near lines of the same speaker count more (15 s) | matching EQ; the clip's own colour is partly drawn to the speaker's mean, which evens out neighbours | -30..+8 dB |
| peaks against mean level | soft limiting | drive up to 2 |
| how fast sound dies away | room, found by trying 17 rooms on the clean clips | direct sound at least 3 dB over the room |
| harmonicity | noise that follows the voice | up to 25 % |
| loudness of that very line (K-weighted) | the same loudness; +0..3 dB if the background covers the Polish line more than the English one | lines under .8 s lean on neighbours |

Background: where nobody speaks (Silero VAD on the separated voice, also with the level evened out, + whisper words + the line list) the original sound itself plays. Under speech: the separated background, lifted by up to 6 dB per band towards the level of the pauses near by, the rest filled with noise, 80 ms soft edges.

**The radio came out of the measurement, without an `if`**: 5-14 dB brighter than the actors from 1.6 to 8 kHz, lowest harmonicity (4 dB against 6 and 9), so the clip gets +6..8 dB at 1.6-5 kHz and roughness. But the film's radio is about as loud as the actors and has no narrow band; "strongly noised and quieter" is a decision beyond the film. It is one override: `learn/fit/over-radio.json`, result in `learn/fit/radio-more/mix.wav` from 72.3 s (only this line is meant for listening there: the same run tested a silent line 13 and strength 0 on line 0).
**The room too**: none in the car, 0.5-0.8 s and 12 dB below the voice at the cemetery.

## Numbers (0 = the film; closer is better)
| | film | present mix | fitted |
|---|---|---|---|
| voice level against the film's, dB | 0 | +10.3 | +0.3 |
| jump of level between neighbouring lines, mean / largest, dB | 1.7 / 5.6 | 2.0 / 8.7 | 1.5 / 4.8 |
| spectrum of a line against the English line, dB | 0 | 6.2 | 3.3 |
| spectrum between neighbouring lines of one speaker, dB | 3.9 | 3.8 | 2.6 |
| noise floor under speech, dB | 0 | -17.7 | -2.9 |
| background just inside speech against just outside, median / worst tenth, dB | - | -5.3 / -19.1 | -1.8 / -6.5 |
| peaks against mean level, distance, dB | 0 | 1.3 | 0.6 |
| harmonicity, distance, dB | 0 | 2.5 | 2.5 |
| speed of dying away, distance, % | 0 | 28 | 25 |
| words lost or changed by whisper small, of 340 (clean clips: 29) | - | 29 | 37 |

Level and spectrum are matched to the very thing they are then compared with, so these rows show that the tools work, not that it sounds right. No clipped samples, no silent lines, no speech found in the background inside the scene.

Test with a known answer (film without speech + the film's separated voice, separated again): background under speech is off by -8.0 dB (music) and -10.2 dB (quiet place) after Demucs, +0.2 and -1.4 dB after the repair. Likeness of the wave to the true one (1 = the same): .91 -> .87 in music, .53 -> .36 in the quiet place: the level returns, the lost sound itself does not, noise stands in for it.

## Does not work, or not known
- Harmonicity is no nearer the film: Johnny's clips are rougher than the actor and nothing here makes a voice purer. The dying-away barely moved.
- Room: "some room or none" is recognised, its size is not (put on 0.8 s / -9 dB, found 0.3 s / -3 dB). Speaking style may pass for a room.
- Soft limiting and roughness are guesses: the same numbers can come from the actor's voice instead of the film track.
- 8 more words lost to whisper, one or two per line, mostly small ones ("w", "z"). No line is covered as a whole. The reason (dark sound or background) was not separated.
- Lines under about 1 s stay far from the English spectrum ("Słucham?" 8 dB).
- Not done: following the loudness inside a line; stereo place (the film is nearly mono).

## What an LLM or a person can override
JSON by line key, `"*"` for all: `strength` 0..2, `gain` dB, `noise` dB against the voice, `room` [s, dB], `low` / `high` Hz, `back` dB (only `"*"`). An LLM sees what the sound does not say: who is behind a door, turned away, on the phone, or that a radio should sound worse than it does in the film.

A silent clip is reported and left out.
