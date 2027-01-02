# Fast mode: can the actor's manner be carried onto Piper? (2027-01-02)

Called `--mode narrator --preset fastest` (engine `piper`) since 2027-01-02; `--mode fast` still works. `--preset fast` adds the check for broken words (below).
Planned: `lektor dub FILM --subs PL.srt -o OUT.mkv --mode fast`, no separation, whisper, LLM, card, retakes or judging.
Marks: [note] [transcript] [code] [measured] = by this study, on the laptop. One listener (the owner) everywhere. Films: Night of the Living Dead (1968), The Pay-Off (1930).

## What was built
| Way | Script | Reads from the actor | Changes | Voice | Verdict of the owner |
|---|---|---|---|---|---|
| energy | `bench/prosody_transfer.py` (`energy`, in `main`) | height against the actor's own usual, range, loudness of the line | the same three, Polish shape kept | Edge, PSOLA | 12-21, 12 lines: "sounds quite good" |
| whole curve | same file (`contour`) | pitch curve stretched over the line | whole melody | Edge, PSOLA | 12-21, 12 lines: "very wobbly" |
| stress | column `nacisk` of the same page | louder and higher words (whisper), an LLM picks the Polish word | +3 st, +4 dB, +15 % length | Edge, PSOLA | 12-21: no separate verdict found |
| energy per character | `bench/dub_profile.py:31` | as energy, plus the character's height | line level, then timbre | Edge, PSOLA, Chatterbox VC (card) | 12-22, whole scene: one actor is felt, but a foreign accent came back |
| word by word | `bench/word_prosody.py:593` | height and loudness of every English word; an LLM pairs the words | the paired Polish word | same | 12-22, 14 lines: best option so far; lost the sing-song |
| words + shape | `:627` | also the movement inside the word | the same, 30 % of Edge's kept | same | 12-22: "closest" |
| + rhythm, sample by emotion | `:775`, `bench/profile_bank.py` | also pauses, word lengths; sample calm / raised / shout | the same, peak moved to the Polish stressed syllable | same | 12-22: best version; still lacks the strong melody of "Idą po ciebie, Barbaro" |
| phrase, syllable, director | `:834` and below, `direct` at `:377` | smoothed phrase curve; syllables; an LLM's plan | whole melody | same | phrase v1 often liked, v2 rejected; director stiff |
| hand editor, hills | `bench/curve_editor.py`, `bench/hills.py` | the owner draws; peaks over a straight line | PSOLA | actor-voiced clips | editor: 8 of 14 lines changed, "robot" noted on 4; hills: "big improvement" (lines 55, 60, 56, 10) |
| stress rules | `bench/auto_stress.py`, now `bench/direct.py` | text and the chosen word, not the actor's curve | vowel height, consonant length | same | 12-26, 4 lines: "beautiful, very good round"; the next ten lines needed corrections |
| exact copy, Polish to Polish | `bench/repair_film.py`, `repair_notes.py` | an actress's melody and lengths | the same words, same language | generator clips | 12-29, 4 lines, several pages: rejected (breaks, trembling); partly our error in word borders |
| the actor's own line as the sample | X-Voice / Chatterbox (card) | everything, by itself | the voice is generated so | cloned voice | 12-21 "almost as it should be"; 12-23, 14 lines: closest to the original in 9 |

Piper was heard as it is and as a source for the voice changer. Before `bench/fast.py` none of these ways was put on Piper [transcript, code: nothing found].

## How faithful
- PSOLA obeys: a person's own melody on a synthetic reading of the same Polish sentence, correlation by syllable .89 to .93, plain reading .22 to .34 [note, `learning/abs.md`]. That needs the same words in the same language.
- Blind, 6 film lines, 1 to 5, higher = more human: Edge's own melody 4.5, the actor's contour 3.8 [note, `learning/naturalness.md`].
- Edited lines did not come closer to the actor's shape except one; they became wider than the actor's [note].
- English tune gives wrong Polish tune: "Dobra?" did not rise, a statement sounded like a question [note, `morning-2026-12-22.md` 11].

## What is detected
- Emotional or neutral, acted studio Polish, speakers not seen: height .78, all simple measures .81 (AUC, .5 = chance); which of five emotions: .53 right (chance .20). It needs the same speaker saying the same sentence otherwise, so it does not transfer to film [note].
- Anger in a real play: no single measure worked; learned per voice from judged examples it found the extremes (8 of 8) but not the order between [note, `learning/corpus-plan.md`]. Needs a big model.
- Stressed word: 13 of 16 judged clips, with aligned text [note, `learning/ear.md`].

## Without separation [measured]
Correlation with the separated voice, line by line. Cemetery scene, 56 lines; only this scene has a real background (voice about 3 dB over it).

| | loudness | range | height, speakers known | height, two groups by pitch |
|---|---|---|---|---|
| exact line times | .99 | .63 | .88 | .31 |
| times off by about .3 s | .90 | .59 | .34 | .05 |

- Clean scene (43 lines, 3 people), .3 s off: loudness .99, range .93, height .92 with known speakers, .59 in two groups.
- Same scene with the other scene's background added, speech over background 20 / 10 / 5 / 0 dB: height .96 / .97 / .69 / .41, range .92 / .77 / .67 / .37, loudness 1.00 / 1.00 / .97 / .86. Music was not tested apart.
- Filtering to 80-1200 Hz and keeping only very sure frames did not help on the whole.
- So: loudness is safe, range is usable, **height is not, unless the speakers are known and the times are right**.

## Transfer onto Piper [measured, nobody has listened]
56 lines, darkman and gosia, known speakers. Height: plain Piper .37, carried .87. Range: .11 to .68; median range actor 8.9 st, plain 7.4, carried 8.5. This shows that the tool obeys, not that it sounds good.

## Time [measured]
270 s of film, 118 s of speech, 56 lines, four slow cores, 2 threads, nice 19, laptop otherwise loaded (about 10):
sound out of the film 6.3 s (.6 to .8 for two shorter films), Silero 2.4, pitch of the lines 7.3, two Piper voices loaded 2, Piper 29 (48 in an earlier, busier run), pitch of Piper and PSOLA 6.6, mix with a stand-in track 12.6. Together about 66 s, i.e. **15 s per minute of film**.
Free machine, fast cores, steps side by side: perhaps 5 to 8 s per minute [estimate, from the .05 to .115 of real time Piper had in `bench.md`].

## Piper's controls [code, measured]
`length_scale` (tempo), `noise_scale`, `noise_w_scale`, `volume`, `sentence_silence`, `speaker_id`; no pitch, stress or emotion. With .75, 117 s became 94 s, not 88.
With the model patched once (`patch_voice_with_alignment.py` of piper-tts, needs `onnx`), it returns the time of every sound AND the stress marks: no aligner is needed. Checked on both voices, one sentence, sums equal to the length of the sound.
Trimmed of silence, Piper needs 1.15 times the actor's time (median); 10 of 56 lines over 1.35.

## One shift for the whole file [measured]
Silero and `subtitles.shift`: two scenes, known shifts of +3.7 and -11.2 s found within .05 s. The times were our own lines with small noise, not foreign subtitles.

## First version: `bench/fast.py PROJECT OUT.mkv [--plain]`
One process, one narrator: subtitles, sound, Silero, one shift for the file, loudness and movement of every cue, Piper sentence by sentence (tempo from the room, at most 1.35), melody by PSOLA, mix as in `voiceover.py`.
- From the actor: loudness against 10 lines on each side (made 1.6 times bigger, at most 7 dB, and .5 st for each dB, at most 3 st; the first version, 4 dB and no height, was not heard by the owner), movement x .7 to 1.6. Piper's own jumps in height between lines are taken back by .7. Height is only written to `learn/fast.json`. From the text: a yes/no question rises by at least 4 st over its last .3 s of voice, a statement falls by at least 2; an unfinished line ("...", a comma) is left alone.
- Audio description is left out when three things agree: no voiced sound, clearly quieter than the lines around, and Silero covers less than .6 of the cue. The detector alone is not enough: it missed two real lines of 56 in the cemetery scene (.00 of each covered). The rule dropped none of those 56 and all four descriptions of The Pay-Off; its numbers were set on these two scenes. Description over music will be read aloud.
- The Pay-Off, 78 s, shift found -1.65 s: starts within .3 s of the spoken words for 20 of 22 lines (worst .79) [measured].
- Time there: 54 s, on four shared cores at the lowest priority, load of the machine about 19: subtitles and sound 2.9, detector 13.0 (4.4 of a like run was loading the library), reading the actors 4.5, loading the voice 3.5, Piper 19.5, melody 2.7, mix 8.3. A 26 s piece with `--plain`, when the machine was freer, took 11.4 s.
- Word times of Piper (the patched model) are not used: nothing in this version needs them.
- Piper's package (`piper-tts` 1.9.2) is GPL-3.0-or-later; `fast.py` imports it.

### Five lines of the cemetery in three forms [measured, nobody has listened]
plain / energy (loudness, movement, ending) / energy with height (speakers known, so the best case). One voice, darkman.
- Loudness of the energy forms against plain: -3.0, +2.5, +1.3, 0, +1.1 dB. Movement: 4.8 to 5.6, 14.0 to 11.9, 7.2 to 11.7, 10.6 to 9.3, 3.2 to 4.4 st. Height form: -4.4, +2.8, +3.3, +.6, +2.7 st. So the difference is there, but small in most lines: in this scene 48 of 56 lines lie within 2 dB of the lines around them.
- The actor's movement in the question reads 26.7 st: an error of the pitch reading over the background. The limit of 1.4 holds it back.
- Clip report: the same faults in all three forms (tempo of the question .7 x and of "Idą po ciebie, Barbaro" 1.8 x the actor's, stress not on "ciebie", "Dżoni" written by the recogniser as "Johnny", which is not a fault). The teasing, drawn-out line is not carried at all: that is tempo and stress, which this version does not take from the actor. New faults: "Przestań" heard as "Przestan" with energy and "Przyston" with height, i.e. the pitch change costs clearness there.

Later: word stress from the times of sounds; height, if the subtitles name the speakers.
Do not carry: height over a shout or two speakers in one cue, anything with less than about 30 % sure voice, whisper (no pitch), lines under .4 s, the actor's curve or end of sentence.

## Broken words (`--preset fast`, 2027-01-02)

Both break words: Piper itself ("deskami" -> "dyskami") and the melody we lay on it ("cię pokona" -> "ciepło kona"). So the FINISHED line is listened to (faster-whisper small), and a broken one is said again and put in twice, with our melody and with Piper's own; the one with fewer faults goes.

- The recogniser counts a window of 30 s whatever is in it, so several lines go in together, with .8 s of silence between them; only the doubtful ones are then heard alone. 49 lines of two scenes: 52 s together, 167 s one by one (a laptop under load); the one line found broken alone was .15 off in the pack, over the limit of .07.
- It hears lost and wrong WORDS. A badly said sound which the recogniser repairs from sense stays unseen (`bench/sounds.py` could tell, but is dearer still).
