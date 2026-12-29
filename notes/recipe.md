# What got us to bearable clips, and what of it carries to another language (2026-12-23)

Evidence is one listener, one film scene, 14 lines, Polish. "Carries over" is reasoning, not a test, until a second language is tried.

| # | Rule | How we learned it | Tied to Polish? |
|---|---|---|---|
| 1 | A model that speaks the target text straight in the actor's voice, not a neutral voice converted afterwards | blind, 2 lines: sounds 2.0 against 1.5 (0-2) | no, if the model knows the language |
| 2 | The original line itself as the voice sample carries the acting over | blind, 14 lines: closest to the original 9, old chain 4, general sample 1 | no |
| 3 | ...but the voice then drifts from line to line; a general sample holds it better (similarity 0.33-0.35 against 0.28-0.32) | the owner heard it in the scene, then measured | no |
| 4 | Make several takes and choose; never bend the pitch of a finished clip | blind, 2 lines: untouched 2/2/2, bent 2/1/1 (sounds/accent/audio) | no |
| 5 | Played lines follow the actor's melody, plain ones a neutral reading in the target language | the owner's objection on "They're coming to get you" | no, needs any neutral TTS |
| 6 | Translate the intent, not the words: a tag that asks for agreement, word order that puts the stress on the right word | his comments on 6, 20, 42, 52 | the rule no, the solutions yes |
| 7 | Cheap rejects: cut ending, lost word, wrong rise or fall at the end | faults he kept naming | no |
| 8 | Judge the whole scene, all lines dubbed | clips fine alone failed in the film | no |

What did not work as THE criterion: distance to the actor's melody (agreed with him on 5 of 7), real-or-synthetic classifier (prefers
flattened melody), Whisper confidence alone, naturalness scores (see dub-measure.md). So the plan is a chain of rejects plus a choice among
what is left, not one number for "good".

Test for another language without the owner: same scene, same rules, nothing tuned, one native speaker marks only the lines that bother
them. If most lines pass as they did in Polish, the recipe carries over.

## Melody: how to give a flat line emotion (2026-12-24, worked out with the owner)

Heard by one listener on five Polish lines, so a working hypothesis. It corrects rule 4: bending a finished clip hurt when the actor's whole curve was laid over it,
but a few hills on the right syllables were "a big improvement".

1. **Take first.** Choose an unhurried, clean take that has movement of its own. A bad take cannot be saved (56: the same hills irritated on the old clip, were "very good" on others).
2. **Line.** One nearly straight line per phrase gives the direction: where the sentence is going. A new one starts at a comma or full stop where the voice jumps ("Barbara", "huh?").
3. **Hills.** Emotion is the distance from that line: peaks AND valleys. Raising everything is not enough, though a higher voice adds drama. Aim at about the actor's own distance
   (liked versions 0.8 to 1.9 of it, disliked mostly under half, one at 0.85).
4. **Place.** The word with the same meaning as the one the actor stresses, on the syllable the target language stresses, unless the sentence naturally wants another word.
5. **End.** An unstressed last syllable falls (Polish "dziec-ko"), even where the original ends on a stressed one ("child").
6. **Kind of line.** Sing-song or teasing lines live by the line itself (52), ordinary emotion by the hills. Mark lines plain / emotional / put on; do not tune the strength on the last kind.
7. **Limit.** Shifts over about 7 st start to sound distorted; then look for another take.
8. **Tempo** is used for stress too and is not on the charts yet: syllables per second, and how much each syllable is longer than usual.

For another language: 1 to 6 and 8 should carry over (5 on the owner's remark: a statement falls at its end in very many languages; not for questions, unfinished
sentences or teasing like "Barbara" in 54, which rises). The stressed syllable (4) and the numbers must be checked again.
Next test: lines he has not worked on, hills at 0.7, 1.0 and 1.3 of the actor's distance, unlabelled.

- **Questions are not statements with a hill** (2026-12-25). Polish yes/no and echo questions ("Słucham?", "Pamiętasz?"): stressed syllable low, last syllable jumps up, and the jump
  ends on the last voiced sound. Other languages place it differently: take it from the language, not from this recipe. [rule from general knowledge; our clips not yet judged by ear]
- **Stress is not mainly height** (owner, 2026-12-25): slow the word down, pause between clauses and sentences (a pause stresses the word BEFORE it, so never after a small word and never inside a group such as "powinna być"), let the line fall right AFTER the stressed syllable.
  Write the whole line syllable by syllable as one flowing course, small peaks, never separate hills that jump. Limit the pitch range to the character, or noise in "ś", "ci", "p" turns into shrieks.

- **Calm and angry sentences move in different places** (the owner's ear, 2026-12-29; measured on English-speaking actors and on one Polish play): calm = the beginning nearly level, the melody at the end; angry = the melody moves from the first word. In English pairs of the same actor and sentence: first half +1.4 st in anger, second +0.8. A tendency, not a mark of every sentence.
- **A sample of the character angry makes the cloned voice angry** (X-Voice, 4 sentences, one listener). The sound quality of that clone is still to be improved.
- **Save what the generator gives as float, then bring the level down.** X-Voice goes over 1.0; a 16-bit file cuts the peaks and that is heard as clicks.
- **Do not force a whole foreign melody and timing onto a finished clip** (PSOLA): it spoiled even the living actress (one listener, 4 lines). Get the melody from the generator, through the choice of the sample.

### Stressing a word without a pause after it (2026-12-25, one listener, one sentence, still being tuned)
- Lengthen the voiced consonants before and after the stressed vowel (here "w" x2.5, "nn" x4) and raise a quiet one (+7 dB); keep the vowel's own tempo.
- Start the stressed syllable low and let it rise; let the syllable before it sit lower.
- Last syllable: long, falling deeply, cut off within about 0.03 s BEFORE the voice starts passing into the next consonant (otherwise "a" turns into "o").
- Sound borders must be read from the spectrum: the aligner's 0.05 s error is as long as the sounds themselves.
- Never stretch the passage between two sounds, only the steady middle (watch F2): it failed three times in three words, each time heard at once by the owner.
- A comma in the text makes the voice stop; leave it out where the words should run together ("No już", not "No, już").

### Stress on the last word of a sentence (2026-12-25, one listener, line 44, accepted)
- Bring the words before it down one after another, so that there is room to jump (here "dzia" up, "dek" and "się" down).
- The peak is at the very START of the stressed vowel; the rest of the vowel is a deep fall (here 11-12 st above the usual voice at its start). The vowel stays short (its steady part 1.5x).
  A long vowel that starts low puts the accent in its middle ("wścieEekł"), and a rise without a fall sounds unfinished.
- Voiceless consonants after it die away; then a long pause (here about 1 s).
- Do not lengthen "cz": it starts to sound like "sz". Lengthen the vowel before it, or stress by melody alone.
- A lengthened voiced consonant can be lower and quieter instead of louder ("w" in "powinna", new golden).

## Several takes, one chosen, then a clean voice (2026-12-29, steps of version 1: `director.py`, `pauses.py`, `repair_sidon.py`)

1. Give the generator more time than the line needs (here +.35 to +.5 s). With exactly the actor's length 13 of 16 takes of two lines were cut off, because .2 to .45 s goes on silence at the start.
2. Make about eight takes and throw away those which stop while the voice still sounds or leave a word out (the generator dropped a short last sentence, "Nie!", in 2 of 8). Then choose by the wanted main word and ending, and by the fewest voice breaks.
3. Correct stress and ending only where the detector finds the result better. The owner: "close to natural".
4. Pauses: let the generator say them (full stop or "..." in its text), so the word closes by itself; afterwards only shorten or lengthen the silence. Never stretch the last syllable before a pause. Never bend a clip twice: melody and lengths in one pass from the raw take, silence last.
5. Sidon last: it makes the voice clean at 48 kHz. It removes music and noise too, so mix those back from a separated track (Demucs).
6. Never cut the line out of its sentence: a question without its last word made no sense to the listener.
