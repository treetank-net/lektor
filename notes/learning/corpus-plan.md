# From hand rules to rules found in a corpus (owner, 2026-12-28 22:18)

The owner: more rounds of clips do not make the agent more independent, reasons get lost when the conversation is compacted, and an automat with a million rules is not the goal.
The goal: knowing what the owner pays attention to, extract similar rules from a bare corpus and turn them into algorithms or models.

**Answer key:** `verdicts.jsonl` (built by `bench/verdicts.py`; the clips are copied to `~/.cache/lektor-bench/learn/verdicts/`). Read it before any work on melody; add every new verdict with its reason.

**What the owner listens for** (questions to ask a corpus, not rules):
1. Which word carries the line, and is a strong stress an answer or a correction, while a plain statement gets none?
2. What happens before the stress and after it (level, fall, pause)?
3. Is stress made by the vowel, by the consonants around it, by pitch, or by quiet?
4. How do short sentences and opening words move ("no" which announces against "no" which confirms, "tak", "chodź", "przestań")?
5. Does the whole line hold together, as one shape over all sentences?
6. Where are the pauses and how long?
7. Does it say the line the way THIS actor meant it?

**Method:** a corpus with real context and acting -> align text and sound -> for each question compare groups inside the corpus -> a small model predicts melody, length and pauses from text and context.
Accepted only if (a) it predicts scenes it has not seen better than a plain baseline (a falling line with a rise on every stressed syllable), and (b) it agrees with the answer key, which is never used for fitting.

**Why the first try failed:** nEMO has single sentences without context, no questions, no exclamations, emotions played on demand. Corpus-likeness scores then ranked clips differently from the owner.
A corpus of recitation would repeat that. So the owner first says which source has acting in it (`listen/korpusy`).

**Candidates:** Wolne Lektury recordings of plays (for "Moralność pani Dulskiej" the file says Free Art License; 2 h 15 min, one actress, 1159 cues, 387 "?", 492 "!", about 59 sentences starting with "No"; the others not checked for licence): text split by character, so context is known.
SpokesBiz: over 650 h of real conversation, non-commercial, access by a form (the owner's decision, it asks for an e-mail address).

## Data ready (2026-12-28 22:50)

Owner on the sources: "Moralność pani Dulskiej" prime, very good acting (narration less so); "Rozmowy przez telefon" good; "Szewcy" less like recitation than "Skąpiec"; "Świętoszek" pompous; all usable.
Aligned letter by letter (`bench/play_text.py`, `play_emit.py` on jmpc, `play_align.py`, `play_pitch.py`; data in `~/.cache/lektor-bench/corpora/play/`): Dulska 79 min of speech by characters and 18 min of stage directions,
1189 of 1214 pieces of speech surely found, 130 of 11601 words doubtful (letter probability under .4); Rozmowy 327 of 329 pieces. Names of characters are mostly not read out and are dropped.

## Question 4, first part: "no" and "tak" at the start of a sentence (`bench/play_openers.py`)

Move = pitch of the last third of the word minus the first third, st, median [95 % interval]. 186 occurrences, three voices.

| word | place | n | move |
|---|---|---|---|
| no | runs into the next word (gap < .12 s), Dulska | 40 | +0.1 [-1.0, +1.3] |
| no | same, Rozmowy | 10 | -0.9 [-1.7, +3.0] |
| no | alone (gap > .35 s), Dulska | 36 | -0.7 [-1.4, +1.4] |
| tak | runs into the next word, Dulska | 28 | -1.0 [-2.4, -0.1] |
| tak | alone, Dulska | 18 | -2.4 [-5.7, 0.0] |
| tak? | question | 6 | +8.6 |

- Agrees with the owner on line 33: a "no" which leads on is level. Ours fell by 6 st (252 to 178 Hz); only 4 % of the 50 leading ones in the plays fall by 5 st or more. The corpus would have flagged it without him.
- Does NOT show that a confirming "no" falls: the ones standing alone go both ways. Punctuation is too crude to tell the kinds apart.

## Whole sentences from text alone (`bench/play_model.py`)

Learnt on acts I and II (1277 sentences), tried on act III (624) and Rozmowy (506). r of syllable heights inside sentences, higher = better: place in the sentence + stress + end mark 0.47 [0.44, 0.50] and 0.34 [0.30, 0.38];
with punctuation inside, word length, rarity, repetition, function words, neighbours 0.48 and 0.35. **Surface features of the text add nothing**, criterion (a) is not met. What is missing is meaning: which word is new, contrasted, answered.
Next: the same test with a Polish language model reading the speeches before it; target = how much each word stands out from the plain melody.

## The pitch reading was wrong at weak ends of phrases (2026-12-29)

The owner heard "gazetach" lower than "publika" (the page drew words without a reading at zero) and no drop at "automobile" (the reading jumped from 187 to 95 Hz, exactly an octave).
Cause: in a weak, relaxed voice every second cycle is weaker and the tracker reads half the pitch; nobody hears a fall. Natural voice, NOT a fault of the recording (his remark; these recordings are clean).
Repair: `bench/play_voice.py` (harmonics) and `bench/play_creak.py` (best path over f and 2f, usual height of the character as reference); 5 to 9 % of voiced frames doubled. `bench/play_check.py` = his judgements as a test, 4 of 4 pass
(the thresholds were set on these same places, so this guards against going back, it does not prove the rest). The owner then found "trzeba" (1992 s) too high: one false reading on the hissing start of the word pulled the rest up; such lone readings are now dropped, 5 of 5 checks pass. Words standing more than 8 st above or below both neighbours (some are real) went from 66 to 52 of about 5300 in Dulska, 23 to 21 of about 1850 in Rozmowy; leave those out of any fitting. Still unsure: the tenant 1985 to 2009 s, narration in Rozmowy.
Withdrawn: "resignation = a run of sentences sinking to -9 st".

**Recording conditions count (owner).** Background to speech: the plays have digital silence between phrases (gap 79 dB and more), sound up to 16 kHz; the 1968 film has a gap of 19 dB and sound up to about 6 kHz.
Breath measures (hiss, harmonics to noise) see noise and a cut-off top as breath. So: compare only with the same character in the same recording; never carry an absolute breath number from the plays to the film.

## The norm: how sentences are put together (`bench/play_sheet.py norm`, Dulska, one actress for everybody, repaired pitch)

| | narration | characters (range over the seven with most lines) |
|---|---|---|
| height, spread between sentences (st) | 1.9 | 2.5 to 4.1 |
| range inside a sentence (st) | 8.0 | 7.2 to 10.5 |
| start to end of a sentence (st) | -3.8 | -2.3 to -4.2 |
| pause before a sentence (s) | 1.37 | 0.46 to 0.88 |

Acting shows in jumps of register BETWEEN sentences and in shorter pauses, much less in how far the voice moves inside one. Rozmowy: spread 3.4 and 3.7.
**Our scene, same measure, same repair** (lines of 3+ words): he 3.6 in the film, 2.5 in our Polish version (33 lines, difference 95 % interval 0.3 to 2.1); she 2.9 and 2.7 (14 lines, no difference shown).
Which of his lines are high hardly agrees with the film (r 0.20). So his lines sit too close to one height. A lead, not checked by ear.

## Scene by scene

Owner's request: cooperate; go through everything in order; compare what the context leads one to expect with what is heard; calm where emotion is due is also a sign; the norm matters as much as the exceptions.

**Act I, Dulska and the tenant (1560 to 2075 s).** What the owner heard: `heard-dulska.jsonl`; page `listen/dulska`. My guesses: right on lecturing (roughly) and emphasis by repetition, wrong on irony (she plays tiredness), confidence (it is disbelief), sinking resignation.
- **Sound decides, not the text or the stage direction**: "ironically" is written, tiredness is heard. Labels taken from the text alone would teach a model wrong things.
- Keep labels simple; several moods come from the context and are not in the sound.
- `bench/play_feel.py`, distance from the character's usual (z), few sentences and nine measures each, so chance hits are likely: tired (n=15) lower -0.8, more hiss +0.5; disbelief (n=6) higher +1.1, bigger steps between words +0.6, cleaner voice +0.9;
  anger (n=5) lower -0.9 and LESS hiss -0.8, no difference in tempo or jumps. The anger he named sits on single words ("Trzy razy", "Nie!"), so an average over a sentence misses it: measure word by word next.

**Anger word by word (`bench/play_words.py`, 8219 words, z against the same character and act).** The six words the owner named do NOT share one profile: "Nie!" long, loud and falling (+1.1, +1.2, -1.2), "Trzy" long, loud, sharp start and rising (+1.1, +1.0, +2.0, +1.7),
the first "nazwisko" quiet and falling (-2.1, -1.3), "Pogotowie?" wide (+2.8). So probably several kinds of anger, or the mood is in the sentence. Nearest by sound alone to "Nie!": "Kłamie!", "Proszę", "Żywo samowar!", "Znowu?", but also a plain "biurze", "mądra".
Eight pieces on `listen/gniew` (`bench/play_like_page.py`; picked by hand from the nearest ones, the plain-looking neighbours left out, so the page flatters the method). The owner says: anger or not.

**The owner on the eight pieces (`heard-dulska.jsonl`).** Anger in some form: "Kłamie!" (shouted), "Znowu?" (impatience), "Daj ty mi spokój" (with air), "Kłamiesz"; "obedrzeć" is an accent inside a sentence upset as a whole. Not anger: "Żywo" (command), "Proszę" (mockery), "Wyszedł?" (surprise).
So likeness of one word to an angry word is not enough: 5 of 8, and the eight were hand-picked. Likeness finds strong emphasis; what kind it is lies in the sentence and the context. Next: whole-sentence measures plus the strongest word, with separate classes (shouted, held back, impatience, command, surprise, mockery). Sources on acting: `emotion-sources.md`.

**Staircase melody (`bench/play_stairs.py`, 755 sentences of 5+ words in Dulska).** Falling as such is the norm (median drop 2.5 st, rank correlation of height with place -0.60); the staircase is the extreme of it: 9 to 16 st, nearly every word lower, words nearly level.
Ranked by sound alone, "cztery ściany i sufit" is 6th of 755. The best eight are on `listen/schodki`, not picked by hand. Read from the text (a guess, not a verdict): most state something as settled, tell off or order: "Trzeba jednak przyznać...", "Nie pożyczę, to się świat nie zawali", "Trudno ażebym ja do ciebie wchodziła", "Mów, co mi masz powiedzieć", "Siedź tu spokojnie i czekaj";
one does not fit: Hanka shyly giving notice. Share in the best tenth against all: Mela .28 / .14, Zbyszko .05 / .15, so it is not simply Dulska's lecturing.

**The owner on the staircase (`heard-dulska.jsonl`).** It is NOT one meaning: lecturing for sure in one, perhaps in three more, once plain recitation, once grievance, once tearful, once strong accents with some impatience. My guess "that is settled" is withdrawn.
The owner's rule to test: who lectures, adds a lot of melody (falling, with many swings).

**Tested (`bench/play_lecture.py`).** 64 sentences marked as lecturing from the text alone, before measuring and without those the owner had judged, against 459 others of the same three characters, length evened out:
- steps between neighbouring words +0.28 of a spread (p 0.036; larger for all three characters: 3.8 / 3.5, 3.2 / 2.7, 2.5 / 2.0 st), range +0.26 (p 0.043). Agrees with the owner's rule, but it is weak: six measures tried, none would pass a correction for that, and the marking is mine.
- fall, height of the start, tempo, loudness: no difference shown. So the swings are the candidate, not the staircase.
- A tendency, not a sign: many lecturing sentences are flat and many others lively. Six on `listen/pouczenia`, three with the most and three with the least melody: does the flat one still lecture?

**The owner on six sentences which lecture by their text (2026-12-29).** All three with much melody: lecturing. Of the three with little: one anger "almost through the teeth", one anger or fear with a conspiratorial tone, one lecturing after all. (They knew which were which, so this is not blind.)
Words without a vowel (w, z) no longer get a height, the owner's remark; the lecturing test repeated without them: steps +0.26, p 0.047, range p 0.044.
- What parts the flat ones (share of Dulska's 355 sentences with less of it, %): the two held-back ones are low (20, 10), narrow (8, 1), level (2, 28), below the middle in loudness (32, 8) and rough (hnr 14, 15); the lecturing one is of usual height (46), loud (90), clear (61).
- **Candidate sign "held back" = low + narrow + level + quiet + rough together** (`bench/play_held.py`). No jaw or s measure needed. Made from two sentences, so unproven.
- Asked for the most held-back among 1260 sentences of all characters, sound only: "Tego już zanadto", "już wicher przeleciał", "A to mi się podoba!", "skaranie Boże z tym tłomokiem", "Zbyszko lata za Hanką", "Mógłbyś też zostawić choćby lokatorki w spokoju". By the text: four held-back anger, two of Hesia's secrets told quietly. On `listen/zduszone`, not picked by hand.

**The owner on the six held-back sentences (2026-12-29 11:59).** Four are anger (one of them borderline, on the out-breath), two are pretended whisper. The owner doubts loudness and height as signs of anger: it is in how the words are pronounced. Two leads from them: less clear words (a recogniser would be less sure), a tremble in "ja za" and "a to".

**Both leads tested, neither shown so far** (`bench/play_say.py`, `bench/play_stt.py`; places judged as anger against places judged as something else, 11 and 21; AUC .5 = chance, 1 = always higher in anger).
- Clarity by the aligner (how far the right letter beats the second best): AUC .45 [.30 .62]. Whisper small on words cut out one by one, 62 angry words against 158 others: log probability -0.01 +- 0.16 against +0.03 +- 0.10, no difference.
- "Jak palisz" 1 and 2 cannot settle it: "palisz" got .05 and .18 cut word by word, but .39 and .13 (its first piece) when cut together with "jak". The number depends on the cut. In a whole sentence the recogniser guesses the word from the context (.99).
- Tremble as cycle-to-cycle change of period and strength: "ja za" is above Dulska's usual in strength (+1.3, +1.0 of a spread). Over all places AUC .74 and .70, but that is CIRCULAR: 5 of the 11 angry places were picked by a profile that includes a rough voice. In the other 6: .57 [.29 .91] and .52 [.23 .80]. Faster loudness swings (20 to 70 a second): .38 [.19 .57].
- So these measures do not catch what the owner hears; with so few places a moderate effect could still be missed.

**Pretended whisper against held-back anger: hiss, a candidate.** Share of the character's own sentences with less hiss, %: the two whispers 89, 96; the borderline one "on the out-breath" 65; anger 45, 3, 1. Six sentences and ten measures looked at, so it can be chance.
Prediction put on `listen/szept` (`bench/play_held.py x BENCH air`): quiet held-back sentences not heard yet, three with the most hiss (whisper?) and three with the least (anger?), not picked by hand. The page says openly which are which.

**The owner on `listen/szept` (2026-12-29 12:16).** Much air: 3 of 3 heard as "on the out-breath", 0 of 3 as a pretended whisper. Little air: 1 of 3 held-back anger, one put-on low voice, one contrition in a put-on low voice.
- So hiss marks "on the out-breath" (picked by sound alone, 3 of 3; the page named the guess openly). My step from there to "whisper" was wrong. The owner's guess: a pretended whisper is out-breath AND no melody. On five sentences this does not part them yet: steps between words .3 and .7 st in the whispers, 2.2, .7, .8 in the others.
- **"Held back" also catches a put-on low voice.** The file tags of the Dulska recording name one artist, Masza Bogucka (and a performer, Grzegorz Dondziłło, whose part is not explained), so probably ONE woman plays all the roles. The characters are then put-on voices: differences between characters are acting, and Zbyszko's low rough voice is a pose, not a mood. Compare only within a character; do not take "male" norms from this play.
- Mela on the out-breath as a trait: in the vowels alone (`bench/play_air.py`) she has no more hiss than the rest (-30.9 dB, others -29.1 to -32.2), but the softest voice of the main roles (level under 1 kHz against 1 to 4 kHz 14.6 dB, others 10.8 to 13.8; only the Lokatorka higher, 15.5). So a lasting "out-breath" may be softness and a passing one hiss. One character, a guess.
- "Przepraszam mamę za to...": the page drew a drop of 3 st after the first word. Inside that word the pitch slides from 137 to 66 Hz and the voice is rough, so one height per word is not a fair picture there. Heights of gliding, rough words should not be drawn as steps.
- On `listen/pary` (`bench/play_pairs.py`): six words said twice by the same character, in an angry place and at the first other place. Question: what is different in the way of saying it.

**Kinds of unclear speech, a detector for each (the owner's idea, 2026-12-29 12:30; `bench/unclear.py`, `unclear_real.py`, `unclear_page.py`).** The owner lists: muffled (clenched teeth, a pillow), behind a wall, far from the microphone, trembling (tearful or angry), airy (angry or resigned). Added: rough, and swallowed vowels ("pubwlika", "chcsz").
Method: spoil clean speech on purpose in these seven ways at three strengths, learn to tell them apart by sound (33 measures against the same character's usual, logistic regression), try on another play with another recording.
- **On speech spoiled on purpose: 83 % right among 8 classes (chance 12 %)**, 1040 pieces of the other play. Wall and far 100 %, muffled and rough 95, airy 75, tremble 72, swallowed 67, clean 60 (clean is most often taken for swallowed 16, tremble 12, airy 11). The weakest strength is harder: airy 47, swallowed 50, tremble 65.
- **On 20 real places described by the owner, expectations written before the run** (share of the character's pieces with less, %):
  - swallowed fits both pairs: "publika" 100 / 31, "chcesz" 88 / 43;
  - muffled: second "jak palisz" 22, first 3: right order, but neither stands out; "almost through the teeth" 36: not found;
  - tremble: "skandalu" 97 but the other "skandalu" 97 too; "za" 21, "a to" 36: not found;
  - airy: six airy places 93, 67, 20, 36, 93, 49, three not airy 63, 73, 68: does not work. The plain hiss measure had picked three of these airy places, so hiss is the better one there.
  - Why probably: the tremble and the air made on purpose are not like those of a living voice. Places under 1.5 s are also shorter than what the model learned on.
- Swallowed is not only fast speech (correlation with syllables a second +.21). Tempo taken away, places the owner called angry have more of it: AUC .72 [.51 .89], 8 against 19 places. Five kinds tried (airy .76 [.54 .90], but that detector failed above), so a candidate, not a finding.
- On `listen/polkniete`: four pieces with the most and two with the least, chosen by the numbers alone.
- Next: tremble and air learned from REAL places named by the owner or from real tremble, not from a sine.

**`listen/polkniete` was a complete miss (the owner, 2026-12-29 12:42).** 0 of 4 "most swallowed" had anything swallowed, and one of the two "clearest" is tearful and slightly unclear. So the swallowed detector of `unclear.py` is withdrawn, together with its candidate link to anger (.72). It did not know the text: a plain "y" next to "rz", "w", "sz" and a fast question looked like a vowel cut short. Two fitting pairs were too few to trust.

**Vowel by vowel, knowing the text (`bench/vowels.py`).** Each vowel against the same vowel between the same kinds of neighbours in the same character: length, how far it stands out, distance from its usual spectrum. Share of the character's words with less swallowing, %:
- "publika" 95 / 72, "chcesz" 95 / 1, "zanadto" 69 and 5 (neither unclear to the owner). In the five missed pieces without any unclearness 1 word of 22 is at 95 or more, as many as chance gives. So the false alarms are gone on these.
- But in "publika" it points at the last "a", while the owner hears the change around "bl", so it may be right for a wrong reason.
- **This measure shows no link to anger**: angry places against others AUC .44 [.23 .63]; words at 90 or more 11 % in both. That speaks about the measure, not about anger: the owner hears more swallowing in anger (2026-12-29 12:45), as a pattern of many tiny deviations at once, which one number per vowel does not catch.

**Where this leaves the search.** Single hand-made measures (loudness, height, clarity, jitter, tremble, muffling, swallowing) have each failed to tell anger apart in this play (the measures, not the owner's ear). What is left untried: a ready speech model whose inner description of sound was learned on much speech, with the owner's judged places as examples, tested on places left out.

**Learning anger as a pattern, not as one number (from 2026-12-29 12:45; the owner: "micro deviations", "maybe a model", "emotions are rather universal across languages").** Everything heavy runs on jmpc's card again (after the owner's reboot); 13 judged places are anger, 32 are not.
- **A big speech model at every letter, minus what this letter usually is in this character (`play_embed.py`, `play_deep.py`), learned only on the owner's places**, each left out in turn with everything within 60 s: AUC .71, .75, .67, .70 for four layers (labels shuffled: .50, the luckiest 5 % above .70 to .72). First measure that gets above chance; few places, four layers looked at.
- **A ready emotion model for English talk (audeering, MSP-Podcast; `emo_ready.py`)** as it is: arousal .64 [.44 .80], dominance .64, valence .54: not shown. Its inside, learned on the owner's places: .71 [.52 .87], shuffled 5 % above .69.
- **Generated speech.** VoxCPM2 on the laptop: about 9 s of work per step on 4 slow cores, minutes per sentence, and too big for jmpc's 4 GB; the public demo has a queue of minutes. No way to thousands of clips without a rented card.
- **Edge cannot be used for this (`edge_ways.py`, `edge_pairs.py`, `edge_learn.py`).** The owner heard that an angry lead-in helps a lot. But with the lead-in cut off, 80 pairs of the same sentence after an angry and after a calm lead-in are the same: length +.007 and .000 s, loudness -.003 and .000 dB, the angrier one picked in 39 to 49 % (chance 50). The anger was in the words of the lead-in, and Edge says each sentence on its own.
- The owner on Edge's multilingual voices: a strong foreign accent. Useful later as examples for "how to detect a foreign accent" (same text by Zofia/Marek and by Ava/Andrew).
- Next: real people. CREMA-D (91 English-speaking actors, the same 12 sentences in 6 emotions, ODbL) → learn anger there, check the instrument on nEMO, then the owner's places in Dulska, once (`voices_hear.py`, `anger_far.py`).
- The owner on seven VoxCPM2 clips (2026-12-29 14:03): the emotions are as they should be, but sound rather robotic; "on the out-breath" is not on the out-breath. So usable at most as extra examples of anger and tears, not for breath, and a model could learn the robotic sound.

**Anger learned from English-speaking actors only, tried on Polish (2026-12-29, `voices_hear.py`, `anger_far.py`, `anger_find.py`; anger against all other emotions and neutral, every voice against its own usual).**
- **It carries over between languages**, as the owner supposed: CREMA-D actors left out AUC .98; Polish actors of nEMO, never learned from, .87 (layer 7, best on CREMA; .82 to .90 for layers 2 to 12).
- **In Dulska not shown**: .65 [.48 .83] on the 45 judged places; with four places given back to the right character .62 [.44 .80]; by the angriest short piece in each place .51 [.30 .73]. Layers range from .47 to .75, so picking the best one would be luck.
- Possible reasons, not checked: the actors of CREMA play open, hot anger, while much of the owner's list is held back, on the out-breath or impatient ("kokocic", "Tego już zanadto" score low); places of 5 to 15 s hold one angry word; one reader puts on all the voices.
- Over the whole play, by sound alone, the second angriest piece is "Milcz! Nie doprowadzaj mnie do pasji". On `listen/gniew_model`: the four angriest and four from the middle, named openly. This is an exam by ear, since 13 places are too few to decide; the model did NOT pass the exam on the judged places.
- **The owner's ear on `listen/gniew_model` (15:50)**: of the four angriest, two are anger, one is a very firm tone that could pass for anger, one starts indignant and calms down. Of the four "ordinary" ones both of Zbyszko's were missed: "Nie wtrącaj ty się" is angry, "Ja nigdy niczego nie żałuję" firm. So what it puts on top is good, but it misses firm speech in the put-on man's voice.
- The owner's guess: the men were meant to sound angry by default; and their reminder: it is a WOMAN playing men, so not the same as angry men. Checked (`anger_default.py`): the misses do not come from comparing him only with himself. Against the whole reader his pieces score LOWER (middle percentile 38; Dulska 66), the two missed ones 35 and 37. The model does not hear a woman's put-on man as angry. Whether the lowered voice causes it is not checked.
- Judged places against the reader instead of the character: AUC .68 [.48 .84] instead of .61 [.42 .79] (higher = better, .5 = chance). Not a gain to trust: 11 of the 13 angry places are Dulska's, who scores high anyway.
- Next (`firm_find.py`): Zbyszko only against Zbyszko, by likeness to three pieces the owner called angry or firm, pieces of equal length → `listen/zbyszko`. Each example found by the other two: percentile 98, 75, 86 among his pieces (chance 50; only three examples).
- **The owner on `listen/zbyszko` (15:55)**: all four pieces most like the examples are firm, one of them ("Prawdę mówi") angry: 4 of 4. The four least alike got no comment, so how many firm ones are missed is not known.
- **The pattern does not carry over between characters** (`firm_all.py`): Zbyszko's seven pieces against the judged places of the others AUC .41 [.23 .61] (chance .5, higher = better). **Learned within one character it works**: Dulska's own angry places, each left out in turn with everything within 60 s, .85; with labels shuffled the middle is .50 and 1.4 % of shuffles do as well (`firm_own.py`; only 8 angry / 11 other places, one reader).
- By sound alone the second piece most like Dulska's anger is "Zbyszko milcz Jak śmiesz". → `listen/dulska_gniew`, four most and four least alike. For the recipe so far: a few judged examples PER VOICE, not one anger for all.
- **The owner confirmed `listen/dulska_gniew` (15:57)**: four most alike angry, four least alike not, 8 of 8 (named openly, the extremes of 57 pieces; the middle not tried).
- Next: first angry examples for Juliasiewiczowa (own pattern from three examples), Hesia and Mela (no example yet, so the detector learned on English-speaking actors) → `firm_three.py`, `listen/gniew_trzy`.
- **The owner on `listen/gniew_trzy` (16:02)**: Juliasiewiczowa 0 of 4 angry (as feared: her three examples do not find each other, percentiles 10, 55, 44); Hesia 2 of 4 plus one surprisingly close to anger; Mela 2 of 4 "a bit angry", the others unsure and disbelieving. Of the three least angry one is not angry, one joyful, one hard to name. So the detector learned on English-speaking actors finds useful candidates (4 of 8, a fifth close), and another strong feeling (disbelief) can pass for anger.
- The owner asked whether Juliasiewiczowa has a reason to be angry. By the text yes: she quarrels with Dulska in act 2 (1897-2361 s). By the sound that quarrel barely stands out: 15 pieces against her other 243, AUC English-trained .60, like Dulska's anger .37 (`quarrel.py`; chosen by text, so it says where to listen, not what is heard). → `listen/klotnia`.
- **The owner on `listen/klotnia` (16:07): HIDDEN anger** in 6 of 7 stretches (one of them "hidden emotions, hesitation", one "not quite open", one the clearest); no. 6 coloured with emotion but rather not anger. So the text led to anger that neither pattern had shown.
- **Hidden anger as a pattern of its own: not shown** (`hidden.py`). Stretch left out .88 at first, but that was largely the length of the pieces (likeness against length .73); with the length regressed out .77 (.5 = chance), and 25 % of her other runs of neighbouring pieces do as well (their middle .68): mostly the same scene, not the anger. → `listen/ukryty` asks the ear anyway.
- **Nor in plain measures** (`hidden_how.py`): height, range, tempo, pauses, loudness, hiss, softness, clean tone, vowel lengths; 11 of her hidden-anger sentences against her others in ranks, length regressed out: nothing beyond what neighbouring sentences elsewhere do (79 % of control runs shift as far on some measure). In plain units the clean tone looked different (p .00), made by ONE sentence, "Ja wolę tego nie słyszeć". 11 sentences can only show a big difference.
- Next: where Dulska's own open-anger pattern stops working, eight pieces at even steps from most to least alike (`ladder.py`) → `listen/drabinka`.
- **The owner on `listen/drabinka` (16:19): the order is wrong, the model attends to the wrong things.** No. 8 (least angry by the model) belongs above 2, 4 and 5; 6 carries more feeling than 3; 4 is neutral with a sneer, 7 without emotion; 5 lectures angrily. They could not put the eight in one order themselves. So the pattern finds the extremes (8 of 8 before) but does not measure anger in between, and one scale does not hold strength of feeling, anger, lecturing and contempt.
- **Any feeling against neutral, learned on CREMA-D** (`feeling.py`): actors left out AUC .98, Polish actors .88 (chance .5, higher = better), but of 13 pairs the owner ordered on the ladder it keeps 4; the English anger 6; Dulska's own pattern 6; chance is 6 to 7. Clear acted emotions carry over to Polish; fine shades in this play are heard by none of the three.
- Consequence: use the patterns as FINDERS of strong places, not as a meter.
- **An angry sample for the generator** (`anger_ref.py`, X-Voice, 4 sentences × 2 seeds, same text, length, seed and loudness; sample = four pieces of Dulska confirmed angry, or four confirmed not angry): all words right in 16 of 16 (whisper-small). The angry version is lower in 8 of 8 pairs, by 7.1 st on average (the angry sample itself is 5.5 st lower than the calm one; a plain pitch reading, octave slips not checked). Range no different (4 of 8). So manner and height are mixed here: if the owner hears anger, a sample of equal height must follow. → `listen/gniew_wzor`.
- **The owner on `listen/gniew_wzor` (17:18)**: the anger is as it should be; but defects, like low quality with few high tones, not identical to the actress (to be worked on later). Heard besides: **calm = monotone beginning, more melodic end; in anger the melody can run over the whole sentence.**
- **That rule holds** (`tune_where.py`; movement = 10th to 90th percentile of the pitch in each half of the sentence, st). CREMA-D, the same actor and sentence angry against neutral, 974 pairs, 91 actors: first half 6.05 against 4.61 (+1.44 [+1.08 +1.83], 79 % of actors), second half only +0.79. Dulska, pieces judged angry against plain (9 / 12): first half 7.3 against 4.2, second 7.1 against 7.5; as percentile of the character's usual 64 against 28, 0.2 % of label shuffles as good (`tune_test.py`). Generated: share of the first half .47 against .28, but its samples are among those same Dulska pieces, so not a separate proof.
- As a detector it is too weak alone: ladder pairs 2 of 13 by the first half, 5 of 13 by the share (chance 6.5); judged places AUC .54 and .71 [.48 .93]. A tendency of the voice, not a mark of every angry sentence: use it when MAKING speech (calm: hold the beginning level; anger: let it move from the first word).
- **Second round, samples of about equal height** (`anger_ref.py ... even`, two confirmed pieces a side, cut from the source file): the results are 9.0 against 11.1 st (2.1 apart, before 7.3). The samples were picked as equal per piece (8.6 / 11.9 and 8.6 / 11.7), but read as a whole they differ, 6.1 against 9.8, so the heights are closer, not equal. The level beginning of calm speech is gone here (share of the first half .46 against .45, before .47 against .28). → `listen/gniew_wzor2`.
- **"Few high tones" is measurable**: energy of 5-11 kHz against .1-5 kHz, dB, higher = brighter. Angry sample -9.9, its results -22.8; calm sample -20.7, results -28.1. Second round, sample from the source file: angry -8.8 → -17.8, calm -20.4 → -27.6. X-Voice loses 7 to 13 dB of the top (the words differ between sample and result, so roughly); the better cut gave the angry version 5 dB back, though the sample is another one too.
- The owner on the second round (17:37): anger still heard; no. 4 very robotic. The defect is in ALL our X-Voice clips, not only the angry ones. The vocoder is not to blame: the sample put through mel + vocoder alone keeps its highs (-8.5 against -8.8 dB). Our limiter switch (`post`) costs 2 to 4 dB, more steps change nothing (`xv_clean.py`), longer or cleaner samples do not bring the highs back (`xv_sample.py`).
- **The clone against the actress, the same five lines** (`robot_actress.py`, `robot_melody.py`, `robot_bands.py`; frames matched in time, clone minus actress, dB). Up to 4 kHz within about 5 dB. 6-8 kHz: -9.8 in s-like sounds, -6.3 in vowels. **8-11 kHz: -17.3 and -17.4, in every line (-13 to -22).** The voice is also cleaner than hers (hnr 13.7 against 9.0 dB). Not confirmed: that the timbre moves too slowly (ratio .97 to 1.23, 1 = as she does). Her melody carried onto the clone matches hers within .2 to .4 st. → `listen/robot_aktorka`: does the robot stay with her melody on?
- **Our own fault found: cut peaks.** `xvoice_run.py` saved 16-bit files while the model goes up to 1.24, so everything over 1.0 was cut off, heard as clicks (a vertical line in the spectrogram). 2+ cut samples in a row in 11 of 16 clips of the first anger round, 10 of 16 of the second, 3 of 5 against the actress, 15 of 16 in `learn/xve`, 16 of 80 in `xvb`, 25 of 69 in `xvc`, 23 of 52 in `xvd`; none in `full2`, `full3`, `even`, `same`. Now saved as float; otherwise the same clips. It is not the whole defect: clips without it lack the highs too.
- The owner (18:13): 2, 3 and 5 fair to compare, 1 not (words timed differently), 4 not ("chocby"); nothing wrong in the tool control; asks for a control with ANOTHER melody. → `listen/robot_aktorka2` (`robot_look.py`): her / the clone with her melody / HER with the clone's melody / the clone with the highs given back, and spectrograms. Letters within 20 to 40 ms of hers.
- The missing top is the same in every line: about 14 dB at 8.5 kHz (9 to 15), 24 to 28 dB at 10.7 kHz; so one fixed correction may do. It lifts only what is there, so it cannot add breath the model never made. In the pictures she also has sound between the harmonics where the clone has gaps (too clean).
- **The control failed (the owner, 18:52): the actress herself, given the clone's melody and timing, sounds "like WhatsApp and faulty compression".** So carrying melody and timing over with PSOLA, letter by letter (stretches of .25 to 4 times, moves of many semitones), spoils any voice, and no version on `robot_aktorka2` says how bad the generator itself is. Giving the highs back helped: the best of the clone's versions. Putting her own melody on her (`robot_aktorka`) was fine, so the size of the change matters. → `listen/generator` (`robot_plain.py`): no melody tool at all.
- Correction: the place act 2, 2005-2008 ("Mów, co mi masz powiedzieć", not anger) is Dulska's and had been given to Juliasiewiczowa. With it back, Dulska's own pattern stays .85 (8 angry / 12 others; 1.4 % of shuffles as good), Zbyszko's on the others .44.

- **Why the top is missing: the training data (the owner's guess, 18:56, supported).** X-Voice's [dataset card](https://huggingface.co/datasets/XRXRX/X-Voice-Dataset-Train) lists its sources: one at 24 kHz (Emilia, mp3), the other six at 16 kHz, which hold nothing above 8 kHz. Which of them supplied Polish was not checked.
- **Three repairs side by side** → `listen/naprawa` (`repair_page.py`, 48 kHz, so the actress is heard up to her 16 kHz; earlier pages cut all at 12). (1) Ours, the owner's idea of 18:58 (`repair_own.py`): learned on Dulska's lines only (80,041 moments of 10 ms, test lines left out), from the sound under 5.5 kHz to the loudness and tone share of each band up to 16 kHz; made of sinusoids at the multiples of the pitch plus hiss. Error on her unseen lines 5 to 10 dB per band, always giving the average 12 to 18 (lower is better). (2) [AP-BWE](https://github.com/yxlu-0102/AP-BWE), fed our version up to 8 kHz. (3) [Sidon](https://github.com/sarulab-speech/Sidon), makes the whole voice anew.
  Mean distance from the actress in 5.5-8 / 8-12 / 12-16 kHz, dB, five lines, 0 = like her: untouched -4.8 / -14.9 / -40.2; ours -0.1 / -3.9 / -6.3; AP-BWE 0.1 / -3.2 / 0.0; Sidon 1.7 / -3.9 / 0.6. All stay cleaner than she is (hnr 12.9 to 13.3, hers 9.8 dB). Loudness only: nothing here says it sounds right. Words by whisper (four lines): the first two as in the untouched clips, Sidon blurs the first line.
- The owner's process (19:05), being built (`repair_pairs.py`, `repair_profile.py`): the generator says 40 of her own lines, matched moment by moment (no sound stretched), the difference is learned and kept as a voice PROFILE next to the sample.
- **The owner on `listen/naprawa` (19:25)**: Sidon gives the cleanest voice and is best overall, until a defect: "u paniCZa", "pokaŻe ci tok", "kamieNICą"; AP-BWE is very close to her; ours has a metallic clank at the top. Tried and refuted: that Sidon fails there because the generator has too little above 5.5 kHz; fed with the lifted sound it gives the same picture (`repair_spots.py`, by eye).
- **The defects are the generator's: the voice breaks up for a moment.** Unevenness from one voice period to the next, worst 30 ms of each vowel (`repair_breaks.py`, 0 = even): the highest of the untouched clips are kamienicĄ 50, paniczA 44, przerObić 44, kobietĄ 44; the first two are the owner's places. The z-dot place is not caught (vowels only). The actress reaches 56 herself, so the number compares takes of one line and does not judge a clip alone.
- **Voice profile from pairs, the owner's process** (`repair_profile.py`, 40 lines, 8 kept aside; mean error of the nine bands 5.5-16 kHz on unseen pairs, dB, lower is better): nothing done 16-34, fixed correction 10-18, learned from her alone 9-14, with the pairs 8-14 (about 1.5 dB better in most bands). Numbers only, not judged by ear; saved as `out/repair/profile.pt`.
- **Takes to choose from** (`repair_takes.py`, 5 or 6 takes a line, worst vowel, 0 = even): best against worst 34/55, 23/38, 17/49, 31/50. The worst vowel is mostly the LAST one of the line (panicza, kobietą, kamienicą): the generator breaks at the end of what it says. To try: let it say one more word and cut it off. → `listen/ujecia`, both through Sidon.
- **The owner on `listen/ujecia` (20:08)**: the defects left are slight enough to pass over; asks for the melody of the original.
- **Her melody put on BEFORE Sidon** (`repair_melody.py`) → `listen/melodia_sidon`. Middle distance of the pitch from hers at the same letters, st, four lines: own melody 4.1 / 8.5 / 1.6 / 5.4; hers put on, after Sidon, .5 to .6; hers with her timing too, .4 to .8. So Sidon keeps the melody it is given. Words by whisper: melody alone 4 of 4 lines right; with her timing two lines misread ("panicze", "już nie jest tuczciwą"), stretching still costs clarity. Not judged by ear yet.
- **An extra phrase after the line does not stop the breaks at the end: refuted** (`repair_tail.py`, 4 lines x 4 seeds, last vowel, 0 = even): 32 alone against 28 with "No właśnie." after it; better in 8 pairs, worse in 7, equal in 1. Choosing among takes stays.
- **The owner on `listen/melodia_sidon` (20:25)**: line 1 with her melody very good, 2 to 4 fall apart, with her timing worse. The size of the move does not explain it alone (line 3 median distance 1.6 st). Two suspects: melody was put on the low-quality clip (the owner, 20:26), and moves DOWN (10 % of moments further down than: line 1 -2.4 st, the others -5.0 to -15.2; PSOLA leaves holes between pulses). → `listen/kolejnosc` (`repair_order.py`): Sidon first and melody after, whole, and held to about -4 / +6 st.
- **The owner on `listen/kolejnosc` (20:32)**: melody before and after Sidon give different defects; both come from our approach to melody, something is lost that Sidon cannot mend.
- **The owner's guess (20:35): the voice is not cut at the same point of every vibration, so gluing makes it saw-like.** Measured (`psola_marks.py`, Praat's cuts against the strongest swing of the same vibration, share more than 15 % of a period off): 17 % in line 1 (the one heard as very good), 23, 19 and 61 % in the others. Fits, on four lines. Our own cutting puts each cut on that swing; pitch .2 to .4 st from hers.
- **Said anew from a sketch** (`xvoice_run.py` options `sketch`, `keep`; `repair_sketch.py`): X-Voice starts from noise mixed with the clip that has the melody put on. Middle distance from her pitch, st: keep .2 → .6 to 1.9, .35 → .4 to .7, .5 → .4 to .5 (her melody put on directly .1 to .4). So melody survives. About 11 s a clip instead of 23. → `listen/ciecia`, all through Sidon.
- **The owner on `listen/ciecia` (20:46)**: improvements, but the voice trembles strangely, as if the melody were badly matched. Measured (`repair_tremble.py`, pitch movement faster than about 60 ms, st, middle of four lines): untouched take .46, exact copy of her melody by our even cuts .63, by Praat .66, she herself .80. The cuts are even now (change of length from one vibration to the next 6 %, untouched 16), so the trembling comes from COPYING her curve every 10 ms, not from the cuts.
- **The film's way instead** (the owner, 20:45: "what about our NotLD methods?"; `repair_notes.py`): one height per syllable, against her own middle and put on the clip's own middle, flowing course, own fine movement kept, at most 7 st, even cuts. Trembling .48, as untouched. → `listen/nuty`.
- **The owner on `listen/nuty` (21:05)**: that was not the film's method: no lengthening, no shortening, hardly any melody. Right: only one height per vowel had been moved.
- **The method in full** (`repair_film.py` → `listen/film`): three heights in every vowel, vowel lengths of hers (.6 to 1.8 times), her pauses (she has none extra in these four lines), even cuts, then Sidon. Likeness to the actress at the vowels, four lines, 1 = the same: melody (correlation) untouched take -.21 to .66, `nuty` .76 to .94, now .98 to .99, size of the movement .95 to 1.02 of hers; vowel lengths .43 to .80 before, .87 to .91 now. Trembling .49 st (untouched .46, exact copy .63). A second version has 1.4 times her movement (trembling .58). Not judged by ear yet.
- **The owner on `listen/film` (21:19, 21:22)**: breaks where the actress is low and hoarse, also in line 1 where she shouts a little; in line 3 the melody flies up and down inside a syllable, "to" is "toOo". And the aim: **a NATURAL melody, perhaps close to the actor's. Imitating the actor was only a foothold to get there faster.**
- **An error of ours, found on that "to"**: `robot_look.letters()` lets a word run on while it is loud and lets the next one start early, so where words run together BOTH claim the same stretch. Her "To," and "że" share 270 ms: "o" was taken to last .30 s, hence stretched 1.8 times and given the melody of both. Overlaps over 20 ms: 10 of 21 word borders of hers, 8 of 21 in the clips. It is in every melody version of this evening (`melodia_sidon`, `kolejnosc`, `ciecia`, `nuty`, `film`) and as a sketch in `ciecia`; also her voice starts 60 ms before the aligner's "o". So the likeness of .98 to .99 was measured with the same wrong borders and proves nothing. Not fixed yet.
- Not neutralised either: `repair_film.py` adds her movement on top of the generator's own; hoarse readings are taken as true.
- **Version 1 of the acting synthesizer (the owner's task, 21:29: detect the stress and the kind of melody, make both better).** `detect.py`: vowels by spectrum (not the aligner), how much each word stands out, ending up / level / down. Check on 14 film lines with a known main word: after the film automat it is the strongest word in 10 of 14 and second in the other 4 (guessing about 3); before the automat 3 of 14. The automat and the detector share their cues, so this shows that it reads what was put in, not that it hears as people do.
- `director.py`: main word and ending from the meaning of the line, eight takes, the take which already does it (minus voice breaks), then a correction kept only if the detector finds it better. The main words chosen from meaning are also the actress's strongest in 2 of 4 lines ("tok", "uczciwą") and nearly in a third ("hrabską"). The film's full recipe made three of the four lines worse by the detector: those takes were already right. Kept: a gentle correction in lines 2 and 3, none in 1 and 4. → `listen/wersja1`.

## Question 6: pauses (`bench/play_pauses.py`, 2026-12-29 22:00)

Measured on the cues of Dulska, one actress, forced alignment. Silence from the last letter of a word to the first letter of the next, s; the alignment is coarse, so compare with "no mark".
"Drawn out" = length of the word before the mark against words with as many letters inside a phrase (1 = the same).

| mark | n | quarter / middle / three quarters | drawn out |
|---|---|---|---|
| none | 7182 | .06 / .06 / .10 | 1 |
| , before że, co, bo, który... | 264 | .06 / .10 / .16 | 1.15 |
| , elsewhere | 404 | .06 / .12 / .28 | 1.23 |
| dash | 267 | .10 / .30 / .56 | 1.25 |
| ! | 187 | .16 / .46 / .66 | 1.37 |
| ... | 381 | .34 / .54 / .72 | 1.35 |
| . | 558 | .44 / .58 / .72 | 1.25 |
| ? | 129 | .42 / .60 / .78 | 1.27 |

Half of the commas have no silence at all: the break is heard because the word before is drawn out. In "To, że" there is no silence in the sound either: "to" and "ż" are long, 380 ms from one word's start to the next.
The owner rejected the first use of this table (22:24): it drew out the LAST vowel before the pause. The table does not say which syllable is long; the rule from the film does: the stressed one, and the last only falls.
Now (`bench/pauses.py`): the generator says the pause itself (full stop or "..." in its text), the tool only sets the silence; a clip is bent at most once, melody and lengths in the same pass, silence last. Of 20 takes written so, "tok..." had its pause in 4 of 4, "Hanka." and "Hanka..." in all 8, "To..." and "To!" after the right word in 2 of 8.

## Can the agent notice a defect without the owner's ear? (2026-12-29 23:10)

**Absolute measures fail** (`bench/defects.py`, 40 clips: 21 of this evening, 19 from the film with other voices): pitch jumps, climbs inside a vowel, vowel length, holes, roughness. Praised clips and the actress herself reach the same values as the bad ones (climb: praised up to 26 st, "paAnicza" 3.7 to 15.6; roughness: actress 43 to 67, bad clips 30 to 43). Lively acting looks like a defect. Level of 8-16 kHz does separate the film's clips (-42 to -66 dB against 1-4 kHz) from tonight's after Sidon (-13 to -21).
**Comparing with the raw take works** (`bench/damage.py`): both laid over each other by the spectrum without pitch. Over a limit: 9 of 9 clips in which the owner heard our damage, at the right place; 0 of 7 untouched takes; also the one corrected clip which was praised at 21:50. Limits set on the same clips: not yet confirmed on another voice, and "bent" finds a change, not whether it is ugly.
**Still deaf to:** defects born in the generator or in Sidon themselves ("paniCZa", "pokaŻę", "kamieNICą"). Next idea: eight takes of one line are compared with each other, a place where one take differs from all the others is suspicious.
`bench/card.py` = the card for every clip (sure / listen here / level of the top).
