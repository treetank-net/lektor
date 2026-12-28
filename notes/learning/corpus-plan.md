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

## The norm: how sentences are put together (`bench/play_sheet.py norm`, Dulska, one actress for everybody)

| | narration | characters (range over the seven with most lines) |
|---|---|---|
| height, spread between sentences (st) | 1.9 | 2.6 to 4.2 |
| range inside a sentence (st) | 8.1 | 7.2 to 10.4 |
| start to end of a sentence (st) | -4.4 | -2.3 to -4.9 |
| pause before a sentence (s) | 1.37 | 0.46 to 0.88 |

In this recording acting shows in jumps of register BETWEEN sentences and in shorter pauses, much less in how far the voice moves inside one. Rozmowy: spread 3.6 and 3.4.
**Our scene, same measure** (lines of 3+ words): he 3.8 in the film, 2.4 in our Polish version (34/33 lines); she 2.8 and 2.4 (14 lines each); range inside is close (10.2 / 8.8 and 12.6 / 13.3).
So his lines in our version sit too close to one height. Few lines, no intervals computed, not listened to: a lead, not a result.

## Scene by scene

Owner's request (22:53, 22:55): cooperate; go through everything in order; compare what the context leads one to expect with what is heard; calm where emotion is due is also a sign; the norm matters as much as the exceptions.

**Act I, Dulska and the tenant (1560 to 2075 s).** Eight guesses on `listen/dulska` (`bench/play_page.py`), NOT yet confirmed by the owner:
1. calm instead of despair: nearly level and louder; 2. resignation: a run of sentences sinking to -9 st, not one word; 3. indignation gone quiet and low; 4. voiceless start and end around a high middle;
5. the same word repeated 10 to 12 st higher (lecturing); 6. a maxim as steps down from a high start; 7. confidence: the whole reply 5 to 7 st up; 8. irony: level, falls only at the end.
