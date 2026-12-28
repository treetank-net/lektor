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
