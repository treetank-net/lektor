# Teaching the score agent Polish melody: what to show the LLM (agent "teach", 2026-12-22)

Question (owner, 22:14): the dirg score is "tragiczna" because the LLM writes per-syllable pitch from nothing.
Should we "teach" the agent with corpus samples: melody, syllable lengths, visual examples? Answered by measurement:
held-out prediction of real Polish recordings (nEMO) from what we would have at dub time.

Code: `bench/teach_eval.py` (conditions, metrics, results), `bench/teach_retrieve.py` (retrieval + deterministic
transplant, reusable in the dub build). Results and predictions: `~/.cache/lektor-bench/learn/teach/` (results.json,
per_utt.json, pred-*.json, raw/ prompts and answers). nEMO is CC BY-NC-SA: only aggregates here.

## Summary

- **The bare prompt (today's dirg score prompt without the actor) is close to random on Polish melody**: per-syllable
  r 0.13 against the real recording, −0.48 on happy lines. The LLM has no usable idea of how Polish is spoken. This
  is the measured version of "tragiczna".
- **Corpus examples help a lot**: few-shot numeric tables plus short rules give r 0.53 (Haiku and Sonnet alike).
  That is above what two real speakers agree on for the same sentence (r ≈ 0.27-0.39, see below).
- **But code alone does just as well, for free**: `teach_retrieve.py --mode blend` (5 nearest corpus lines
  transplanted onto the syllables, averaged, plus a fixed rule template) gives r 0.51. The paired difference against
  the best LLM is within noise. On durations the code is far better: r 0.78 against the LLM's 0.32-0.59.
- **Format**: numeric tables beat ASCII contour sketches, which were 0.28-0.42 with Haiku (and it miscounted
  syllables). "Pick one of k transplanted candidates" is no better than the nearest example (0.35). A feedback round
  (the LLM's contour shown next to 3 corpus contours, one revision) did not help: Δr −0.01 to +0.01.
- **Real images** (owner, 23:28 and 23:30; section below) tie with numeric tables:
  - PNG melody sketches: r 0.51 (Haiku) and 0.48 (Sonnet), against 0.53-0.54 for tables + rules.
  - Spectrogram + pitch line: 0.46.
  - None of them beats the code. Images cost ~2× the time per call.
- **Recommendation**: the score comes from code (`teach_retrieve.predict(mode="blend")`) and the lengths always come
  from code. The LLM gets that draft plus 3 example tables plus the rules, and edits **pitch only**, for what the
  corpus can't know: the actor's accent, irony, a deliberate sing-song. On corpus lines the draft-editing LLM keeps
  the draft's quality (r 0.48-0.50 vs 0.51). Its gain on film lines is untested here (no actor in nEMO).
- **Not testable on nEMO**: question, exclamation and call melodies. All 90 nEMO sentences are statements ending in
  "." (550 of 4,481 clips have a comma). Rising ends need another corpus (Common Voice pl questions) or the rules.

## Set-up (measured)

- Bank: `bench/pl_align.py` v2 output, a snapshot of 464 lines + the 24 focus clips (full bank still running;
  laptop load ~25). Syllables with voiced < 0.3 or |st| > 12 are treated as unknown (creak, tracker folds).
- Test: 49 lines, the 24 focus clips + 25 more (10 neutral, 10 anger, 8 happiness, 8 fear, 8 surprised, 5 sadness;
  sadness was short in the snapshot). For each test line the example pool **excludes its sentence (in every emotion)
  and its speaker**. Lines in the film are never in the corpus, so the pool must not contain them either.
- What the LLM sees: the Polish text, the emotion in words, the sentence type, and the syllables numbered with stress
  marked (penultimate; monosyllables except clitics). It answers per syllable `[syl, start st, end st, length factor]`
  (the dirg format). Batches of 6 lines per call; 170 LLM calls in all (pilot included).
- Metrics, all against the held-out recording:
  - **r**: Pearson r of per-syllable st (st = mean of start and end, both sides centred), mean over lines. Higher
    is better.
  - **RMSE**: in st. Lower is better.
  - **sd ratio**: predicted spread over real spread. 1 = same.
  - **end MAE**: end movement = the last syllable's end st minus the last stressed syllable's st, compared with the
    real one; only lines whose last syllable is ≥ 50% voiced (30 of 49). Lower is better.
  - **end dir**: fall/level/rise agreement with a 1.5 st dead zone. The real ends are 18 fall and 12 level, no rise.
  - **dur r**: r of log length factors. Higher is better.
  - **r_cons**: r against the mean of the OTHER speakers' recordings of the same sentence, a steadier target. Higher
    is better.
  - **pz**: "corpus-likeness" of the line's shape: the RMS robust z of range, peak position, slope, end movement,
    final lengthening and duration spread, against that emotion's corpus norm. Lower is better; the real recordings
    score 1.08.

## Results (n = lines scored; LLM answers with a wrong syllable count were realigned by syllable text when ≥ 70% matched)

| condition | model | n | r | RMSE | sd ratio | end MAE | end dir | dur r | r_cons | pz |
|---|---|---|---|---|---|---|---|---|---|---|
| (A) bare: dirg-style prompt, no actor | haiku | 49 | 0.13 | 2.91 | 0.66 | 3.84 | 0.57 | 0.32 | 0.12 | 1.22 |
| (A) + feedback round | haiku | 49 | 0.14 | 2.89 | 0.67 | 3.88 | 0.53 | 0.32 | 0.19 | 1.18 |
| (B) rules | haiku | 49 | 0.43 | 2.62 | 0.87 | 2.43 | 0.63 | 0.45 | 0.40 | 0.94 |
| (C) few-shot numeric, 4 examples | haiku | 44 | 0.48 | 2.44 | 0.66 | 3.01 | 0.64 | 0.49 | 0.53 | 0.98 |
| (D) few-shot ASCII sketches | haiku | 43 | 0.28 | 2.66 | 0.47 | 2.84 | 0.67 | 0.39 | 0.32 | 1.08 |
| (B+C) rules + numeric examples | haiku | 45 | **0.53** | **2.28** | 0.74 | **1.75** | 0.73 | 0.54 | 0.50 | **0.85** |
| (B+C) rules + numeric examples | sonnet | 49 | **0.53** | 2.47 | 0.85 | 2.69 | 0.70 | 0.59 | 0.53 | 0.89 |
| (B+C) + feedback round | haiku | 45 | 0.54 | 2.27 | 0.74 | 1.81 | 0.69 | 0.51 | 0.50 | 0.84 |
| (B+C) + feedback round | sonnet | 49 | 0.52 | 2.42 | 0.73 | 2.46 | 0.63 | 0.56 | 0.50 | 0.89 |
| (B+D) rules + sketches | haiku | 40 | 0.42 | 2.47 | 0.81 | 3.47 | 0.72 | 0.47 | 0.46 | 1.02 |
| (B+D) rules + sketches | sonnet | 49 | 0.50 | 2.56 | 0.99 | 3.34 | 0.63 | 0.48 | 0.45 | 0.98 |
| (E) LLM picks 1 of 4 transplants, ≤ 2 edits | haiku | 49 | 0.35 | 3.12 | 1.13 | 2.40 | 0.57 | 0.76 | 0.31 | 1.06 |
| draft: code's blend + 3 tables + rules, LLM edits pitch | haiku | 49 | 0.48 | 2.47 | 0.75 | 2.66 | 0.73 | 0.78 | 0.52 | 0.94 |
| draft: same | sonnet | 49 | 0.50 | 2.44 | 0.77 | 2.62 | 0.73 | 0.78 | 0.51 | 0.94 |
| no LLM: nearest example transplanted | – | 49 | 0.34 | 2.95 | 1.05 | 3.26 | 0.40 | 0.74 | 0.35 | 1.08 |
| no LLM: mean of 5 transplants | – | 49 | 0.43 | 2.56 | 0.75 | 2.42 | 0.67 | 0.78 | 0.39 | 0.92 |
| no LLM: fixed rule template | – | 49 | 0.48 | 2.48 | 0.86 | 3.22 | 0.73 | 0.79 | 0.55 | 1.24 |
| **no LLM: blend (mean of 5 + template)** | – | 49 | **0.51** | 2.39 | 0.73 | 2.38 | **0.77** | **0.78** | 0.52 | 0.95 |
| flat (all 0) / letters-only lengths | – | 49 | – | 2.64 | 0 | 3.52 | 0.40 | 0.72 | – | 2.37 |
| real recording itself | – | 49 | – | – | – | – | – | – | 0.39 | 1.08 |

Paired on the 27 lines every condition scored, differences against the blend (mean ± SE):
- rules + numeric examples: Haiku Δr −0.05 ± 0.05; Sonnet −0.07 ± 0.05.
- draft, Sonnet: −0.04 ± 0.03.
- feedback, Haiku: −0.04 ± 0.05.
- sketches: −0.19 ± 0.04.
- bare: −0.31 ± 0.07.

No LLM condition beats the code-only blend.

By emotion, r for blend / rules + numeric examples (Sonnet) / bare:
- anger 0.75 / 0.75 / 0.38
- neutral 0.62 / 0.65 / 0.26
- sadness 0.58 / 0.55 / 0.41
- fear 0.43 / 0.61 / 0.02
- happiness 0.37 / 0.34 / −0.48
- surprised 0.24 / 0.22 / 0.19

Surprised is the hard one: there is a late peak on the last stressed syllable and a 5-20 st drop (patterns' T5, abs'
KS0_surprised_7), and its timing varies by speaker.

**Ceiling (measured on the bank)**: two speakers saying the same sentence in the same emotion agree at per-syllable
r 0.27 (19 pairs). The same speaker in another emotion gives 0.48. A real recording against the other speakers'
mean gives r_cons 0.39. So r ≈ 0.5 against a single recording is about as far as any text-only method can go: the
rest is each speaker's own choice. The aim is "a plausible Polish speaker", which `pz` measures. On `pz` the blend
and the rules + examples prompts (0.85-0.95) are as corpus-like as real recordings (1.08), and the bare prompt is
not (1.22).

**Durations**: letters alone give r 0.72, and the bank's log-linear model (letters, stress, word-final, line-final,
emotion; fitted per pool) + transplant residuals gives 0.78. Every LLM condition that writes its own lengths scores
0.32-0.59. This matches abs: the dirg ×1.1/×1.25 rules made the rhythm worse than Edge's. **Never let the LLM write
length factors.**

## Real images (PNG) and spectrograms, 23:30-23:50

Set-up:
- Same 49 test lines, pool, metrics and rules. Fresh output folder: `~/.cache/lektor-bench/learn/teach-img/` (PNGs in
  `img/`, answers in `raw/`, `results.json`).
- n is 47, not 49: since this run the bank's low-alignment-score filter drops 2 test lines. All rows below were
  re-scored on those 47.
- Images are matplotlib PNGs in the listening page's style:
  - the pitch line over time, each syllable from its start st to its end st, dotted joins between syllables;
  - darker = louder (the bank's per-syllable dB);
  - a grey line at the line median and the st scale on the y axis;
  - syllables under their spans, stressed ones in capitals and bold; a syllable's width is its real duration.
- One stacked PNG per test line, 3 retrieved examples.
- The claude CLI opens them non-interactively: `claude -p --tools Read --allowedTools Read --add-dir <img dir>`, with
  the path named in the prompt.
  - Verified with one call: Haiku quoted an example's sentence, which appears only in the image, and named the right
    peak syllable.
  - No API key was used.
- Calls: 27 Haiku (F, G, H), 9 Haiku (S), 9 Sonnet (F), plus 1 check. That makes 216 LLM calls for the whole study.

| condition | model | n | r | RMSE | sd ratio | end MAE | end dir | dur r | r_cons | pz |
|---|---|---|---|---|---|---|---|---|---|---|
| (F) rules + 3 example PNGs | haiku | 47 | 0.51 | 2.47 | 0.93 | 2.68 | 0.66 | 0.44 | 0.47 | 0.93 |
| (F) rules + 3 example PNGs | sonnet | 41 | 0.48 | 2.56 | 1.01 | 3.40 | 0.58 | 0.47 | 0.52 | 1.02 |
| (G) code's draft drawn above the 3 example PNGs, edit pitch only | haiku | 47 | 0.52 | 2.40 | 0.77 | 2.49 | 0.72 | 0.79 | 0.48 | 0.95 |
| (H) F + the same examples as tables | haiku | 38 | 0.61 | 2.20 | 1.04 | 2.51 | 0.70 | 0.53 | 0.47 | 0.92 |
| (S) rules + 3 spectrograms (0-5 kHz) with pitch line | haiku | 47 | 0.46 | 2.56 | 0.98 | 2.91 | 0.59 | 0.46 | 0.41 | 0.91 |
| for reference, same 47: rules + tables | haiku / sonnet | 43 / 47 | 0.54 / 0.54 | 2.26 / 2.44 | 0.76 / 0.86 | 1.78 / 2.76 | 0.72 / 0.69 | 0.53 / 0.59 | 0.49 / 0.52 | 0.86 / 0.93 |
| ASCII sketches | haiku | 41 | 0.30 | 2.60 | 0.46 | 2.91 | 0.65 | 0.39 | 0.32 | 1.05 |
| no LLM: blend | – | 47 | 0.52 | 2.36 | 0.74 | 2.44 | 0.76 | 0.79 | 0.51 | 0.97 |
| bare | haiku | 47 | 0.13 | 2.90 | 0.67 | 3.90 | 0.55 | 0.34 | 0.12 | 1.19 |

Paired on the 23 lines all conditions scored, differences against the blend (mean ± SE):
- F Haiku +0.00 ± 0.05
- F Sonnet −0.05 ± 0.04
- G −0.00 ± 0.00
- H +0.01 ± 0.04
- S −0.03 ± 0.07
- rules + tables Sonnet +0.01 ± 0.03

H's 0.61 is a subset effect: it answered only the 38 easier lines.

Reading:
- A real image is as good as numeric tables, and far better than ASCII art (0.30). Haiku also kept the syllable count
  better with images: 0 unusable answers in F/G/S.
- Sonnet did not gain from images.
- The spectrogram adds nothing for melody (slightly worse, within noise). Formants and voicing seem to be noise for
  this task.
- Given a draft (G, and the text draft conditions), the LLM keeps it almost unchanged: |Δr| ≈ 0.002. That is safe,
  but it also shows the LLM adds no corpus knowledge beyond the code.
- Images make sense only for a human or an LLM to *see* the actor next to the Polish draft. They don't teach Polish
  melody better than numbers do.

## Recommendation for the dirg score prompt

1. Compute the draft in code: `teach_retrieve.predict(polish_text, emotion, pool, mode="blend", accent=<actor's
   accent syllable or None>)`. The pool is the bank, excluding nothing at dub time. The retrieval key is all known at
   dub time: emotion, syllable count, stress positions, clause breaks from punctuation, optional gender, and the
   actor's accent (it prefers examples whose peak sits there, and warps that peak onto it). Lengths = the draft's
   factors, final.
2. Show the LLM: the draft as `n:syl [s, e]` rows, 3 retrieved example tables (the same retrieval), and the rules
   block (`RULES` in teach_eval.py; refresh the numbers from patterns' model when the full bank is done). Then the
   actor's information as today. Ask for pitch edits only, with a reason, and keep the draft where the actor gives no
   reason. Output rows must start with the syllable (`["syl", s, e]`), so a miscounted answer can be realigned
   (`teach_eval.fit_rows`). Haiku is enough: Sonnet was not better here.
3. Don't use ASCII contour sketches, spectrograms, "pick a candidate", or a revision round against corpus contours:
   each was measured, and none gained. PNG melody sketches tie with tables, so use either.
4. Question, exclamation and call lines: nEMO has none. Keep the rule ends (yes/no rise on the final syllable) until a
   question corpus is in the bank.

Example prompt fragment (invented sentence and numbers that show the format, not corpus data):

```
LINE 7: "Nie mam pojęcia, gdzie on poszedł."  emotion: afraid; type: statement with a comma clause
actor: main accent on "gdzie" (syllable 6), wide range, fast
DRAFT (from corpus lines of the same shape; lengths are fixed, edit pitch only):
  1:nie [1.0, 0.8]  2:MAM [2.4, 1.9]  3:po [0.6, 0.4]  4:JĘ [1.2, 1.5]  5:cia [0.9, 1.6]
  6:GDZIE [0.5, 0.3]  7:on [-0.2, -0.4]  8:PO [-0.6, -1.4]  9:szedł [-2.8, -3.6]
examples (syllable, start st, end st, length factor):
  "Nie wiem, kiedy to się stało." (fear, 9 syllables)
     nie  +0.9 +0.6 0.70
    WIEM  +1.8 +2.2 1.10
    KIE   +0.4 -0.2 0.95
    ...
RULES: <the rules block>
Reply: {"7": {"edits": [[6, 2.8, 1.5, "actor's accent on gdzie"]], "why": "..."}}
```

`edits` = `[syllable, start st, end st, reason]` and changes only the syllables named. The coordinator can also
accept a full score `[["syl", s, e], ...]`.

## Notes for integration

- `bench/teach_retrieve.py` CLI and API: see its docstring and the board entry at 22:58. `--from-bank ids` predicts
  corpus lines without their own sentence or speaker (used by abs for the audio-side check).
- The st scale is semitones against the line median, and the factor is the syllable's share of the line's mean
  syllable, so `[s, e, f]` drops into dirg directly. Rescale st to the actor's register and range if wanted: the
  blend's spread is ~0.75 of a real single speaker's, being an average.
- LLM predictions for the 49 test lines (including the focus 24) are in `~/.cache/lektor-bench/learn/teach/pred-<cond>-<model>.json`
  as `{file_id: [[s, e, f], ...]}`. They use the syllables of `teach_retrieve.load_bank` (bank v2 syllables, with
  vowel-less words joined to the next).
- Language-agnostic: only the `Lang` adapter (syllabifier, stress rule, vowels) is Polish. The bank format, retrieval,
  transplant, duration model and evaluation are not.
- Since the run, `load_bank` skips lines the bank marks as unsure alignment (`low_score` or score < 0.7, ~1-3%). The
  numbers above were measured without that filter.
- Caveats: n = 49, so differences under ~0.1 in r are noise. The bank snapshot has 488 lines, and the full bank
  (4,481) may help retrieval. `teach_eval.py split` + `run` will rerun on it, with LLM answers cached per
  condition/batch, so new prompts need a fresh OUT dir. The emotion labels in the film will be the director's words
  mapped by `norm_emotion`, not acted categories.
