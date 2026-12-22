# Polish prosody from nEMO: what the numbers say (agent "patterns")

2026-12-22, 22:17-23:30. Measured on a **partial bank**: 509 of 4,481 nEMO lines (bank format v2, lines with CTC
score < 0.7 dropped), 6,701 syllables, all 9 speakers, all 6 emotions (68-95 lines each). The bank processes
meta.jsonl in its mixed order, so the subset is roughly even over speakers and emotions. Rerun when the bank is
complete: `OMP_NUM_THREADS=4 nice -n 19 ~/.cache/lektor-bench/venv/od/bin/python bench/pl_prosody_stats.py
~/.cache/lektor-bench/corpora/nEMO/bank.jsonl` → `~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json`
(aggregates only, key `rules` = the recommended parameters) and `examples.json` (5 medoid file_ids per template).
All numbers below are **measured** unless marked [est].

The script is corpus-agnostic. It reads any bank in the pl_align.py format and takes labels from the data. The
language adapter is only the vowel letters and the digraph list for phone counts (`--vowels`, `--digraphs`), plus
the stress rule (the bank's `stress` field, else from_end == 1).

## Limits of the data

- **Statements only.** All 4,481 nEMO texts end in "." (0 "?", 0 "!"). End tones of yes/no questions, wh-questions
  and exclamations cannot be measured here. The closest thing is "surprised", and it does **not** rise at the end
  (below). Question rules have to come from the literature (notes/polish-melody-sources.md) or Common Voice PL.
- Commas: only 59 lines with an aligned comma in this subset (550 in the full corpus), so comma numbers have wide
  intervals.
- Acted, read sentences said in one breath: a pause > 0.1 s between words without a comma occurs at 2.9 % of word
  boundaries.
- Syllables are written syllables (bank's `pl_syl`, digraphs fixed); prefixes and loanwords may still split wrongly.
  The phone count used below is approximate (digraphs and a softening "i" before a vowel count as one phone).
- Pitch: st = the syllable's median pitch in semitones over the line's median. A syllable counts only if its voiced
  share is >= 0.5 and |st| <= 12. Beyond that it is creak or a tracker octave jump: 15 % of lines have one, nearly
  always on the last syllable.

## 1. Syllable duration

Method: log syllable duration regressed on position and phone count, with a per-line fixed effect. Each line is its
own baseline, so speaker, emotion and speech rate drop out. Factor = exp(beta), against a word-initial or earlier
syllable (antepenultimate or before) with the same phone count. n = 6,701 syllables. 95 % CI in brackets.

| factor | value | what it means |
|---|---|---|
| +1 phone | **×1.40** [1.39-1.41] | the biggest effect by far |
| penultimate (stressed) syllable | ×1.12 [1.11-1.14] | |
| word-final syllable (polysyllable) | ×1.13 [1.11-1.15] | **as long as the stressed one**: Polish stress is barely durational |
| monosyllable | ×0.96 [0.95-0.98] | mostly clitics (w, i, to, się) |
| line-final syllable, extra | **×1.34** [1.31-1.36] | total ≈ 1.13 × 1.34 = **1.51** over a word-initial syllable |
| penultimate of the line's last word, extra | **×1.22** [1.20-1.25] | final lengthening spreads over the whole last word |
| comma-final syllable, extra | ×1.31 [1.23-1.38] | n = 48 syllables |
| syllable before a pause > 0.1 s (no comma), extra | ×1.21 [1.15-1.28] | |
| first syllable of the line | ×1.05 | |

Absolute medians (seconds; p25-p75 in brackets), all positions pooled: 1 phone 0.071 (0.06-0.08), 2 phones
0.131 (0.11-0.16), 3 phones 0.191 (0.16-0.22), 4 phones 0.241 (0.20-0.28), 5 phones 0.313. By position: earlier
syllables 0.121, penultimate 0.150, word-final 0.171, line-final syllable 0.222 (0.18-0.28), penultimate of the last
word 0.181, final monosyllable 0.331.

Durations of the last 4 syllables over the line's median syllable (p50, n = 494 lines): s-4 1.00, s-3 0.92,
**s-2 (stressed) 1.14, s-1 (last) 1.49** (IQR 1.17-1.89).

By emotion (line-final extra factor): neutral **1.15**, anger 1.33, happiness 1.34, sadness 1.36, surprised 1.45, fear
1.45. Penultimate factor 1.10 (neutral) to 1.17 (sadness).
By speech rate (tertiles: < 5.7, 5.7-6.4, > 6.4 syllables/s): penultimate 1.18 / 1.13 / 1.09, line-final 1.35 /
1.33 / 1.31, comma-final 1.56 / 1.21 / 1.17. Slow speech stresses more, and its comma pauses are longer.
Speech rate (syllables per second of speech without pauses): median 6.0 (p10 5.0, p90 7.3). By emotion:
sadness 5.6, neutral 5.9, fear/surprised 6.0, happiness 6.5, anger 6.6.

**How uneven is natural?** Per line, the coefficient of variation of syllable durations (SD / mean, n = 501):
p10 0.26, **p50 0.35, p90 0.46**. Without the last word: p50 0.32. Longest syllable over the line's median:
p50 1.85, **p95 2.74**, p99 3.14. Neighbouring syllables inside a word: duration ratio p50 1.37, **p95 2.42**,
p99 3.25. So unevenness itself is normal: a line with CV 0.35 sounds natural. "niedzieeele" is a wrong-place
problem: a syllable gets long without a reason (phone count, end of the line, end of the word). It is also too long
if it exceeds ~2.7× the line's median syllable. Model residual: SD 0.216 in log, i.e. after phones and position a
syllable is still about ±24 % off by chance (1 SD).

## 2. Pitch

### End of the line (statements), last 3 syllables, st over the line median, p50 [p25, p75]

| emotion | s-3 | s-2 (stressed) | s-1 (last) | last − previous | share falling (< −1 st) / rising (> +1 st) |
|---|---|---|---|---|---|
| neutral | −0.5 [−1.1, 0.2] | −1.6 [−2.3, −0.5] | **−2.0** [−2.7, −1.3] | −0.45 | 38 % / 8 % |
| sadness | −0.45 | −0.7 | **−0.8** [−1.6, 0.2] | −0.3 | 22 % / 19 % |
| happiness | −0.5 | −0.7 [−2.4, 2.5] | **−3.65** [−5.4, −1.5] | −2.45 | 72 % / 3 % |
| anger | −1.4 | −2.4 [−3.7, −0.7] | **−4.6** [−5.9, −3.2] | −2.0 | 69 % / 2 % |
| fear | −0.2 | −0.9 | **−2.2** [−3.5, −0.8] | −1.85 | 70 % / 7 % |
| surprised | +1.15 | **+1.65** [−1.8, 5.2] | **−3.35** [−5.1, −1.5] | **−4.6** | 84 % / 2 % |

n = 46-87 per cell. By sex the shapes are the same; the per-sex cells are in the JSON (`pitch.end`).
- Neutral statements **glide** down: −0.5 → −1.6 → −2.0, with no separate drop on the last syllable. Emotional
  statements (anger, happiness, fear) add a step down of about 2 st on the last syllable.
- Surprised = a peak on the stressed (penultimate) syllable, +1.7 st (IQR up to +5), then a drop of about 4.6 st
  into the last syllable. That is a rise-fall, **not** a question rise.
- A final rise occurs in 2-8 % of lines, and in 19 % of sad lines (where it is mostly creak noise).

### Peak, range, steps, declination

- **Where the peak is** (the line's highest reliable syllable): the median relative position is 0.15-0.30 of the
  line for neutral, sadness, anger and happiness. It sits on the first word in 30-47 % of lines and on the first two
  words in 50-67 %. Surprised: median 0.56, and 46 % of peaks fall on the 5th word or later. Peak on a stressed
  (penultimate) syllable: neutral 29 %, sadness 33 %, anger 44 %, fear 48 %, surprised 55 %, happiness 69 %. Calm
  lines peak on the line's first syllables, wherever the stress falls. Emotional lines put the peak on a stress.
- **Range** (max − min syllable st per line; p50, female / male): neutral 6.1 / 7.1, sadness 8.9 / 5.5, anger
  7.4 / 6.1, fear 5.0 / 4.7, happiness 10.7 / 10.0, surprised 10.3 / 9.6. The robust p90−p10 range is about 60 % of
  that (neutral 4.3 / 4.1).
- **Steps between neighbouring syllables** (|Δst|, n = 4,820 pairs): p50 1.0, p75 2.1, p90 4.2, **p95 6.0**, p99 11.3
  inside a word. Across words: p95 5.7. Signed steps are skewed downwards (p5 −4.9, p95 +3.4): Polish moves by small
  steps down and rarely jumps up. p95 by emotion: fear 3.3, anger 3.8, sadness 5.4, neutral 5.7, happiness 8.1,
  surprised 8.3.
- **Glide inside a syllable** (st1 − st0): p50 −0.4, |glide| p90 4.4, p95 6.1.
- **Declination** (per-line linear slope of syllable st over time, p50): neutral −1.35 st/s, sadness −1.7,
  happiness −2.1, anger −2.45, surprised −0.9, fear −0.6. Over a 2.5 s line that is −3.4 st (neutral) to −6 st
  (anger).
- **Level vs the speaker's neutral median** (p50, F / M): anger +3.1 / +3.8, fear +3.9 / +3.1, surprised +2.8 / +3.6,
  happiness +2.5 / +1.7, sadness −0.6 / +0.3.

## 3. Comma (clause) boundaries

n = 59 lines with a comma (40 with both syllables voiced).
- Movement into the comma's last syllable: p50 −0.75 st (IQR −3.8 to +0.6). Rise 22 %, level 35 %, fall 43 %.
  **No regular continuation rise in nEMO.** What separates a comma from a line end is the **level**: the
  comma-final syllable sits at +0.5 st over the line median (IQR −1.6 to +1.7), while the line-final syllable sits
  at −0.8 to −4.6. The voice stays up and does not fall to the bottom.
- Comma pause: p50 0.04 s, p75 0.15, p90 0.26. Only 27 % of commas have a pause > 0.1 s. Word gaps without a
  comma: p95 0.08 s.
- The comma-final syllable is lengthened ×1.31 (×1.56 in slow speech). The lengthening marks the boundary more
  reliably than the pause does.

## 4. Melody templates

Two methods. Both work on per-syllable st over the line median.
- **Rule-based shape classes** (the main deliverable): where the peak sits × how the line ends. The peak is early
  (first 30 % of syllables), late (last 3 syllables) or mid. The end is the last reliable syllable minus the one
  before it: fall < −1.5 st, rise > +1.5, otherwise level. Contours are given at 8 points spread evenly over the
  syllables. n = 488 lines.
- k-means on the same 8-point contours. The silhouette is only 0.11-0.16 for k = 3-6, so the contours form a
  continuum rather than clear clusters. The k-means result agrees with the classes (flat 46 %, hat-and-fall 32 %,
  high-start decline 22 %).

| id | shape | share | 8-point contour p50 (st) | last 4 st | last 4 durations (× line median) | most typical of |
|---|---|---|---|---|---|---|
| **T1** | early peak, gliding down, level end | 28 % | +1.9 +1.4 +0.7 +0.2 0.0 −0.4 −1.1 −1.8 | −0.4 −0.9 −1.8 −1.8 | 1.00 0.94 1.13 1.47 | sadness (41 % of its lines), anger, neutral |
| **T2** | early peak, gliding down, final step down | 22 % | +2.1 +1.5 +0.6 +0.2 −0.3 −0.4 −0.8 **−3.7** | −0.2 −0.5 −1.1 −3.8 | 1.00 0.88 1.15 1.50 | anger (34 %), fear, surprised, happiness |
| **T3** | flat with a small mid hump, level end | 14 % | 0.0 +0.3 +0.2 +0.8 +0.7 +0.1 −1.1 −1.7 | 0.0 −0.5 −1.5 −1.7 | 0.95 0.89 1.09 1.47 | neutral (19 %) |
| **T4** | hat: up to mid-line, hold, final step down | 12 % | −0.4 +0.3 +0.5 +1.0 +0.7 0.0 −0.2 **−3.6** | −0.2 +0.1 −1.6 −3.5 | 1.00 0.88 1.14 1.43 | happiness |
| **T5** | late peak on the last word's stress, then a drop | 9 % | −0.6 +0.2 −0.2 −0.1 −0.2 +0.2 **+2.5 −2.3** | +0.1 +2.5 **+3.8 −2.3** | 0.96 0.96 1.19 1.59 | surprised (34 %), fear (14 %) |
| rest | rising or unvoiced ends | 15 % | | | | none dominant |

The spread around a template is about ±1-2.5 st at each point (IQR), so the numbers are a centre, not a must.

Text for the LLM (the agent picks one per phrase, then fits the numbers onto the syllables) [est on phrasing]:
- T1 "calm statement": highest on the first word (about +2 st), steady glide down, last two syllables level at
  about −2. For neutral narration, sadness, and restrained anger.
- T2 "firm statement": as T1, but the last syllable steps down to about −4. For anger, decisive or excited lines.
- T3 "flat information": near the middle, a small lift (+1) on the key word mid-line, gentle descent to −2.
- T4 "hat": climb to a +1 plateau on the key word mid-line, hold, then step down to −3.5 on the last syllable.
- T5 "surprise / news": flat until the last word, its stressed syllable jumps to +3..+4, the last syllable falls to
  about −2.
In every template the last syllable is the longest (×1.4-1.6 of the line's median syllable) and the stressed one
before it is ×1.1-1.2. Earlier syllables are short or even, and their length follows the number of sounds.

## What to change in our rules

1. **Rhythm factors in the dirg build.** abs (board 23:20) measured that ×1.1 / ×1.25 make the rhythm worse than
   Edge alone (syllable-length error 0.40 vs 0.26 log2). The data explains why. A TTS already makes a syllable's
   length follow its sounds (×1.4 per phone) and gives the penultimate and word-final syllables their ×1.12.
   Multiplying every penultimate syllable by 1.1 again doubles it, and penultimates gain nothing over word-final
   syllables anyway. Recommended:
   - drop the ×1.1 on every penultimate syllable;
   - keep Edge's syllable lengths for inner syllables (factor 1.0);
   - line's last syllable ×1.33 (neutral 1.15; fear/surprised 1.45), applied **after** Edge is made to read it as
     non-final (the trailing-word trick);
   - the last word's penultimate syllable ×1.22;
   - a comma's last syllable ×1.3 (×1.5 in slow lines);
   - the 0.18 s voiced floor on the last syllable is consistent with the data (line-final syllables p25 0.18 s
     whole), but it should not exceed ~2.7× the line's median syllable.
   If a TTS gives no usable timing, build durations from `rules.duration_absolute`: the phone-count medians × the
   position factors, scaled by rate.
2. **Never let the LLM set per-syllable length factors.** Its factors correlate only 0.3-0.4 with real ones (teach,
   board 23:02, pilot), while letters plus position give 0.77. Durations should come from code. As a check, flag a
   line whose within-line CV is > 0.46 (p90) or whose longest syllable is > 2.7× the median (p95).
3. **Director prompt, end tones** (for statements; questions stay on the literature rules):
   - "statements fall": correct, but specify how much. Neutral glides to about −2 st with no separate drop on the
     last syllable. Emotional lines step down a further ~2 st on the last syllable (anger −4.6, happiness −3.7).
   - "a clause before a comma ends level or slightly rising": nEMO says level-to-slightly-falling, but it stays at
     the line median (+0.5 st) instead of going down to the line-final level. Rewrite as "a comma clause ends level,
     near the middle of the voice, not low; a slight rise is allowed". Make the comma pause short (p50 0.04 s,
     mostly < 0.15 s) and lengthen the syllable instead.
   - Main accent: calm lines peak on the first word or two and then decline. A late peak on the last word's stress,
     followed by a drop, is the "surprise / news" shape (T5), not the default.
   - Surprise is not a question: it is a rise-fall on the last stressed syllable.
4. **Max st jumps** between neighbouring syllables: allow up to 6 st (p95). Treat > 11 st (p99) as an outlier to
   clip, unless the emotion is happiness or surprised (p95 8 st). For fear and anger, 4 st (p95 3.3-3.8): these
   emotions are raised in level (+3-4 st over the speaker's neutral) but move in small steps. Upward jumps are rarer
   than downward ones (p95 up +3.4, p5 down −4.9). The build's current clip (±10 st over the line, the last two
   syllables ≤ median + 5) is loose by comparison. Ranges per line: 5-7 st neutral, 10-11 st happy or surprised.
5. **Declination**: add a default downward trend of about −1.4 st/s (neutral) to −2.4 st/s (anger) under the
   accents, so lines don't sit flat and then fall only at the end.
6. Templates for teach/abs: `templates` and `shape_classes` in the model JSON. The tail templates (E*) are the same
   shapes reduced to the last 4 syllables.
