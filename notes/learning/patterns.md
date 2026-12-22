# Polish prosody from nEMO: what the numbers say (agent "patterns")

2026-12-22. Measured on the **complete bank**: 4,481 nEMO lines in bank format v2, of which 4,252 are used (229 with
CTC alignment score < 0.7 dropped). That is 55,106 syllables, all 9 speakers, and 628-792 lines per emotion. The
first version of this note used 509 lines; what changed is in the last section.

Reproduce: `OMP_NUM_THREADS=4 nice -n 19 ~/.cache/lektor-bench/venv/od/bin/python bench/pl_prosody_stats.py
~/.cache/lektor-bench/corpora/nEMO/bank.jsonl` (~15 s). It writes
`~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` (aggregates only; the key `rules` holds the
recommended parameters) and `examples.json` (5 medoid file_ids per template, kept in the cache only). Every number
below is **measured** unless marked [est].

The script is corpus-agnostic. It reads any bank in the pl_align.py format and takes labels from the data. The
language adapter is only the vowel letters and the digraph list for phone counts (`--vowels`, `--digraphs`), plus
the stress rule (the bank's `stress` field, else from_end == 1).

## Limits of the data

- **Statements only.** All 4,481 nEMO texts end in "." (0 "?", 0 "!"). End tones of yes/no questions, wh-questions
  and exclamations cannot be measured here. The closest thing is "surprised", and it does **not** rise at the end
  (below). Question rules have to come from the literature (notes/polish-melody-sources.md) or Common Voice PL.
- Acted, read sentences said in one breath: between words without a comma, a pause > 0.1 s occurs at 2.9 % of
  boundaries.
- Syllables are written syllables (the bank's `pl_syl`, digraphs fixed); prefixes and loanwords may still split
  wrongly. The phone count is approximate (digraphs and a softening "i" before a vowel count as one phone).
- Pitch: st = the syllable's median pitch in semitones over the line's median. A syllable counts only if its voiced
  share is >= 0.5 and |st| <= 12. Beyond that it is creak or a tracker octave jump: 15 % of lines have one, nearly
  always on the last syllable.

## 1. Syllable duration

Method: log syllable duration regressed on position and phone count, with a per-line fixed effect. Each line is its
own baseline, so speaker, emotion and speech rate drop out. Factor = exp(beta), against a word-initial or earlier
syllable (antepenultimate or before) with the same phone count. n = 55,106 syllables. 95 % CI in brackets.

| factor | value | what it means |
|---|---|---|
| +1 phone | **×1.40** [1.396-1.402] | the biggest effect by far |
| penultimate (stressed) syllable | ×1.13 [1.12-1.14] | |
| word-final syllable (polysyllable) | ×1.13 [1.12-1.14] | **as long as the stressed one**: Polish stress is barely durational |
| monosyllable | ×0.97 [0.96-0.97] | mostly clitics (w, i, to, się) |
| line-final syllable, extra | **×1.34** [1.33-1.35] | total ≈ 1.13 × 1.34 = **1.52** over a word-initial syllable |
| penultimate of the line's last word, extra | **×1.21** [1.20-1.22] | final lengthening spreads over the whole last word |
| comma-final syllable, extra | ×1.32 [1.30-1.35] | n = 434 syllables |
| syllable before a pause > 0.1 s (no comma), extra | ×1.33 [1.30-1.35] | a pause lengthens like a line end |
| first syllable of the line | ×1.04 | |

Absolute medians (seconds; p25-p75 in brackets), all positions pooled:
- by phone count: 1 phone 0.070 (0.06-0.09), 2 phones 0.131 (0.11-0.15), 3 phones 0.191 (0.16-0.22), 4 phones
  0.241 (0.20-0.28), 5 phones 0.331;
- by position: earlier syllables 0.121, penultimate 0.150, word-final 0.170, line-final syllable 0.222
  (0.18-0.27), penultimate of the last word 0.181, comma-final 0.221, final monosyllable 0.333.

Durations of the last 4 syllables over the line's median syllable (p50, n = 4,168 lines): s-4 1.00, s-3 0.91,
**s-2 (stressed) 1.15, s-1 (last) 1.50** (IQR 1.16-1.88).

By emotion:

| emotion | line-final extra | comma-final extra | penultimate | speech rate (syl/s) |
|---|---|---|---|---|
| neutral | **1.20** | 1.33 | 1.12 | 5.9 |
| sadness | 1.29 | 1.52 | 1.16 | 5.6 |
| anger | 1.33 | 1.20 | 1.11 | 6.6 |
| happiness | 1.34 | 1.30 | 1.12 | 6.3 |
| surprised | 1.47 | 1.33 | 1.14 | 6.1 |
| fear | 1.47 | 1.28 | 1.12 | 6.0 |

By speech rate (tertiles: < 5.7, 5.7-6.4, > 6.4 syllables/s):
- penultimate: 1.16 / 1.14 / 1.11;
- line-final: 1.35 / 1.33 / 1.34 (the same at every speed);
- comma-final: 1.50 / 1.25 / 1.19.

Speech rate (syllables per second of speech without pauses): median 6.07, p10 5.0, p90 7.4.

**How uneven is natural?**
- Coefficient of variation of syllable durations per line (SD / mean, n = 4,239): p10 0.26, **p50 0.35, p90 0.46**.
  Without the last word: p50 0.32.
- Longest syllable over the line's median: p50 1.85, **p95 2.71**, p99 3.21.
- Neighbouring syllables inside a word: duration ratio p50 1.36, **p95 2.44**, p99 3.30.
- Model residual: SD 0.217 in log. After phones and position, a syllable is still about ±24 % off by chance (1 SD).

So unevenness itself is normal. "niedzieeele" is a syllable that gets long without a reason (phone count, end of
the line, end of the word, a pause after it). It is also too long if it exceeds ~2.7× the line's median syllable.

## 2. Pitch

### End of the line (statements), last 3 syllables, st over the line median, p50 [p25, p75]

| emotion | s-3 | s-2 (stressed) | s-1 (last) | last − previous | share falling (< −1 st) / rising (> +1 st) |
|---|---|---|---|---|---|
| neutral | −0.5 [−1.3, 0.4] | −1.5 [−2.4, −0.5] | **−2.1** [−2.9, −1.4] | −0.8 | 41 % / 6 % |
| sadness | −0.7 | −0.7 [−1.9, 0.0] | **−0.8** [−1.8, 0.2] | −0.2 | 17 % / 22 % |
| happiness | −0.6 | −1.2 [−3.1, 0.75] | **−3.7** [−5.3, −1.7] | −1.45 | 58 % / 3 % |
| anger | −1.1 | −2.0 [−3.4, −0.7] | **−4.2** [−5.4, −3.0] | −2.0 | 70 % / 1 % |
| fear | −0.3 | −0.7 [−1.7, 0.9] | **−2.0** [−3.45, −0.6] | −1.5 | 59 % / 7 % |
| surprised | +0.9 | **+1.5** [−1.9, 5.6] | **−3.8** [−6.0, −1.8] | **−5.7** | 80 % / 5 % |

n = 319-699 per cell. The shapes are the same for both sexes; the per-sex cells are in the JSON (`pitch.end`).
- Neutral statements **glide** down: −0.5 → −1.5 → −2.1, with a small drop (−0.8) on the last syllable.
- Anger, happiness and fear add a step down of 1.5-2 st on the last syllable.
- Sadness stays nearly level at −0.8. Its 22 % "rises" are mostly creak and breathy noise.
- Surprised = a peak on the stressed (penultimate) syllable, +1.5 st (IQR up to +5.6), then a drop of 5.7 st into
  the last syllable. That is a rise-fall, **not** a question rise.

### Peak, range, steps, declination

- **Where the peak is** (the line's highest reliable syllable):
  - Median relative position: 0.13-0.22 of the line for neutral, sadness, anger and happiness; fear 0.31; surprised
    0.57.
  - Peak on the first word: neutral 46 %, sadness 50 %, anger 40 %, happiness 36 %, fear 31 %, surprised 20 %.
    On the first two words: 69-72 % for neutral, sadness and anger.
  - Surprised: 44 % of peaks fall on the 5th word or later.
  - Peak on a stressed (penultimate) syllable: neutral 27 %, sadness 43 %, fear 47 %, anger 51 %, surprised 50 %,
    happiness 54 %. Calm lines peak on their first syllables, wherever the stress falls.
- **Range** (max − min syllable st per line; p50, female / male): neutral 7.2 / 6.8, sadness 8.9 / 4.2, anger
  7.1 / 7.0, fear 5.0 / 5.6, happiness 10.3 / 9.75, surprised 10.6 / 10.7. The robust p90−p10 range is about 60-65 %
  of that (neutral 4.7 / 4.3).
- **Steps between neighbouring syllables** (|Δst|, n = 39,867 pairs):
  - inside a word: p50 1.0, p75 2.2, p90 4.5, **p95 6.4**, p99 11.7; across words: p95 6.1.
  - Signed steps are skewed downwards (p5 −5.3, p95 +3.7): Polish moves by small steps down and rarely jumps up.
  - p95 by emotion: fear 4.0, anger 4.1, neutral 5.3, sadness 5.4, surprised 8.4, happiness 8.6.
- **Glide inside a syllable** (st1 − st0): p50 −0.4; |glide| p90 4.5, p95 6.2.
- **Declination** (per-line linear slope of syllable st over time, p50): anger −2.6 st/s, happiness −1.9,
  neutral −1.6, sadness −1.25, fear −0.9, surprised −0.5. Over a 2.5 s line that is −4 st (neutral) to −6.5 st
  (anger).
- **Level vs the speaker's neutral median** (p50, F / M): anger +2.7 / +3.5, fear +4.0 / +3.6, surprised
  +2.8 / +4.1, happiness +2.5 / +3.0, sadness −0.85 / −0.6.

## 3. Comma (clause) boundaries

n = 529 lines with an aligned comma (415 with both syllables voiced).
- **Pitch at the comma:** the move into the comma's last syllable is p50 −0.8 st (IQR −3.6 to +0.5): rise 18 %,
  level 36 %, fall 46 %. **There is no regular continuation rise in nEMO.**
- What separates a comma from a line end is the **level**: the comma-final syllable sits at 0.0 st (the line median;
  IQR −1.8 to +1.1), while a line-final syllable sits at −0.8 to −4.2. The voice stays in the middle and does not
  fall to the bottom.
- **Comma pause:** p50 0.04 s, p75 0.11, p90 0.24; only 27 % of commas have a pause > 0.1 s. Word gaps without a
  comma: p95 0.08 s.
- **Lengthening:** the comma-final syllable is ×1.32 longer (×1.50 in slow speech, ×1.52 in sadness). The
  lengthening marks the boundary more reliably than the pause does.

## 4. Melody templates

Two methods. Both work on per-syllable st over the line median.
- **Rule-based shape classes** (the main deliverable): where the peak sits × how the line ends.
  - Peak: early (first 30 % of syllables), late (last 3 syllables), otherwise mid.
  - End: the last reliable syllable minus the one before it: fall < −1.5 st, rise > +1.5, otherwise level.
  - Contours are given at 8 points spread evenly over the syllables. n = 4,052 lines.
- **k-means** on the same 8-point contours. The silhouette is only 0.11-0.15 for k = 3-6, so the contours form a
  continuum rather than clear clusters. The k-means result agrees with the classes: flat with a late bump 41 %,
  hat-and-fall 37 %, high-start decline 22 %.

| id | shape | share | 8-point contour p50 (st) | last 4 st | last 4 durations (× line median) | most typical of (share of that emotion's lines) |
|---|---|---|---|---|---|---|
| **T1** | early peak, gliding down, level end | 32 % | +1.9 +1.4 +0.8 +0.2 −0.1 −0.5 −1.1 −1.8 | −0.5 −1.0 −1.6 −1.8 | 1.00 0.93 1.14 1.42 | sadness 43 %, neutral 37 %, anger 32 % |
| **T2** | early peak, gliding down, final step down | 21 % | +1.8 +1.4 +0.8 +0.3 −0.1 −0.3 −0.7 **−4.0** | −0.3 −0.3 −1.1 −4.0 | 1.00 0.88 1.15 1.50 | anger 30 %, happiness 24 %, surprised 21 %, neutral 20 % |
| **T3** | flat with a small mid hump, level end | 13 % | +0.3 +0.4 +0.5 +0.9 +0.7 −0.1 −0.9 −1.9 | −0.1 −0.8 −1.6 −1.9 | 1.00 0.92 1.14 1.50 | even across emotions (8-15 %) |
| **T4** | hat: up to mid-line, hold, final step down | 10 % | −0.2 +0.2 +0.4 +0.8 +0.6 +0.2 −0.1 **−3.9** | +0.2 +0.1 −1.0 −3.9 | 1.00 0.89 1.15 1.57 | happiness, surprised (12 %) |
| **T5** | late peak on the last word's stress, then a drop | 9 % | −0.4 −0.1 −0.1 −0.2 −0.1 +0.5 **+2.7 −2.6** | +0.4 +2.5 **+3.4 −2.6** | 1.00 0.87 1.16 1.60 | surprised 29 %, fear 12 % |
| rest | rising (7 %), unvoiced (6 %) or late-level (3 %) ends | 15 % | | | | none dominant |

The spread around a template is about ±1-2 st in the middle of the line and ±2-4 st at its first point and its end
(IQR), so the numbers are a centre, not a must.

Text for the LLM (the agent picks one per phrase, then fits the numbers onto the syllables) [est on phrasing]:
- T1 "calm statement": highest on the first word (about +2 st), steady glide down, last two syllables near −2. For
  neutral narration, sadness, restrained anger.
- T2 "firm statement": as T1, but the last syllable steps down to about −4. For anger, decisive or excited lines.
- T3 "flat information": near the middle, a small lift (+1) on the key word mid-line, gentle descent to −2.
- T4 "hat": climb to a +1 plateau on the key word mid-line, hold, then step down to about −4 on the last syllable.
- T5 "surprise / news": flat until the last word, its stressed syllable jumps to +3, the last syllable falls to
  about −2.5.
In every template:
- the last syllable is the longest (×1.4-1.6 of the line's median syllable);
- the stressed syllable before it is ×1.15;
- earlier syllables are short and their length follows the number of sounds.

## What to change in our rules

1. **Rhythm factors in the dirg build.** abs (board 23:20) measured that ×1.1 / ×1.25 make the rhythm worse than
   Edge alone (syllable-length error 0.40 vs 0.26 log2). The data explains why. A TTS already makes a syllable's
   length follow its sounds (×1.4 per phone) and gives both the penultimate and the word-final syllable their ×1.13.
   Multiplying every penultimate syllable by 1.1 again doubles it, and penultimates gain nothing over word-final
   syllables anyway. Recommended:
   - drop the ×1.1 on every penultimate syllable;
   - keep Edge's syllable lengths for inner syllables (factor 1.0);
   - the line's last syllable ×1.34 (by emotion: neutral 1.20, sadness 1.29, anger/happiness 1.33, fear/surprised
     1.47), applied after Edge is made to read it as non-final (the trailing-word trick);
   - the last word's penultimate syllable ×1.21;
   - a comma's last syllable, and a syllable before a real pause, ×1.32 (×1.5 in slow or sad lines);
   - the 0.18 s voiced floor on the last syllable fits the data (line-final syllables p25 0.18 s whole), but the
     syllable must not exceed ~2.7× the line's median syllable.
   If a TTS gives no usable timing, build durations from `rules.duration_absolute`: the phone-count medians × the
   position factors, scaled by rate.
2. **Never let the LLM set per-syllable length factors.** teach's pilot (board 23:02) found that its factors
   correlate only 0.3-0.4 with real ones, while letters plus position give 0.77. Durations should come from code.
   As a check, flag a line whose within-line CV is > 0.46 (p90) or whose longest syllable is > 2.7× the median (p95).
3. **Director prompt, end tones** (for statements; questions stay on the literature rules):
   - "statements fall": correct, but say how much. Neutral glides to about −2 st with only a small drop on the
     last syllable. Anger, happiness and fear step down 1.5-2 st more on it (anger −4.2, happiness −3.7). Sadness
     stays nearly level (−0.8).
   - "a clause before a comma ends level or slightly rising": nEMO says level-to-slightly-falling, but at the
     line's middle (0.0 st), not down at the line-final level. Rewrite as "a comma clause ends level, in the middle
     of the voice, not low; a slight rise is allowed". Make the comma pause short (p50 0.04 s, mostly < 0.12 s) and
     lengthen the syllable instead.
   - Main accent: calm lines peak on the first word or two and then decline. A late peak on the last word's stress
     followed by a drop is the "surprise / news" shape (T5), not the default.
   - Surprise is not a question: it is a rise-fall on the last stressed syllable.
4. **Max st jumps** between neighbouring syllables:
   - allow up to 6 st (p95 6.1-6.4); treat > 11 st (p99) as an outlier to clip;
   - happiness and surprised: allow up to 8.5 st (p95);
   - fear and anger: 4 st. These emotions are raised in level (+3-4 st over the speaker's neutral) but move in
     small steps;
   - upward jumps are rarer than downward ones (p95 up +3.7, p5 down −5.3);
   - the build's current clip (±10 st over the line, the last two syllables ≤ median + 5) is loose by comparison;
   - ranges per line: 7 st neutral and anger, 5 fear, 10-11 happiness and surprised.
5. **Declination**: add a default downward trend of about −1.6 st/s (neutral) to −2.6 st/s (anger) under the
   accents, so lines don't sit flat and then fall only at the end.
6. Templates for teach and abs: `templates` and `shape_classes` in the model JSON. The tail templates (E1-E3) are
   the same shapes reduced to the last 4 syllables.

## What changed from the 509-line run (full bank, 4,252 lines)

Duration factors moved by < 0.02, except:
- the syllable before a pause without a comma: ×1.21 → **×1.33** (509 lines had few such pauses);
- the line-final extra by emotion: neutral 1.15 → **1.20**, sadness 1.36 → **1.29**;
- the comma-final extra by emotion: neutral 1.14 → 1.33, sadness 1.66 → 1.52, fear 1.41 → 1.28; overall
  1.31 → 1.32.

Pitch and boundaries:
- end tones: surprised's last drop −4.6 → −5.7 st; happiness's last − previous −2.45 → −1.45; the other end tones
  moved by < 0.5 st;
- commas (n 40 → 415): rise / level / fall 22 / 35 / 43 → 18 / 36 / 46 %; the comma-final level +0.5 → **0.0 st**;
  the comma pause p75 0.15 → 0.11 s;
- step p95: 6.0 → 6.4 overall; fear 3.3 → 4.0, anger 3.8 → 4.1;
- declination: anger −2.45 → −2.6, sadness −1.7 → −1.25, surprised −0.9 → −0.5 st/s;
- ranges: neutral female 6.1 → 7.2, sadness male 5.5 → 4.2 st.

Templates: T1 28 → 32 %, T2 22 → 21 %, T3 14 → 13 %, T4 12 → 10 %, T5 9 → 9 %; the contours moved ≤ 0.4 st. T3
is no longer "neutral-typical": it is spread evenly over the emotions. No recommendation changed direction; the
numbers in the rules are updated to the full-bank values.
