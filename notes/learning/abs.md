# abs: analysis by synthesis on a speech corpus (agent "abs", 2026-12-22)

Owner's idea (22:14): a practice loop on the corpus. Take a recorded sentence and its text, synthesise the text,
and change the synthesis algorithmically (no neural networks) until it is as close to the recording as possible.
His wider goal (22:18): for any corpus in any language and any TTS engine, find the transformation from the
synthesised sample to the target sound that makes the difference smallest, given only the target sentence.
His steer (22:54): "the whole point is finding the score and using it efficiently".

Code: `bench/abs_loop.py` (venv/od). Data and per-utterance results stay in `~/.cache/lektor-bench/learn/abs/`
(nEMO is CC BY-NC-SA). This note holds only aggregate numbers.

## Method

1. **Adapters** (the only instance-specific parts):
   - TTS adapter: text + gender + rate → audio + word boundaries. Edge (`pl-PL-MarekNeural` / `ZofiaNeural`) comes
     first. It is spoken with a trailing " tak" that is cut off (word_prosody's trick: the last vowel stays voiced).
   - Language adapter: syllabifier with nucleus offsets (`pl_syl.pl_syllables_nuc`), vowel letters, and a letter
     romanisation for the aligner.
2. **Same analysis for every signal.** The human wav, the TTS audio and the OUTPUT all go through the bank's own
   aligner (`pl_align.align_one`, format v2: torchaudio MMS_FA, boundaries at the midpoints between CTC spikes) and
   the shared tracker (`pitch_track.track`). Per syllable this gives t0/t1, the nucleus, and the median pitch st plus
   st0/st1 (first and last voiced third), in semitones against the utterance median.
3. **Score**: per syllable, a start pitch, an end pitch (st against the speaker's median) and a length factor
   (syllable duration / the line's mean syllable). The score comes from the human recording (the ceiling) or from a
   source we could have at dub time (below).
4. **Transfer** (PSOLA, `word_prosody.resynth_full`):
   - Durations: a DurationTier, piecewise constant per syllable. The line is scaled to the target speech time,
     which is the human's here and would be the slot at dub time. Edge's word gaps are kept.
   - Pitch: a PitchTier rebuilt from the score on Edge's register, which is the Edge line's median Hz. Options:
     flat (one point per syllable), slope (st0/st1 at 17 % / 83 % of the syllable's voiced part), or full (the human
     contour, warped with knots at the syllable edges and the nucleus). Strength `gain` scales the st deviations and
     `dgain` the log length factors.
   - Unreliable human syllables (voiced < 0.5 or |st| > 12: creak, tracker errors) give no pitch point. PSOLA
     interpolates across them.
5. **Measure against the human recording** (lower is better unless marked):
   - `st_mae`: per-syllable pitch error in st, after removing the line's mean offset.
   - `corr`: Pearson correlation of the per-syllable st (higher is better).
   - `range`: the output's p10-p90 syllable range over the human's (1 = same).
   - `dur`: mean |log2| of the ratio of syllable length shares (0.26 ≈ ±20 %).
   - `end_ok`: the end direction (last syllable against the two before it, ±1 st → rise/fall/level) matches
     (higher is better).
   - `jumps`: pitch jumps > 2.5 st between 10 ms frames, per voiced second (PSOLA glitches; the human median is ~1.7).
   - `hnr`: median harmonics-to-noise in dB (higher is cleaner).
   The score tables use the time-mapped spans (Edge's spans mapped through the duration tier: fast, but they
   measure the intended lengths). The spectral/formant run (section 3) force-aligns every output again, so there
   the spans are what PSOLA really delivered. `run --realign` does the same for any table row.

Sets: train = the team's 24 focus clips + 16 more (40, all 9 speakers, 6 emotions); test = 40 clips of OTHER
sentences (no sentence in common with train). Retrieval pools exclude the target's sentence and speaker.

## Results (measured; train n = 40, test n = 40 held-out sentences; all speakers, all 6 emotions)

### 1. Ceiling: the true score through PSOLA (the transfer itself is not the bottleneck)

With the human's own score, pitch only (Edge's timing kept), the per-syllable pitch error drops from 2.8-3.0 st
(Edge alone) to 0.86-0.89 st, and corr rises from 0.22-0.34 to 0.89-0.93 (train / test). On 20 of the 24 focus
clips st_mae is 0.2-0.6 st. With lengths too (strength 1.0) st_mae is 0.71 / 0.75, the syllable-length error
0.00 (by construction), and the end direction is right in 0.73 / 0.78 against Edge's 0.58 / 0.48.
The remaining error comes from four things:
- lines with creak or > 12 st jumps (KS0_surprised_7: −21 st in 0.2 s; the shared tracker folds such a drop as an
  octave error);
- unvoiced or very short syllables, which get no pitch point;
- PSOLA's own small misses (the reached pitch is within 0.5 st of the target up to ±12 st, see 4);
- the slope model: two points per syllable cannot carry a rise-fall inside one syllable.

Contour inside the syllable (EB0_neutral_7, a single clip, so only indicative):
- flat: one point per syllable gives the lowest st_mae (0.24) but the wrong movement inside the syllable
  (move_mae 1.4);
- slope: st0 → st1 gives the best movement (move_mae 0.3) at a higher st_mae (0.6);
- full: the human contour copied with a nucleus-aligned warp gives st_mae 0.30 and corr 0.99, but more frame
  jumps.
On the 40 train clips, the slope transfer at strength 1.0 gives st_mae 0.71 and corr 0.89. The planned full
flat/slope/full sweep over 40 clips was cut when the owner moved the goal to the score (22:54).

### 2. The score we could have at dub time (the owner's point: finding the score)

Test set (held-out sentences). st_mae is in st, lower is better. corr is higher-better. range is the output's
range over the human's (1 = same). dur is |log2| of the length-share ratio, lower is better. end is the share of
lines whose end direction is right, higher is better.

| source (how applied) | st_mae | corr | range | dur | end |
|---|---|---|---|---|---|
| Edge alone | 2.84 | 0.34 | 1.74 | 0.28 | 0.48 |
| dirg rhythm (penult ×1.1, final ×1.25) | 2.83 | 0.34 | 1.74 | 0.44 | 0.48 |
| monotone (score = 0) | 2.33 | 0.11 | 0.01 | 0.28 | 0.18 |
| Edge's own melody ×0.5 | 2.26 | 0.32 | 0.81 | 0.28 | 0.35 |
| teach nn (1 retrieved line), strength 0.5 / 1.0 | 2.34 / 2.68 | 0.15 / 0.17 | 0.50 / 1.01 | 0.35 / 0.31 | 0.30 / 0.50 |
| teach mean of 5, pitch only 0.75 | 2.23 | 0.29 | 0.48 | 0.28 | 0.55 |
| patterns' line template (by emotion), 1.0 | 2.17 | 0.26 | 0.28 | 0.28 | 0.40 |
| teach blend (½ mean5 + ½ rule template), pitch only 0.75 | 2.18 | 0.34 | 0.45 | 0.28 | 0.65 |
| teach blend, pitch 0.75 + lengths half-way from Edge's | 2.21 | 0.33 | 0.48 | 0.25 | 0.65 |
| **mix: 0.3 × Edge's melody + 0.7 × blend, pitch 1.0** | **2.16** | **0.41** | 0.79 | 0.28 | **0.73** |
| mix 0.3, + lengths half-way from Edge's to blend's | 2.18 | 0.40 | 0.80 | **0.25** | 0.70 |
| mix 0.5 (half Edge, half blend) | 2.26 | 0.38 | 1.00 | 0.28 | 0.68 |
| true score, 1.0 (ceiling) | 0.75 | 0.90 | 0.99 | 0.00 | 0.78 |

Train (40 clips; it contains the 24 focus clips that teach's pilot picked its variant on, so it is optimistic):
- Edge alone: corr 0.22, st_mae 3.05;
- blend, pitch only at 0.75: corr 0.42, st_mae 1.80, end 0.65;
- the true score: corr 0.89.
- mix 0.3: corr 0.34, st_mae 1.99, end 0.75; mix 0.5: corr 0.31, end 0.70. Train confirms 0.3 > 0.5. Two weights
  were tried on test, so the test row carries a mild selection effect.

Findings:
- **Edge's own melody already carries much of the line's shape** (test corr 0.34). No retrieved or template score
  alone beats it on shape; the nearest single example is worse (0.15).
- **Edge's range is 1.7-2× nEMO's.** Edge starts lines +5..+7 st high, where nEMO speakers start near their median.
  Anything that narrows the range cuts st_mae (2.84 → 2.2); a monotone line scores 2.33. So never judge by st_mae
  alone: read corr and end with it.
- **The end tone is where retrieval helps**: blend gets 0.65 against Edge's 0.48, and the mix 0.73 (the ceiling is
  0.78).
- **The best dub-time recipe found is a mix**: keep 30 % of Edge's own melody (its shape) and take 70 % from the
  retrieved blend (its range and line-final fall), applied at full strength. On test this gives corr 0.41,
  st_mae 2.16 and end 0.73. It is the only source that beats Edge on all three.
- **Strength**: for the retrieved scores, 0.5-1.0 changes st_mae by < 0.1 st. A wrong score applied at full strength
  hurts in the expected way (nn: st_mae 2.34 → 2.68 from 0.5 to 1.0). For the blend, 0.75 is a safe default; for the
  mix, 1.0 is better.
- **Lengths**: Edge's own rhythm (0.28) beats every score applied over even syllables (0.28-0.35). Mixed half-way
  with Edge's own lengths (f = f_edge^0.5 · f_score^0.5), the retrieved or modelled lengths gain about 10 %
  (0.25 test, 0.225 train). The true lengths would reach 0.14 at half strength. **The dirg ×1.1/×1.25 rules make
  rhythm worse** (0.44 against 0.28).
- Durations and pitch are independent here: lengths alone do not move the pitch numbers, and the reverse holds too.

### 3. Spectra and formants (12 focus clips; spans re-aligned on every output)

Spectral distance to the human after a syllable-by-syllable time warp, compared with Edge alone (lower = closer).
"MCD" is torchaudio MFCC c1-c24 (natural-log scale); its absolute values (~80) are NOT comparable to SPTK MCD
figures, only the differences are.

| signal | MCD | log-mel L1 (dB) | closer than Edge |
|---|---|---|---|
| Edge alone | 84.7 | 9.63 | |
| true score 0.5 / 0.75 / 1.0 | 80.5 / 80.5 / 80.7 | 9.20 / 9.12 / 9.03 | 11 / 12 lines |
| true score, pitch only | 81.2 | 9.34 | 12 / 12 |
| true score, lengths only | 83.6 | 9.29 | 8 / 12 |
| teach blend (0.75, lengths half-way) | 81.5 | 9.27 | 11 / 12 |

- PSOLA brings the signal spectrally CLOSER to the human, not further, even at full strength. Most of the gain is
  the pitch (the harmonics show in the low mel bands); the lengths add a little.
- **Formant shift by PSOLA** (|ΔF| between output and Edge in the same syllable, median Hz, F1/F2/F3; n ≈ 160
  syllables):
  - pitch shift < 2 st: 16-21 / 27-30 / 27-31 Hz;
  - 4-7 st: 24-32 / 21-43 / 32-56 Hz;
  - > 7 st: 37 / 47-69 / 25-28 Hz.
  So formants start to move measurably past ~7 st: F1 by ~7 %, F2 by ~4 %, at the order of a just-noticeable
  difference. Stretch has no clear effect up to 1.6×, and at > 1.6× it is about +10 Hz.
- **Transitions under stretch**: the F2 slope over the first 30 % of a syllable falls with stretch. At > 1.6×
  stretch it is 3,640 Hz/s against Edge's 4,410 (−18 %). Human transitions keep their speed and stretch the steady
  part instead, so long PSOLA stretches flatten the consonant-vowel transitions. Human median F2 slope:
  5,700 Hz/s in, 3,760 out. Edge: 7,420 in, 5,490 out, i.e. Edge's transitions are sharper than nEMO's.
- **Edge vs corpus vowels** (nucleus medians, Hz, F1/F2; n = 4-25 per cell, few speakers):
  - Zofia's front vowels are more fronted than nEMO's women: /e/ F2 2,088 vs 1,731, /y/ 1,952 vs 1,685,
    /a/ 831/1,851 vs 713/1,568.
  - Zofia's back /u/ is further back: F2 956 vs 1,130.
  - Marek: /a/ is less open (F1 542 vs 640), /u/ further back (F2 838 vs 1,049), /i/ F2 2,138 vs 1,610 (the
    human /i/ value is likely pulled down by soft-consonant contexts).
  This is timbre and accent: PSOLA does not change it, and VC would.
- PNGs for the listening page: `~/.cache/lektor-bench/learn/abs/png/<fid>.png`, 6 focus clips. Panels: human /
  Edge / true score 1.0 / blend, all warped onto the human's syllable axis. Each shows a linear spectrogram
  0-5 kHz, F1-F3 dots, pitch (cyan, log 70-400 Hz) and syllable labels. The panel wavs are `<fid>__<signal>.wav`
  next to them.

### 4. PSOLA's limits (uniform stretch × shift on 10 whole Edge lines)

Each cell is the change in HNR against Edge's own (dB), with the change in frame pitch jumps per second after the
slash.

| stretch \ shift | −8 st | −4 | 0 | +4 | +8 | +12 |
|---|---|---|---|---|---|---|
| 0.5× | −5.3 / +0.5 | −4.2 / +1.0 | −2.9 / +1.9 | −2.0 / +1.8 | −1.1 / +3.0 | −0.3 / +3.1 |
| 0.67× | −3.9 / +0.3 | −2.6 / +0.3 | −1.4 / +0.6 | −0.5 / +1.9 | +0.5 / +1.6 | +0.9 / +2.4 |
| 1.0× | −1.6 / +0.8 | −0.4 / +1.3 | +0.7 / +0.1 | +1.8 / +0.2 | +2.2 / +0.4 | +2.6 / +0.6 |
| 1.5× | +1.0 / −0.5 | +2.1 / +0.1 | +3.2 / −0.1 | +3.7 / −0.1 | +4.2 / −0.5 | +4.5 / +0.8 |
| 2.0× | +2.3 / +0.5 | +3.2 / +0.9 | +4.8 / +0.2 | +5.0 / +0.0 | +5.6 / +0.4 | +5.9 / +1.1 |
| 2.5× | +3.5 / +0.7 | +4.2 / +0.8 | +5.8 / +0.7 | +6.1 / +0.5 | +6.4 / +0.7 | +6.8 / +0.9 |

- The pitch reached is within 0.5 st of the asked shift up to ±12 st at 0.67-2.0× stretch. It falls short at 2.5×
  and +12 (10.3 st).
- Compression below ~0.67× is the clear failure: HNR −1.4 to −5 dB (rougher) and +2-3 pitch jumps per second.
  Downward shifts make it worse.
- Stretch over ~1.5× raises HNR by 3-6 dB. The repeated periods make the vowel unnaturally periodic, the "buzzy",
  drawn-out "niedzieeele" sound. Together with the flattened transitions in 3, it sets a practical stretch limit of
  ~1.5×.
- Recommended limits: per-syllable stretch 0.67-1.5×, pitch shift within ±8 st of Edge's own (> 7 st also moves
  the formants). Beyond them, re-synthesise with an Edge `rate` closer to the target instead of stretching.

## What PSOLA cannot do

- It cannot create a pause where Edge has none: there is nothing to stretch. nEMO lines have no pauses > 0.15 s, so
  this did not matter here; for the dub, insert silence samples before PSOLA.
- It cannot give a pitch to unvoiced or whispered syllables. Edge's final creak is one; the " tak" trick fixes that.
- It cannot change voice quality (creak, breathiness), vowel formants or timbre (Edge's fronted vowels): that is
  for VC.
- It cannot shorten a syllable much below ~0.67× without roughness, or lengthen it much past ~1.5× without
  buzziness and flat transitions.

## Recommendations for the dub build

1. Keep Edge's own melody, but squeeze it and steer the end: target = 0.3 × Edge's per-syllable st + 0.7 × a
   retrieved blend score (teach_retrieve `blend`), applied with the slope transfer at full strength. This is the
   best measured dub-time recipe (test corr 0.41 vs 0.34, end 0.73 vs 0.48, st_mae 2.16 vs 2.84).
2. Drop the ×1.1 / ×1.25 rhythm rules. Keep Edge's own syllable lengths, scale the line to the slot, and at most mix
   in a modelled or retrieved length factor half-way (f_edge^0.5 · f_score^0.5): about −10 % length error.
3. Limit PSOLA per syllable to 0.67-1.5× stretch and ±8 st shift. Pick Edge's `rate` so the line needs a global
   stretch near 1.0.
4. The large remaining gap (corr 0.41 → 0.90) is the line's shape: which syllable peaks and how the line declines.
   That has to come from the actor (the film's own melody) or a better predictor, not from nEMO retrieval by
   syllable count and stress.
5. Judge every new score source by corr + end + st_mae together on held-out sentences, never on the focus clips
   alone.

## VC (Chatterbox) batch

`~/.cache/lektor-bench/learn/abs/vc-in/manifest.json` holds 20 items: 16 focus clips after the true-score
transplant (`pitch: full`) and 4 Edge-alone controls. Each reference is another sentence by the same speaker.
Measure with `abs_loop.py vcmeasure` once outputs are in `vc-out/`. It reports the per-syllable st slope VC~source
(the compensation gain is 1/slope) and the pitch error against the human before and after VC.

## VC flattening (measured 2026-12-22 23:55, `abs_loop.py vcmeasure`, Chatterbox VC on jmpc, 20 nEMO clips)

- Slope of VC output pitch vs. its input pitch (st around the median; 1.0 = movement kept, lower = flattened):
  0.61 on 16 corpus-transplanted clips, 0.72 on 4 raw Edge clips.
- Range p5–p95: 8.05 → 6.75 st (transplanted), 11.75 → 9.45 st (Edge).
- Distance to the human recording (st MAE, lower is better) on the transplanted clips: 0.82 before VC → 1.23 after VC.
- Consequence (estimate, not yet tested): exaggerate pitch movement before VC by ~1.4–1.6× (within the ±8 st limit)
  so the VC output lands near the intended score.
