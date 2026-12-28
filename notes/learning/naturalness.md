# Naturalness benchmark ("VMAF for speech")

Agent mos, 2026-12-22. Owner: "a benchmark that tells us whether the sound is natural, like VMAF for video".
Code: `bench/naturalness.py` (score clips), `bench/naturalness_report.py` (validation table),
`bench/naturalness_aligned.py` (per-syllable check against a corpus bank), `bench/naturalness_formants.py`
(spectral and formant diagnostics). Venv `~/.cache/lektor-bench/venv/mos`
(CPU torch, ~0.8 GB) + model downloads ~0.4 GB (UTMOS) and a few MB (DNSMOS, Distill-MOS, SQUIM).
Raw scores (cache, not in repo): `~/.cache/lektor-bench/learn/mos/`.

## 1. Candidates (published facts, not measured here unless stated)

| predictor | what it predicts | trained on | language | CPU fit | used |
|---|---|---|---|---|---|
| UTMOS22 strong | listener MOS of TTS/VC naturalness, 1-5 | BVCC (English TTS/VC listening tests) | English | yes, ~1 s/clip | **yes** |
| UTMOSv2 | same, VoiceMOS 2024 | BVCC + more, SSL + spectrogram ensemble | English (+ some Chinese) | slow, large | no |
| DNSMOS P.835 | SIG (speech distortion), BAK (noise), OVRL; plus P.808 MOS | noisy / enhanced speech ratings | language-blind signal model | tiny ONNX | **yes** |
| NISQA v2 / NISQA-TTS | MOS + noisiness, coloration, discontinuity, loudness / TTS naturalness | telephony + English TTS | mostly English; cross-lingual error grows (arXiv 2502.13004) | yes | no (time); "discontinuity" would suit PSOLA glitches, next candidate |
| torchaudio SQUIM objective | no-reference estimates of STOI, PESQ, SI-SDR | simulated noisy/reverberant speech | signal-level | yes | **yes** |
| SQUIM subjective | MOS given any clean (non-matching) reference | BVCC-like MOS | English | yes | no (needs a reference voice) |
| Distill-MOS | speech-quality MOS, 1-5 | distilled from an XLS-R (multilingual SSL) quality model | multilingual SSL base, quality labels mostly telephony | small, fast | **yes** |
| Audiobox Aesthetics | production quality / complexity, enjoyment, usefulness | Meta, speech+music+sound | language-blind | WavLM-sized | no (scope) |
| SQuId (Google) | naturalness in 65 locales | 1M+ ratings | multilingual | weights not public | no |

No predictor validated on Polish was found. All of them judge the SIGNAL (artefacts, noise, voice quality, "sounds
like a good TTS"); none was trained to hear a wrong melody or wrong syllable timing in a given language.

## 2. What the tool computes

`naturalness.py FILES/DIRS --out x.json [--metrics utmos,dnsmos,distill,squim,prosody] [--threads 2]`

- Signal: `utmos`, `dns_sig/bak/ovrl/p808`, `distill`, `sq_stoi/sq_pesq/sq_sisdr`: higher = better.
- Prosody, text-free and language-agnostic (`pros`): syllable nuclei = intensity peaks in voiced frames
  (pitch from `pitch_track.track`), then rate, rhythm irregularity (`ioi_sd`, `ioi_max` = one oddly stretched or
  squeezed syllable), final lengthening, pitch range, neighbour-nucleus pitch jumps, final movement, 10 ms pitch
  glitches (`micro`), voiced share. `pdist` = RMS of robust z-scores against a reference corpus (lower = more
  corpus-like). Reference: 800 nEMO clips (none of the 60 test clips), `learn/mos/prosody_ref_nemo.json`.
  Measured: the detector finds 4.6 nuclei/s where the aligned bank has 6.0 syl/s, so it sees ~3 of 4 syllables.
- Prosody, aligned (`naturalness_aligned.py REF_BANK CLIPS_BANK`): needs the text; both sides aligned with
  `pl_align.py` (bank format v2). Per syllable a duration z: with `--model` the residual of patterns' within-line
  model (position + phone count, `pl_prosody_model.json`) over its residual SD; without it a robust z of
  log(duration / line's median syllable) within class (line-final, penultimate, word-final, other) x letter count.
  `odd_share` = share of syllables with |z| > 2 (lower = better). Melody shape: 8-point syllable contour minus its
  mean, mean RMS distance (st) to the 5 nearest corpus lines (`shape_knn`; `tail_knn` for the last 4 syllables). Plus the line's largest neighbour-syllable pitch step as a corpus
  percentile, duration CV, range, end movement.

## 3. Validation (measured, 2026-12-22, laptop CPU, 2 threads)

Sets: 30 nEMO clips (focus 24 + 6, all 9 speakers, 6 emotions); 14 film lines in four versions: the English
original (demucs vocals, noisy 1968 track), raw Edge pl-PL cut at `NNNN-edge.cut` (Edge was spoken with a trailing
helper word that the pipeline cuts off), `dirgpre` (Edge after the dirg PSOLA melody/timing edit) and `c-dirg`
(dirgpre after Chatterbox voice conversion). Older variants in listen/rezyser (c-bank, c-dir*, c-neu*, c-mono*,
c-timdir*, c-phr1-old, dirm*pre: 27 kinds x 14) were NOT scored: the full run was stopped to free the shared laptop.

### 3a. Signal MOS: mean ± SD (higher = better)

| set | n | UTMOS | Distill-MOS | DNSMOS OVRL | DNSMOS SIG | DNSMOS BAK | SQUIM PESQ | SQUIM SI-SDR dB |
|---|---|---|---|---|---|---|---|---|
| human nEMO | 30 | 3.28±0.49 | 3.56±0.73 | 2.98±0.29 | 3.44±0.19 | 3.71±0.32 | 3.37±0.51 | 24.6±3.2 |
| film original (EN) | 14 | 1.74±0.46 | 2.86±0.36 | 2.47±0.37 | 3.38±0.15 | 2.75±0.57 | 1.67±0.47 | 9.4±6.9 |
| Edge raw (cut) | 14 | 3.80±0.25 | 3.60±0.56 | 3.15±0.14 | 3.38±0.12 | 4.09±0.11 | 3.49±0.27 | 24.9±1.9 |
| dirgpre (PSOLA) | 14 | 2.77±0.28 | 3.32±0.71 | 2.99±0.16 | 3.23±0.16 | 4.02±0.11 | 2.81±0.49 | 18.1±4.1 |
| c-dirg (PSOLA+VC) | 14 | 2.95±0.30 | 3.30±0.36 | 2.98±0.16 | 3.30±0.11 | 3.92±0.16 | 3.50±0.31 | 25.5±3.3 |

Paired over the same 14 lines (same Polish text), Edge -> PSOLA: UTMOS -1.02, worse on **14/14** lines; SQUIM
SI-SDR -6.8 dB (14/14), PESQ -0.69 (13/14), DNSMOS SIG -0.15 (11/14), Distill-MOS -0.29 (8/14, noise level).
PSOLA -> VC: UTMOS +0.17 (better on 7/14); SQUIM recovers fully (VC resynthesises the waveform, hiding PSOLA
artefacts from SQUIM; UTMOS still sees them).

Does a metric rank human > Edge > our modified clips? **None ranks human above Edge**: every model rates clean
Edge at or above the emotional, room-recorded nEMO speech (UTMOS 3.80 vs 3.28). Edge > modified holds clearly for
UTMOS and SQUIM (PSOLA only), weakly for DNSMOS SIG. Film originals score lowest on everything (noise, not prosody).

Kept: **UTMOS** (main number; the only one that drops 14/14 on PSOLA and stays low after VC) and **SQUIM SI-SDR**
(artefact detector for PSOLA output before VC). DNSMOS SIG as an optional secondary. Dropped: Distill-MOS (no
separation), DNSMOS BAK/OVRL (noise, not naturalness), SQUIM STOI (saturated at 0.98-0.99), text-free `pdist`
(AUC 0.40-0.67, its nucleus detector misses 1 in 4 syllables).

### 3b. Prosody vs the nEMO bank (aligned, text known; `naturalness_aligned.py --model`)

Reference: bank.jsonl minus focus-24; human test = focus-24 (patterns' duration model was fitted on a bank that
included them: small leak). Lower = more corpus-like; AUC = P(our line worse than a human line), 0.5 = same.

| measure | human 24 | Edge cut | dirgpre | c-dirg |
|---|---|---|---|---|
| syllables with duration |z| > 2 (patterns' model, residual SD 0.216 log) | 0.00 | 0.15 (AUC 0.86) | 0.08 (0.63) | 0.08 (0.66) |
| duration z RMS | 0.89 | 1.48 (0.89) | 1.11 (0.74) | 1.17 (0.83) |
| melody shape: RMS st to 5 nearest corpus lines (8-point contour) | 0.80 | 1.35 (0.70) | 1.40 (0.66) | 1.31 (0.64) |
| last 4 syllables, same | 0.23 | 0.42 (0.76) | 0.40 (0.71) | 0.45 (0.75) |
| largest neighbour-syllable pitch step, st (corpus p99 11.2) | 4.2 | 6.8 (0.72) | 5.5 (0.59) | 5.4 (0.59) |
| mean within-syllable glide, st | 1.58 | 2.87 | 1.52 | 1.47 |

Medians. By these corpus statistics the dirg lines are closer to nEMO than raw Edge is; they do not reproduce the
owner's "tragiczna melodia". Edge's duration outliers are mostly its squeezed last syllable (no final lengthening,
because of the trailing helper word). Concrete dirgpre outliers to listen to (z of syllable duration): 6 "nie" +2.5;
10 "kiej" -2.8 and a 12.3 st step; 38 "ła"/"by" -3.0/-2.5; 42 "jak" +2.3, "ma" -2.1, 12.0 st step; 57 "patrz"
+2.6, "i(dzie)" -2.4; 59 "u(ciekam)" +2.2, "kam" -2.0.

### 3c. Spectral / formant part (no reference; `naturalness_formants.py`, z vs 400 nEMO clips by voice class)

Features: vowel-space dispersion (Bark), F2 jitter in nuclei, F1/F2 wiggle in long vowels, spectral flux at
syllable joins vs inside syllables, 4-8 kHz / 0.1-4 kHz energy ratio, spectral tilt (dB/octave), HNR level and SD.
Against human (|z|, AUC): all between 0.33 and 0.79, mostly ~0.5: **no reliable separation**. Paired on the same
lines it does show what each step does (measured medians):
- PSOLA (Edge -> dirgpre): HNR +2.5 dB on 14/14 lines (more periodic, "buzzy"), high-band ratio -0.3 dB.
- VC (dirgpre -> c-dirg): high-band ratio -6.3 dB on 12/14 (duller), tilt +1.1 dB/oct, HNR SD -0.7 (0/14 up),
  vowel-space dispersion -0.16 Bark (11/14 smaller: slightly mumbled).
Useful as diagnostics of a processing step, not as a naturalness score.

## 4. Composite proposal

Absolute scores mix voice/recording quality with naturalness (clean Edge beats real people), so judge a modified
line **against the raw TTS of the same text** (paired), plus corpus gates:

1. Signal: dUTMOS = UTMOS(line) - UTMOS(raw TTS, same text). Gate: dUTMOS >= -0.3 (measured: dirgpre -1.02 mean,
   range -1.33..-0.40, 0/14 pass; c-dirg 1/14; the noise of UTMOS on repeated similar clips is not measured yet). Before VC also SI-SDR(SQUIM)
   >= raw - 3 dB.
2. Prosody (needs the text + aligner adapter for the language): share of syllables with |duration z| > 2 <= 0.11
   (human p90), largest neighbour step <= corpus p99 (11.2 st here), melody-shape kNN <= 1.93 st (human p90).
3. One number for ranking variants: N = dUTMOS - 0.5 * (failed prosody gates). Estimate, not fitted: there are no
   human ratings to fit weights to. The owner's A/B choices on the listening page are the cheapest labels to collect.

What it cannot see: whether the accent falls on the word the meaning needs; whether the tune fits the sentence type
and emotion (nEMO has only statements; 4 of our 14 lines are questions); whether the melody matches the actor;
listener taste. UTMOS is English-trained and voice-quality-driven; nothing here is validated on Polish ratings.

## 5. Commands

```
B=~/.cache/lektor-bench
# signal MOS (+ text-free prosody features), 2 threads by default
nice -n 19 $B/venv/mos/bin/python bench/naturalness.py FILES_OR_DIRS --metrics utmos,squim --out x.json
python3 bench/naturalness_report.py x.json [more.json]          # table, AUC vs human, paired Edge->PSOLA->VC
# aligned prosody (clips aligned with pl_align.py into a bank-format jsonl first)
$B/venv/mos/bin/python bench/naturalness_aligned.py REF_BANK.jsonl CLIPS_BANK.jsonl \
    --model $B/learn/patterns/pl_prosody_model.json --out y.json
# spectral/formant diagnostics
$B/venv/mos/bin/python bench/naturalness_formants.py REF_BANK REF_WAVDIR CLIPS_BANK CLIPS_WAVDIR --exclude ids.json
```
Data: `$B/learn/mos/` (scores_small.json, scores_edgecut.json, aligned/bank.jsonl, aligned_scores.json,
spectral_scores.json, prosody_ref_nemo.json).

## UTMOS vs the owner's ear (blind A/B, 2026-12-23 00:34, `bench/blind_page.py`, 14 pairs of the same nEMO sentence, one listener)

- Overall agreement 7 of 13 decided pairs (1 tie): chance level.
- UTMOS gap >= 0.5: 5 of 6 agree. Gap < 0.5: 2 of 7. (Split made after seeing the data; small n.)
- Human vs Edge/VC: owner chose the human in 4 of 4 decided pairs, UTMOS in 1 of 4.
- Edge + human melody and tempo, before vs after VC: owner chose after-VC 3 of 3, UTMOS too.
- Human vs after-VC: 1 tie, 1 human (borderline). Edge vs after-VC: 1 each. Edge vs Edge + human melody without VC: Edge 2 of 2.
  Human melody vs flat melody: human melody 2 of 2.
- Use: UTMOS only flags large processing damage between versions of one sentence. It must not judge how human or how well
  acted a clip is, nor rank small differences. Those go to a blind A/B page.

## Score or voice sample? 2x2 blind rating (2026-12-23 00:47, `bench/cross_vc.py` + `rate_page.py`, one listener, 1-5, higher = more human)

| | clean studio voice | 1968 film voice |
|---|---|---|
| perfect score (nEMO sentence, the human's own melody and lengths) | 4.0 (n=6) | 3.8 (n=6) |
| current film score (corpus blend, film lines fitted to the actor's time) | 3.0 (n=6) | 3.2 (n=6) |

Anchors: human 4.7 (n=3), Edge alone 4.0 (n=3). The voice sample costs nothing measurable (same sentences: 8 ties, 2 up,
2 down), incl. the 2.9 s female sample. The film side costs ~0.8. Rows differ in sentences too, so that includes the
translation and the time fit, not only the melody. Owner is primed on line 52 (hours of listening).

## Melody measures against the owner's ratings (2026-12-23 08:41, `bench/melody_critic.py`, `bench/measure_check.py`)

- Melody critic (small GRU on per-syllable pitch + length + stress/position; real nEMO patterns vs swapped / flattened /
  exaggerated / averaged ones): AUC on unseen speakers and sentences 0.80-0.99 (higher = better, 0.5 = chance).
- Against the owner's 30 blind ratings (Spearman, higher = better): critic 0.02, pitch range 0.32, mean pitch step between
  syllables 0.46, end movement 0.11. 13 decided pairs: critic 9, step 8, range 6, end 5 right.
- Verdict: the critic is not usable as a quality score. It rates Edge's own melody as fake (-0.54) while the owner gives Edge
  4.0. It does separate group averages of our film scores (-0.4) from human ones (1.17). Mean step is the best guide so far,
  but it is one of four measures tried on 30 ratings, so treat it as a hint.
- Current film scores after VC: range 4.4 st, step 0.9 st; human recordings 6.1 / 1.6.

## Four melodies, blind (2026-12-23 09:17, `bench/four_page.py`, 6 film lines, one listener, 1-5, higher = more human)

- Edge's own melody 4.5, current corpus blend widened to a normal range (7.5 st) 4.5, one corpus sentence 4.2, the actor's
  contour 3.8. Closest to the original (4 optional picks): Edge 3, widened 1. The owner stopped picking: hard to judge by ear.
- The old flat blend got 3.2 on five of these lines on the previous page; widened 4.6, Edge 4.6 on the same five. Different
  page and Edge's own lengths now, so not a clean comparison.

## Pronunciation: voice conversion spoils the Polish r (2026-12-23, `bench/r_check.py`, `gop.py`, `r_fix.py`)

- r evidence = MMS aligner log-prob of "r" minus the best of "l"/"w" (higher = clearer). 15 r's, median: Edge before VC 10.7,
  after VC with a clean Polish voice 7.8, with the film (English) sample 5.5. "naprawdę" 12.2 -> -1.4, "strasznie" 11.8 -> 3.2:
  the words the owner had flagged by ear ("naphawdę", "stlasznie").
- Fixes, 12 lines x 3 seeds, mean r / share of weak r (< 3): now 6.7 / 10 %; Polish prompt in the actor's voice (built from our
  own outputs) 6.7 / 17 %, with its embedding too 7.0 / 16 %; source slowed 1.35x and brought back 7.2 / 10 %; Polish prompt +
  each r slowed 2x 6.0 / 16 %. No overall winner, all differences small; large per word ("strasznie" -0.9..3.6 now, 11.1..11.8 slowed).
- The measure is not yet checked against the owner's ear (`listen/er`).

## Pronunciation measures against the owner's ear (2026-12-23 10:07, 20 clips, 0 foreign .. 2 Polish)

- Owner: source slowed before VC 1.4, Polish prompt 1.2, now 1.0, Polish prompt + long r 1.0 (5 lines each). The line matters
  more than the method ("Zaraz po ciebie przyjdą, Barbaro" 2 everywhere).
- r evidence vs the ear: Spearman -0.18. Not usable as a judge.
- Whisper word confidence (`bench/stt_check.py`, `stt_report.py`; higher = surer): small model vs the ear on these 20 clips -0.12;
  vs the 30 naturalness ratings 0.44; vs the 24 four-melody ratings -0.28. Flagged words lower than other words: AUC 0.60
  (small), 0.62 (medium; 0.5 = chance). Inside one line it ranked the owner's best take first on both lines where his ratings
  differed (48, 10).
- Before vs after VC, flagged words: small 0.96 -> 0.69, medium 0.97 -> 0.80; other words 0.92 -> 0.77 and 0.96 -> 0.88. A second,
  independent sign that VC loses pronunciation. Medium was stopped at 60 of 98 clips (14 min on the laptop CPU).
- Use: only to reject takes where a word becomes unintelligible; not to score accent.

## Build v2 of the 14 lines (2026-12-23 10:26, `bench/build_v2.py`; not rated by the owner yet)

- Edge's own melody (one rule: a question Edge does not raise gets +8 st over the last 0.2 s, line 20 only), source slowed
  1.35x before VC, 6 takes, Whisper drops takes that lose a word, Edge's pauses cut to the actor's aligned pauses.
- Found on the way: the trailing " tak" (added to keep a falling end voiced) kills Edge's question rise. Pitch move over the
  line end, with -> without it: line 7 -1.5 -> +6.9 st, line 42 -1.2 -> +10.0 st. Questions are now spoken without it.
- After VC: line ends +9.0 (7), +3.0 (20), +9.8 (42) st. Decay from -10 to -35 dB, median of 14 lines: previous version
  155 ms, v2 140 ms (human 285 ms): **no gain overall**; longer on 9 lines (most where it was 10-40 ms), shorter on 4.
- Correction to the measures table: UTMOS and NISQA-TTS were checked on Polish systems (Spearman 0.843 and 0.336,
  arXiv 2509.04830), see `notes/dubbing-weaknesses.md`; NISQA is dropped as a candidate.

## X-Voice: Polish text straight to the actor's voice (2026-12-23, blind, lines 6 and 10, `bench/xvoice_run.py`, `xv_page.py`)

Owner's ratings, mean of 2 lines (sounds, accent, audio 0-2; same person 0-1; higher = better). X-Voice clips are take 0, the
chain's clip was the best of 6. Two lines, one speaker: a direction, not proof.

| version | sounds | accent | same person | audio |
|---|---|---|---|---|
| Edge + voice conversion (v2) | 1.5 | 1.5 | 1.0 | 1.5 |
| X-Voice, sample = two film lines | **2.0** | 1.0 | 1.0 | 1.5 |
| X-Voice, sample = the line itself in English | **2.0** | 1.0 | 1.0 | **2.0** |
| X-Voice, sample = Edge (control) | 2.0 | 1.5 | 0.0 | 0.5 |

- The English sample does not spoil the Polish sounds. Its weak point is accent and melody; on line 10 the "own" version's
  melody "does not go with the message": it takes over the English line's melody.
- Next: Edge's melody (and syllable lengths) put on X-Voice (`bench/xv_melody.py`): distance from Edge's melody 2.2 -> 0.3 st
  (line 6) and 2.2 -> 0.6 st (line 10). Not rated yet.

- Second blind page (12:33): X-Voice untouched, the take closest to Edge's melody of 6: sounds 2.0, accent 2.0, audio 2.0; with
  Edge's melody put on it 2.0 / 1.0 / 1.0; melody and tempo 2.0 / 0.5 / 0.0; today's chain 1.5 / 1.5 / 1.5. So: choose among takes,
  never bend the clip. "Accent" asked only whether it is natural Polish, NOT whether it matches the original (the owner, 12:41).
- Choosing takes by Edge's melody is wrong for played lines ("They're coming to get you, Barbara"): there the actor's shape is the
  model (`bench/build_xv.py model_of`). Distance to the actor on 52: Edge 4.2 st, best X-Voice take 1.7 st.

- 14 lines (13:31, blind single choice between today's chain, X-Voice with a general sample, X-Voice with the same line in English
  as the sample; X-Voice had 1-2 takes, today's chain was the best of 6). Best in Polish: same line 6, today 5, general 3.
  Closest to the original: **same line 9**, today 4, general 1.
  - The same-line sample carries the acting over: 54 "exactly like the original clip", 57 "wonderful", 59 "ideal tone", 32 "anger
    nicely reproduced".
  - Faults: clips cut at the end (10, 20, 48, 52, 54: no spare time was given), 52 general lost "Barbaro", 38 needs a pause after the
    comma, stiff on 7.
  - Distance-to-the-actor measure, own vs general sample on the 7 played lines where he chose one of the two: agrees on 5 of 7
    (20, 42, 48, 54, 57 yes; 52, 59 no). Weak evidence, chance is 3.5.

- Round 2 (14:18, blind: "which goes into the film", earlier winner against two new X-Voice takes with 0.35 s of spare time, 10 lines):
  new take on 7 (6, 10, 20, 42, 48, 52, 59), earlier clip on 1 (38, both new takes "a tragedy"), none on 2 (7 not rhetorical enough,
  27 no anger). Open wishes: 52 almost has the original melody, 6 stress on the verb, 20 vibrato in the wrong place, 42 more melodic,
  59 "stąd" should fall.
- Scene in context: `bench/scene_mix.py` puts the 14 chosen lines into the film (`listen/scena`). The actor is muted only while the
  Polish line plays (Demucs stems), other lines stay English. Check: Whisper (small) on the finished mix hears the Polish text in
  every dubbed window and no English; slips on 38 ("muszę" for "msza") and 48 ("Bo jak je byś" for "Kiedyś").
- Round 3 (running from 14:3x): a better played line of the same actor as the voice sample (54 for 52, 32 for 7 and 27), new seeds
  for the rest, 41 takes. Not rated yet.
- Round 3 done (41 takes, 14:37): blind page `listen/runda3`, 12 new takes against the clips now in the scene. Distance to the actor
  on 52 (st, lower = closer): same-line sample 1.7-2.4, line 54 as the sample 2.3-3.7, so by this (weak) measure the borrowed acting
  does not help. Not rated yet.
- Round 3 choices (14:50, blind, 7 lines): new take on 6 (52, 7, 27, 42, 6, 59), the clip already in the scene on 1 (20). On 52 he hears
  no real difference between old and new, all lack most of the original melody. Borrowed acting: 27 with line 32 as the sample won,
  but its more played take "seems another actor", and 52 with line 54 "changes the character's voice": a borrowed sample moves the
  voice as well as the acting. 20: "prawda" is offhand, it should ask for agreement ("co nie?"); new text in `bench/line20.py`.
- Line 20, new text, 16 takes: "No ale jesteśmy, co nie, Dżoni?" take 5 is in the scene. End of the line against the median pitch: +5.6 st
  (actress +6.0, previous clip +4.7); pitch range 11.4 st (actress 13.0, previous 8.5); distance to the actress 2.2 st (previous 2.1).
  Chosen by measures only, not heard by the owner yet.

## One voice per character (2026-12-23 15:26)

- Owner on the first scene: he hears the actors change, and lines that are half Polish, half English cannot be judged. Right on both.
- Measured: cosine of speaker embeddings (ERes2Net) between a clip and the character's profile from 14-25 film lines; higher = more
  the same voice. Real film lines against the rest of their own character: Barbra 0.45-0.73, Johnny 0.58-0.84 for normal speech
  (0.28-0.36 for the mock-ghost lines and the last shouts). The 14 clips in the scene: 0.08-0.43. Barbra against Johnny: 0.25.
- By kind of sample (all takes so far, plain lines): general film sample 0.33 (S0) / 0.35 (S1), the line itself 0.28 / 0.32, old chain
  0.25 / 0.28. Matching the film's tone (EQ) changes nothing. So the gap is not the film's sound. Part of it may be the language.
- Doing: `bench/scene_full.py` (whole scene in Polish, 56 segments cut by word times, sample = general + the line itself),
  `bench/even_voice.py` (the owner's idea: Chatterbox VC on the finished Polish clips to even out the voice, melody kept).
- Joined sample (general + the line itself), first take, no choosing: voice similarity mean 0.35, worst 0.17 (55 lines). The 14 earlier
  clips, each chosen from several takes: mean 0.28, worst 0.08.
- Voice evening with Chatterbox VC on those 14: mean 0.28 -> 0.31 (film sample) / 0.32 (Polish sample), worst 0.08 -> 0.20 / 0.24; melody
  moves 1.8-2.0 st on average (part may be pitch-tracking error). Helps only where the voice is far off (54, 57).
- Whole scene mixed twice (`listen/cala`): dub, and original turned down by 14 dB. Whisper hears the Polish lines; slips on 5, 8, 17, 33, 40, 55, 58.
- Spoiled line starts ("I dawno" for "Dawno", "Tak wiesz co" for "Wiesz co"): the clip opens with a loud remnant where the sample's last
  word was cut close. Fix on trial: 0.35 s of silence at the end of the sample (`bench/scene_redo2.py`).
- Owner on the whole scene (17:15, 17:21): acceptable as a lektor; the voice must stay the same, worst inside one speech cut by subtitles
  (3+4+5, 44+45); speeches should be voiced whole; clicks and cut words audible; 52 got worse (his earlier choice is back).
- `bench/seams.py` measures the cuts: 44 of 56 clips flagged, 35 of them open in full sound (first 20 ms above -28 dB of the clip's
  peak). Cause: the voice sample ends right at its last word and spills into the Polish clip. Every sample must end in silence.

## Whole speeches and pauses (2026-12-23 17:50)

- Clips of one speech, voice similarity (cosine, ERes2Net, higher = more the same voice), 9 speeches of Johnny and Barbra. First number: clips
  against each other; second: against the film's Johnny. One clip per line 0.59 / 0.40; whole speech with general + own sample 0.70 / 0.41;
  whole speech with one fixed general sample 0.79 / 0.35. The fixed sample is used from now on: the owner asks for a constant voice.
  Longer clips may raise the first number by themselves, so part of the gain may be clip length.
- The model runs sentences together or puts the pause in the wrong place. `bench/scene_one.py` therefore finds the line boundaries by word
  alignment, cuts there in the quietest spot and moves the sentences: each starts with the actor's, a late one follows after 0.12 s.
  Only silence changes, never the speech. On the 9 finished speeches: 10 of 11 cuts fall in silence (-31 dB or lower against the clip's
  peak), one (4|5) runs together at -16 dB; the latest sentence starts 0.23 s after the actor's; speech ends -1.3 to +1.3 s from the actor's.

## Were the borrowed melodies placed well on the syllables? (2026-12-23, owner's doubt, `bench/peak_timing.py`)

Measured on 80 human Polish clips, 122 stressed syllables with a clear pitch peak (at least 1 st above its surroundings).

- The peak has no fixed place: median 0.46 of the syllable, middle half 0.20-0.73; 15 % lie before the syllable and 15 % after it.
- Borrowed melodies were applied with two points per syllable. Doing that to the speaker's own melody moves the peak by 30 ms (median;
  a quarter by more than 97 ms) and lowers it by 1.2 st (median). Mean pitch error 0.83 st, as much as sliding the exact curve by 20 ms.
- Syllable edges are repeatable: 6 ms median change (a tenth above 16 ms) when a clip is aligned again with 7 or 13 ms of silence in front.
  This shows the aligner is stable, not that its edges are true; there is no hand-marked set to check against.
- So the doubt is right about peaks: that detail was lost. The finding "a borrowed curve does not improve the shape of the line" was
  scored by one median pitch per syllable, so it says nothing about detail inside syllables. X-Voice clips do not use this step.
- If curves come back: copy the whole curve, tied to the vowel (`pitch: full`; error 0.30 st against 0.6 for two points in the earlier test).

## First lines corrected by hand (2026-12-23 18:18, `bench/curve_diff.py`)

Two lines, both "Idą po ciebie, Barbaro." (52 calm start of the teasing, 54 mocking), one listener: a hint, not a rule.

- 54: "Żywiej" (melody x1.3, twice by the numbers) was enough. Range (5th-95th percentile) 7.9 -> 13.9 st, actor 12.8 st.
- 52: redrawn. Range 3.1 -> 13.2 st, actor 8.7. Low start ("idą" 7.5 st down on the second syllable), then a high accent on "cie" (+5.3 st),
  "Barbaro" left flat. Likeness to the actor's curve laid over the line (correlation) 0.19 -> 0.49; 54 had 0.68 from the start.
- Both came out 9 % longer (3.05 -> 3.31 s, 2.12 -> 2.32 s).
- So in both the clip was too flat, and the owner went to 13-14 st, past the actor. Test on more lines: widen flat played lines to about
  the actor's range before anything else.
- The owner hears 52 as mechanical: PSOLA moved syllables by up to 7.5 st. None of about 30 earlier takes comes near his curve (closest 2.8 st
  mean distance, all flat at "cie"; `bench/near_curve.py`). Trying: voice changer over his clip (`learn/hand`), X-Voice with his clip
  as the sample (`learn/handx`, `bench/hand_again.py`).

- Voice changer over his clip (Chatterbox VC, laptop CPU, 4 versions): his melody stays (median distance 0.3-0.7 st, shape correlation 0.97), voice
  likeness 0.43 -> 0.47-0.53, pitch jumps 1.3/s -> 0-0.6/s. The low "dą" comes back up by 1.3-3 st. Not yet heard by the owner (`listen/odswiezone`).
- 18:31 owner: hears the mechanical sound in both voice-changed versions too, suspects the stretching. 18:38, after four more versions (melody only,
  lengths only, vowels only; `bench/stretch_ab.py`): his ear is tired, all sound fine now, though the editor version sounded bad before.
  No verdict: cause open, nothing changed in the editor. His own version goes into the scene; ask again with fresh ears, inside the scene.

## All 14 lines through the hand editor (2026-12-23 19:33, one listener)

Range = 5th-95th percentile of the melody, st. Left as they were: 6, 7, 10, 38, 42, 48 (range 6.7-13.1). Edited: 5, 20, 27, 32, 52, 54, 57, 59.

- **All 8 edited lines got a wider melody, and all ended wider than the actor's:** 5.0->8.3 (actor 7.4), 11.8->14.9 (13.0), 4.7->11.7 (7.3),
  8.7->13.7 (7.0), 3.1->14.7 (8.7), 7.9->16.2 (12.8), 14.9->18.4 (15.4), 10.4->15.9 (7.5). An editor invites changes, so part may be play.
- **He did not copy the actor's shape:** likeness (correlation) rose clearly only for 52 (0.19 -> 0.66), fell for 27, 54, 57, about the same for the rest.
- Price: "robot" in his notes on 5, 52, 54, 59. He calls the change to 32 unnecessary; 57 not final; 59 cannot be fixed by editing.
- 20: stretching turned "co" into "tso" -> longer syllables now get a longer vowel, consonants keep their length (up to x2.2 for the vowel).
- 42: sounds great, but the translation leaves out part of the original. To do: new text.
- Consequence to test: ask the voice model for a livelier delivery and choose the livelier of clean takes; bend only a little.

## Third build of the scene (19:45, `listen/cala`; previous one in `listen/cala-2`)

- Same voice (mean cosine between a character's clips over 1.2 s, higher = more constant), previous -> this: Johnny 0.58 -> 0.64, Barbra 0.43 -> 0.52.
  Likeness to the film's actors fell a little: 0.39 -> 0.34, 0.33 -> 0.28.
- `seams.py`: 44 -> 18 of 56 lines flagged; 6 of the 18 are Polish clips starting or stopping in sound (2, 6, 7, 8, 51, 57), one is a click in
  the radio line, the rest concern the muted English. Whisper follows the Polish throughout; no English found.
- Sentences start with the actor's. Owner's clips in it: 6, 20, 27, 52, 54, 57; for 52 and 54 his earlier, shorter approved versions, since the
  last ones run 1.8 and 1.1 s into the next line.
- X-Voice with his clip of 52 as the sample did not repeat the melody (best of 6: correlation 0.60; voice changer 0.97).

## Livelier takes instead of bending (2026-12-23 22:25, `bench/scene_live.py`)

Pilot: 6 speeches (10, 26, 33, 14, 31, 47), one new take per way, against the 16 third-build takes of the same speeches. Means. Range = 5th-95th
percentile of the melody, st; movement = mean pitch change between voiced frames, st/s (higher = livelier). Voice = cosine with the
character's average in the third build / in the film (higher = same voice).

| way | range | movement | voice, third build / film |
|---|---|---|---|
| third build | 12.7 | 33.4 | 0.78 / 0.32 |
| same sample, its melody stretched 1.5x around its median | 13.8 | 38.0 | 0.77 / 0.28 |
| weaker guidance (1.2 / 2.5 instead of 3 / 4) | 11.5 | 33.9 | 0.74 / 0.31 |
| a played film line as the sample | 12.2 | 39.0 | 0.52 / 0.27 |

Chosen: the stretched sample. The gain is small and rests on 6 clips. A played sample changes the voice, as the owner had heard before. Only the
voice *sample* is processed with PSOLA; the Polish clips are never bent.

Rule for the new build, fixed before its takes existed: 4 takes per speech, same sample per character throughout. Clean = no word below -3.5 in the
Whisper word score, end not cut (22 dB under the peak), sentences not run together, at most 0.15 s over the next speech, voice at most
0.05 less like the character than the third build's take, range at most 18 st. The widest range wins among clean takes and the third
build's own take. The owner's six clips (6, 20, 27, 52, 54, 57) and the radio line stay the same in both. Text differs only in 42.

## Which parts of a pitch curve matter? (2026-12-23 22:25, owner's question, `bench/consonant_pitch.py`)

He pointed at a dip on the "d" of line 54 that he cannot hear. It is in the signal (232 to about 178 Hz for 50 ms, two trackers and the
glottal periods agree), some 13 dB quieter than the vowels around it.

Do consonants sit lower in people? Measured: pitch in the middle of a single voiced consonant against a straight line between the two
vowels, inside words, negative = lower. People: 197 consonants, 9 nEMO speakers. Brackets: 95 % interval, consonants taken as independent.

| Consonant | People, semitones | Loudness, dB |
|---|---|---|
| w, z, ż... | -0.5 (-0.9 to -0.2), n=43 | -6 |
| b, d, g... | 0.0 (-0.5 to +0.2), n=46 | -6 |
| l, ł, j | 0.0 (-0.3 to +0.2), n=40 | 0 |
| m, n | 0.0 (-0.1 to +0.2), n=56 | 0 |
| r | +0.1, only 9 | -2 |

- Only w/z/ż are lower as a rule, and by half a semitone. A drop over 2 st happens in 5 to 9 % of cases (r: 0 of 9), so the 4.5 st one is unusual.
- What stops and fricatives share is being quiet. So importance is taken from loudness, not from a list of consonants.
- Our X-Voice takes (211 consonants, up to 6 takes a line): w/z/ż +0.5 st, n=12, m/n +0.3, n=43. Slightly higher than in people, but few
  lines, repeated texts and another speaking style, so only a hint. Not known whether it can be heard.
- Editor: thick red = loud, carries the melody; thin blue = over about 8 dB under the loudest moment within 0.15 s.

## What carries the acting: consonants, waves, height of the voice (2026-12-23 22:50)

Measured on people: 1226 nEMO clips, 24 sentences, 9 speakers, 6 acted emotions (`bench/melody_repr.py`, `bench/acting_cues.py`). Task: a clip
against two clips of another speaker saying the same sentence, one with the same emotion; how often is that one closer. 0.5 = guessing, higher =
better. Curves are centred on the clip's own median; for the last two rows each number is centred on the speaker. 12 test sentences for curves
(95 % over sentences), all 24 for single numbers.

| Description | Win rate |
|---|---|
| full curve, every moment equal | 0.558 (0.539-0.577) |
| vowels only | 0.560 |
| smoothed over a quarter syllable, by loudness | 0.562 |
| 9 cosine waves, by loudness (sentences of ~15 syllables) | 0.561 |
| 4 waves / 2 waves, by loudness | 0.543 / 0.537 |
| what consonants do off the vowel line, alone | 0.525 (0.516-0.535) |
| **height of the voice** (mean pitch against the speaker's average) | **0.657** (0.636-0.677) |
| tempo / pitch range | 0.545 / 0.560 |

- Consonants can be left out: vowels alone, or 9 waves, lose nothing. Weighting by loudness changes nothing measurable (+0.003, -0.001 to +0.009).
  Lowering consonants on purpose has no support.
- Too smooth is worse: 2-4 waves lose 0.015-0.022. About 0.6 wave per syllable is enough.
- The course of the melody tells little about the emotion across speakers. How high the voice sits tells more. Acted studio emotions, not film.

Our scene (`bench/line_height.py`, 46 speeches of the third build, height against the character's own median): correlation with the actor 0.26
(-0.02 to 0.52), spread 4.1 st in the actors, 2.3 st in ours, mean difference 3.1 st. Lines 55, 56, 58, 59, 60 (the end of the scene): actor +4.6
to +7.4 st, ours -1.9 to +0.3. Johnny's median: actor 143 Hz, ours 113 Hz. Cause [likely, not tested]: one calm sample per character.
Values over +10 (1, 50) may be tracker errors.

The 14 lines as gestures (`bench/gestures.py`, 0.6 wave per syllable; rule set before looking: good shape = correlation >= 0.5 with the actor,
small = under 0.75 of his range):
- good shape: 42, 48, 57; good but small: 10, 20, 27, 54; other shape: 5, 6, 32, 38, 59; other and small: 7, 52. 5, 7, 52 are near the limit (0.41-0.42), 20 too (0.51).
- It does not predict what the owner corrects. Left alone: 3 of 7 with a good shape, 3 of 7 with another shape. "Good as it is" went to 6, whose
  shape is not the actor's. So copying the gesture is not a goal in itself.
- Three-wave fits (57, 59) are unreliable; the fit of his edit of 59 runs away (47 st) over a hole.

## Livelier sample plus height: pilot and rule (2026-12-23 22:48, written before any of its takes existed; `bench/scene_live.py pilot2`)

The full generation of the new scene was stopped at 6 of 168 clips (kept in `learn/live/vc-out`). First a pilot, on 2026-12-24 after 08:00:

- Six speeches: 55, 56, 58, 59 (actor 5.2 to 8.5 st above his or her median with the corrected pitch ceiling) and two calm ones as a control, 10 and 38 (actor 3.5 and 4.6 st below).
- Two ways, 2 takes each with the same seeds, 24 clips: the stretched sample, and the same sample also moved by the actor's height for that speech.
  PSOLA touches the sample only. The move is at most 5 st either way; heights over 10 st (speeches 1 and 50) count as tracking errors and give no move.
- Height = median pitch of a clip against the character's median in the third build, as in `bench/line_height.py`.
- Accepted only if all hold: on the four high speeches the moved sample gives a mean height at least 2 st above the stretched one, and nearer the goal
  (the capped actor's height); voice likeness to the character's third-build average drops by at most 0.05 on average over the six speeches, and by at most
  0.15 on any one; at most one more take with a word below -3.5.
- If it passes, the new version is one combined method, "livelier sample + height". The blind comparison of scenes will not tell the two apart.
  If it fails, the stretched sample alone is used, as planned. The rule for picking takes stays as written above.

## Is it instability, and stress on chosen words? (2026-12-23 23:00, owner's two hypotheses; `bench/instability.py`, `bench/emphasis.py`)

He doubts height as a measure and would call lack of stability the emotional thing. Same nEMO clips. Table: how often the emotional clip has MORE of
the property than the neutral one, same speaker and sentence, 182 to 209 pairs per emotion; 0.5 = no difference.

| | anger | fear | joy | sadness | surprise |
|---|---|---|---|---|---|
| height | 0.88 | 0.95 | 0.90 | 0.33 | 0.93 |
| instability of melody (range, jumps between syllables, wobble) | 0.42 | 0.39 | 0.67 | 0.60 | 0.83 |

- He is right for surprise and joy. Fear and anger are higher but, if anything, more even. Same emotion across speakers (0.5 = guessing): height 0.663,
  melody instability 0.566, both 0.674 (intervals overlap, so no proven gain).
- "Żywiej" widens the melody and leaves the height alone, so it can suit surprise and joy, not fear and anger [inference, not listened to].
- Stress on words, pauses, tempo of single words: 0.50 to 0.54, close to guessing. This does NOT refute him: nEMO sentences are single, without
  context, so there is no reason to stress a chosen word. That marks meaning, and needs film material.
- Film against ours, 14 lines (`bench/look_page.py`, stress = length per letter + loudness + pitch within the line): the measure is new and unchecked
  by ear. Page: `listen/emocje/index.html` (local, holds nEMO clips).

## The owner listens to the page (2026-12-23 23:14, one listener, own words shortened)

- **nEMO**: staged readings, a kind of recitation; even "neutral" is not neutral. He doubts conclusions from it. Taken as: the nEMO tables above
  describe recitation and are at most a source of hypotheses. Film decides.
- **The word stress measure is wrong.** It always names a winner, even where nothing is stressed. By ear:
  10 actor "she", "this" right; ours stresses nothing in particular, and the emotion would need "nie zniesie". 27 ours: "zmianę", "czasu" clearly, by
  melody, anger is heard; "godzinę" maybe slightly. 32 actor "gone" is sing-song of the language more than stress; ours slightly "nie ma"; the text
  suggests irritation but neither has much emotion. 38: irritation comes from large movement on words, and from cutting the phrase into
  "come on", "Barb", "church", which stresses each of them.
- **End of the scene**: 58 good emotion. 55 too little drama, too low on average. 56 ours is one steady slope once consonants are ignored, the
  actor goes up, down, up, down. 60 the actor has the top of a wave, ours is flat, no emotion.

Checked in numbers (`bench/slope_moves.py`; slope of the whole line, and the movement left after it is removed; actor / ours):
56 slope -3.1 / -13.6 st/s, movement 8.1 / 4.2 st. 60 movement 4.2 / 0.2 st, height +7.2 / 0.0. 55 height +5.6 / +1.4, movement 6.2 / 8.9.
58 height +6.1 / +1.1 and movement 6.0 / 3.7, yet he hears it as good: so neither number decides alone.
All 46 speeches: median slope -1.3 / -2.2 st/s, movement 7.5 / 6.4 st; ours moves less in 43 % of lines, so flatness is a fault of single lines, not of all.
An unnormalised version of word stress still disagrees with him (27: "godzinę" 12 st, "zmianę" 7, "czasu" 4). No automatic word-stress rule for now.
Stress should come from what the Polish sentence means ("nie zniesie"), not from the word that matches the actor's.

## Changes to the plan after the owner's listening (2026-12-23 late evening, before any pilot clip exists)

- 58 joins the clips that are the same in both scenes: 6, 20, 27, 52, 54, 57 (the owner's own) and 58 (the third build's). It stays in the height pilot as a measurement.
- 60 is added to the pilot with both samples (4 clips, 28 in all). For every pilot take, the slope and movement of `bench/slope_moves.py` are printed next to the
  actor's. Both are description only; the acceptance rule is unchanged and uses the same six speeches.
- ~~58 sits 5 st below the actor's height and still sounds good to the owner.~~ Wrong, found at 23:53: with the higher pitch ceiling our 58 sits at +5.6 st (actor +8.5), see
  `notes/dub-measure.md` 8.4. Still, a pass means only that the height can be reached without losing the voice or words. It
  does not show better acting; the blind comparison of the scenes decides that.

Curves redrawn for him (23:20, `bench/wave_page.py`, page `listen/fale/index.html`): consonants bridged, one smooth wave, the steady fall as a line, the
movement around it filled, usual height dashed. Short tracker slips are dropped here, which changes some numbers above: 56 actor slope -7.7 (was -3.1),
movement 6.1 (8.1); 60 actor movement 1.8 (4.2). Ours stays -13.8 and 0.1. So slopes of short lines depend on the cleaning; the direction holds.
Seen on the page: ours starts high and slides down in 55, 56, 58 and 10, where the actor stays level or rises (55, 10) or falls more slowly (56, 58).

Fault found by the owner (23:22): the wave of 56 began with the scene's own sound before the first word. `wave_page.py` now looks only while words are
spoken. Of the 16 curves only the actor's 56 changed: slope -10.5 st/s (ours -13.8), movement 6.9 (4.0). So the fall in 56 is NOT much steeper than the actor's; what is
missing is his rise on "you" and the height (+6.9 / -0.7). `line_height.py` and `slope_moves.py` still take the whole cut, noise included.

Second fault found by the owner (23:24): "they're" in 56 had no curve. My filter for tracker slips dropped every short piece over 6 st from its neighbours,
so it removed real jumps. Now only pieces 10.5 to 13.5 st away (about an octave) go. The two entries above are superseded: 56 actor slope -2.8, movement 8.0
(ours -13.8, 4.0): low "they're", up on "coming", down on "for", up on "you", as he described by ear. Also changed: 58 actor slope -10.9; 60 actor slope -9.9,
movement 3.4; 38 ours movement 12.1 (was 6.4): the peak on "spo-" had been lost. Vowels still without a curve: 9 of 173, now drawn pale, among them "she" in 10,
which he hears as stressed. Slope of a short line swings with every such choice; trust the drawing and the ear more than that number.

## Slope as a curve, and the actor's slope put into our clips (23:31-23:45, owner's idea)

`wave_page.py` now draws the slope as a gentle arc (2 to 4 cosine waves) and adds clips where only that arc is the actor's and our small movement stays
(at most 8 st of shift, PSOLA). Lines 52 and 54 added (owner: "They're coming to get you, Barbara" matters most to him); there phrase goes onto phrase and name onto
name, and a version with the actor's whole wave is added (at most 10 st). Nobody has listened yet; shifts of 5 to 10 st may sound robotic.
- 52, actor: arc -3, +5, -1 st: a slow climb to "you", then the name level. Ours after the owner's own edits already has it: -5, +7, +2.
  The difference left is time: spoken part 2.42 s (actor) against 4.01 s, name 0.75 against 1.65 s. 54: 1.82 against 3.37 s, name 0.57 against 1.26 s.
- 54 is a different melody in the actor: up on "coming", down to "Bar-", up again on "-bara".

Waves over 39 speeches (`wave_stats.py`): rises and falls of 2 st or more per second: actor 2.14, ours 1.70, difference -0.41 [-0.75, -0.08]. Without the 8 lines
the idea came from: -0.29 [-0.62, +0.02], so only a hint. Start higher than end by over 2 st: actor 49 % of lines, ours 64 %; mean difference +1.48 st [-0.33, +3.23], not proven.

## The owner's strokes (23:48-23:59): the melody as straight lines up and down

Owner: transplanting the actor's arc is the wrong direction, but the drawing may serve to RECOGNISE emotion. He drew red broken lines over 55 and 56, and heard more in 60
than the chart showed. `waves.strokes`: fewest corners that stay within 1 st of the wave; `stroke_stats`: bends per second (turns of at least 2 st), steepness (st per s).
- Fault found through 60: the tracker stopped at 500 Hz. "Johnny!" goes +7, +14, +2 st (about 570 Hz); the chart showed a dip. `track()` now takes a ceiling, `waves.py`
  uses 3 x the usual height. Older scripts still use 500 Hz: heights of her loudest lines above are too low. In nEMO 40 of 1226 clips go over 450 Hz.
- Second fault: each line had its own time scale, so short lines looked gentle. Now 250 px per second everywhere.
- Steepness, actor: 52 6 st/s (calm sing-song), 54 19, 56 25, 55 29, 58 35, 60 46. Ours: 55 11, 60 0 (he called both flat), 58 40 (he likes it), 56 22 but no bend
  (his "steady fall"). It agrees with what he said, but the measure was made FROM these lines, so this proves nothing yet.
- 39 speeches, bends per second: actor 1.88, ours 1.22 (medians), mean difference -0.56 [-0.97, -0.19]; without the 8 lines -0.54 [-0.94, -0.16], so it now holds there too (one
  of several measures tried; same scene). Steepness itself does not differ: -0.9 [-3.8, +1.9]. This replaces the 1.70 / 2.14 figures above (500 Hz ceiling).
- nEMO (`stroke_emotion.py`; share of pairs where the emotional reading is larger than the neutral one of the same speaker and sentence, 0.5 = no difference):
  steepness surprise .85, joy .69, sadness .56, fear .37, anger .36; bends .66, .59, .49, .39, .34. Height: .93, .90, .33, .95, .88. So strokes show surprise and joy; anger and fear are
  read FLATTER but higher there. Strokes and height have to be read together. nEMO is acted reading, see the owner's reservation above.

Correction (23:57): 58 no longer shows that height alone does not decide. With the 777 Hz ceiling our 58 is high too (agent: +5.6 st, not +0.1, peak about 525 Hz).
The owner's one liked line among the end lines is thus both high and steep. Same-words test: see `dub-measure.md`, section 8.

## Hills (23:55-00:05, owner): PRZEstań. ZAchoWUjesz się jak DZIECko.

- Owner on 55: "przestań" has a good hill, nothing after it has one, so the English emotion made of hills is missing. He would press on ZA, WU, DZIEC.
  `bench/hills.py` puts them there by hand (pitch hills of 3, 6, 6 st and 3 dB; a version 3 st higher; a stronger one 5, 9, 9 st and 5 dB). Page `listen/fale/gorki.html`. Not heard yet.
  Bends per second 1.1 -> 1.7 to 3.4 (actor 5.0), steepness 11 -> 23 to 31 st/s (actor 39).
- Our "u" in "zachowujesz" is 7 dB quieter than the "o" before it (-10 against -3 dB) and does not rise: the syllable he wants stressed is the weakest vowel of the line.
- Three faults of my filters, two found by him: a quiet vowel was treated like a consonant ("u"); the loud "she" in 10 (+9 to +5 st, the top of the line) was thrown out as an octave slip,
  now the line is a V, "she" down and up to "this", as he heard; a real loud fall of 7 to 10 st was folded up an octave. Fixed in `waves.py` and `track(jumps=True)`.
- After the fixes, 41 speeches, bends per second actor 2.36, ours 1.40, mean difference -0.80 [-1.26, -0.37]; without the 8 lines -0.55 [-0.97, -0.14].
  The direction held through four versions of the tracker. Steepness -2.7 [-5.9, +0.3], not proven. These replace the tables above; now 55 is 39 / 11, 60 47 / 19, 10 29 / 10.

## Height targets while words are spoken (2026-12-24 00:03, `scene_live.py heights2`, `bench/said.py`)

- All 46 speeches, words aligned, frames inside a word +-0.03 s, Barbra's ceiling 777 Hz: the sample's move changes by at most 0.5 st (23: -0.1 -> -0.6). **No line changes by
  over 2 st.** Line 56 +6.5 -> +6.1, line 59 +6.4 both ways; both stay at the cap. Usual heights: 259 and 143 Hz, unchanged.
- Why so little: the aligner stretches words until they meet, so the mask removes sound before and after the speech, not between its words. The median also resists a few
  wrong frames. Slope and movement are more easily upset; they will be measured this way in the pilot report.
- The full scene uses these targets (`learn/live/heights-words.json`). The two highest speeches over 10 st, 1 (+13.2) and 50 (+11.0), are still ignored.

## Hills heard by the owner (2026-12-24 00:07): "duża poprawa"

- First success of hand-made emphasis: hills on ZA, WU, DZIEC in 55 are a big improvement; the version 3 st higher is "a good lead", more dramatic and tearful.
  One fault: the last "-ko" stays too high, less natural than the hills; he drew it falling to about -2 st. (The actor's line ends in a stressed syllable, "child", ours does not.)
  Working rule: stressed syllables of the important words get a hill, the last unstressed syllable falls. One line, one listener so far.
- `hills.py` now also does 60 (his drawing: up and down, +5, +11, +4), 56 and 10 (hills chosen by me). Not heard yet. Ends are built from the smooth wave, so creaky slips do not get in.
- Blue line on his request: nearly straight, one per section, cut between words where that halves the error, only in stretches over 1.2 s ("Barbara" in 52 gets its own).
  Distance from it, 5th to 95th percentile: actor 55 8 st, ours 2; 58 7 / 11; see the page. Over 41 speeches it does not separate us from the actors for sure (interval of the
  mean difference includes 0); bends per second still do.

Second hearing (00:23): 55 both falls of "-ko" fine; 10 better with hills, cannot choose between the two strengths (default: the milder); 60 not steep enough; 56 the Polish melody
irritates although closer to the actor: he hears the original as very breathy, which hides its melody, and asks for higher peaks over an unmoved bottom.
Made, not heard: 60 with +6, +14, +1 (near the actor's +7, +14, +2) and +3, +15, -2; 56 with peaks +6/+10 and +8/+13, and two versions with whispered speech mixed in (`breathy`).
Voice against noise in 56: actor 8.0 dB, ours 8.1, so this measure does NOT show the actor as breathier; it may miss what he hears. Mixed-in breath brings ours to about 2.5 dB.

Third hearing (00:27): 60 the steep ones are good (default: +6, +14, +1, the less shifted). 56 mixed-in whisper sounds rough and slightly robotic: dropped. The clip itself is the
problem ("z pustego i Salomon nie naleje"): it was a take sped up to 0.74 s that only slides down. Other takes existed: `one/0056-one-0` calm, 0.97 s; `full/0056-mix-3` high (+5.8 st)
with 3 bends/s of its own; `full/0056-mix-2`. Hills put on all three (page `gorki.html`, not heard yet). Lesson for the recipe: choose the base take for shaping
(unhurried, bends of its own, not a plain slide), then put on the hills; do not rescue a bad take.

00:32, owner on 56: IDĄ should be the only hill, then falling; at most a small one on CIE. Done on all three takes with one contour each (st: i +8, ą +8.5, po +3, cie +1, end -4;
the second: po +2, cie +4). This differs from the actor's up-down-up-down: the hill follows the word that matters in the Polish sentence, not the actor's curve. Not heard yet.

00:33: he asks for a smaller fall in 56: ends at 0 and +2.5 st instead of -4, added on all three takes.

00:34: the smaller fall is good but lacks drama; stress on "i" of IDĄ and a few hills above the straight line. Made: line from about +6 to 0 st, hills "i" +11, (po +6.5), cie +6; dramatic
version +14, +7.5, +8.5; louder where the melody stands above the line. A fall gives the direction, hills give the drama. Not heard yet.

00:38, owner's verdict on 56: 56b and 56c with the three dramatic hills are equally "very good"; the earlier 56c with a smaller fall and a small hill on "cie" was already "almost perfect".
He begins to hear some distortion, perhaps from a tired ear. Default 56c dramatic (shift -4 to +7 st; 56b -8 to +7). So hills work on 4 lines of 4 (55, 10, 60, 56), one listener, by hand.
Chosen clips saved in `learn/owner/hills-20261224/` (55, 60, 56 b and c, 10 mild). To do with fresh ears: hear them inside the scene; check the distortion (try the voice
refresher, or a take that needs less shifting); then an automatic version: important words from the Polish sentence, hills on their stressed syllables, a gentle fall, last syllable down.

## What the picture means (2026-12-24 00:39-00:45, with the owner)

- Distance from the blue line (5th to 95th percentile, st), actor / ours disliked / ours liked: 55 8 / 2 / 10; 58 7 / - / 11; 60 5 / 3 and 5 / 7-10; 10 5 / 5 / 8-10; 56 8 / 4 / 8.
  Hypothesis found after the ratings, on 4 ordinary lines: ours must leave the line at least as far as the actor. To test blind on new lines: hills at 0.7, 1.0 and 1.3 of the actor's.
  Against it: old 56 had 8 and irritated (bad take); 56c "almost perfect" has 3; 52 works by its line alone (3).
- Place of the hills: the word with the same MEANING as the actor's (coming = idą, you = ciebie, acting, child), on its stressed Polish syllable, unless the Polish sentence prefers
  another (10: "this" -> "nie zniesie"). This restores the rule withdrawn at 23:14, with that exception.
- 54 and 56 are played unnaturally ON PURPOSE (Johnny teasing her): not to be used for setting the strength; mark lines as plain / emotional / put on.
- The owner's edits of 52 and 54 are a SKETCH: he overdid the distortion and stretched the words on purpose, so that the melody could be drawn and read. So their length (4.0 s against
  the actor's 2.4) and distortion are not his wish for the final clip. The blue line is often the melody itself, the hills are its notes, syllable by syllable.
  Known in the literature as a superposition: a slow phrase part plus fast accents (Fujisaki's model of pitch).

00:48, owner on the blue line: "she can't make" in 10 flows, so it is one formation, not two; 38 hides a third section ("huh?"); many curves in one line may itself mean instability.
Rule now: a new line only after punctuation, and only where the voice jumps 2 st or two lines halve the error. 10 has one nearly level line (as he drew), 38 has three, 52 keeps "Barbara" apart.
- This CHANGES the table above. Distance from the line, actor / ours disliked / ours liked: 55 7.7 / 2.1 / 7.3-7.6; 58 7.5 / - / 10.9; 60 5.5 / 2.7 and 4.7 / 7.7-10.6;
  10 10.2 / 4.6 / 8.0-10.4; (56 8.1 / 4.4 / 7.7). So "at least as far as the actor" becomes "about as far, from 0.8 up"; what he disliked stands at 0.3-0.85 of the actor's.
  60 at 0.85 was "not steep enough", so the border is not sharp.
- Sections as a sign of instability, 41 speeches: per second actor 1.08, ours 1.12, mean difference +0.04 [-0.12, +0.20]; no difference. They now follow the punctuation, so this measure can say little.

## Reading the text like a director: a hand-made score (2026-12-25, `bench/score_hand.py`, committed 82c626b before measuring)

Claude read text and situation only and wrote for 45 lines: mood, strength 1-3, English word the actor should stress, Polish hills, ending. The 10 lines studied with
the owner are left out. Checked against the actors' measured melody (`bench/score_check.py`; after the run only the lookup of "praying's" was fixed).

- **Strength works, moderately**: strength 1 / 2 / 3 in the text, actor's median distance from the blue line 4.1 / 6.5 / 8.1 st; rank correlation 0.33, p 0.026, 45 lines.
- **The word: weak.** My main word is among the actor's two highest words in 0.40 of 42 lines (0.26-0.55); last content word 0.33, chance 0.27. No proven gain over the last word.
  EXPLORATORY, made after seeing that (`score_check2.py`): my word is higher than an average other content word of the line in 0.64 (0.54-0.74), longer in 0.64, louder in 0.51; 0.5 = guessing.
  The actors often lift small words (I, you, up, and). The measure itself is unchecked by ear.
- Ending: where I wrote "falls", 0.68 of 40 really fall. The 5 "rises": 3 clearly rise, one is flat, one falls.
- Page `listen/scena-akcenty`: whole scene now / with my hills / the same heights on other words (control). In 11 of the 37 changed clips there is no other content word, so mine = control.
  Changes hit the 7 st cap in lines 3, 28, 39, 40, 50, 53: distortion possible there. Not heard by anyone yet.

## Emotionality, its strength, or single emotions? Shape, endings, pauses (owner's question, 2026-12-25; `bench/emotion_groups.py`)

nEMO again (acted single sentences, owner's reservation stands), 1226 clips, 9 speakers, tested on speakers not seen. Features centred on speaker and sentence, which
needs other recordings of the same speaker and sentence. A: emotional or neutral, AUC, 0.5 = guessing. B: which of 5 emotions, 0.20 = guessing. Higher = better; worst-best speaker.

| Features | A | B |
|---|---|---|
| height | 0.78 (0.52-0.91) | 0.37 |
| shape: strokes, range, slope, arc | 0.53 (0.30-0.65) | 0.38 |
| endings: pitch and loudness of the last 0.25 s | 0.51 (0.30-0.66) | 0.35 |
| pauses and tempo | 0.62 (0.47-0.92) | 0.33 |
| loudness movement | 0.50 | 0.23 |
| all but height | 0.65 | 0.47 (0.33-0.58) |
| all | 0.81 (0.62-0.89) | 0.53 (0.35-0.65) |

- Shape and endings hardly say WHETHER there is emotion, but help to say WHICH, because emotions pull them opposite ways: sadness ends relatively high and slow (end height above
  neutral in 0.68 of pairs, tempo 0.37), anger ends low and goes fast (0.34, 0.78), surprise is steep (0.85), fear is high (0.95) but not steep (0.38).
- Right guesses: sadness 78 %, anger 57, fear 56, surprise 47, joy 44. Joy and surprise are mixed up (25-32 %).
- Fewer silences in every emotion than in neutral (0.31-0.46): emotional readings are more joined up. Single sentences say nothing about pauses as acting between sentences.
- For film: read strength from the chart, name the emotion from text and situation, use the chart to check the name [proposal, not tested on film].
- **Owner, 2026-12-25 19:56: nEMO emotions are synthetic**, people straining to play a given emotion on a sentence that does not call for it; not necessarily our way.
  So the table above describes how people DEMONSTRATE an emotion. Rule: nothing from nEMO sets hills, endings, tempo or the check of an emotion's name in our clips; the "for film"
  proposal above is withdrawn until it holds on film speech in context. The hand score and hill heights in `scene_hand.py` do not use nEMO.

## The owner on the three scenes (2026-12-25 20:11, one listener)

- Often hears no difference; four minutes cannot be remembered, "too much of a blind test". From now on: short pieces, versions named openly, only where they differ.
- A (same heights on OTHER words) seemed less stiff at the beginning, with moments where emotion suffered. So at the start movement may matter more than place [one impression].
- C, "Przestań już": a nicely overdone cry that could really have happened. The line he liked in C, 6, is the same clip in all three.
- "Słucham?" does not ask. True: none of our takes rises, the actor does. My score treated yes/no and echo questions like statements. `bench/scene_ask.py`: stressed syllable
  low, last one jumps, and the rise must end on the last VOICED sound (on "-sz" it is lost). Lines 1, 12, 47; two sizes. Page `listen/fragmenty`. Not yet heard by him.

## Short named pieces, first round, and lines directed by his notes (2026-12-25 20:30, one listener; `bench/scene_directed.py`)

- Question at 7 and 11 st: "almost no difference". His idea: a stronger question needs more swings, not a higher end. Done so in 1 and 12.
- Line 3: one sudden accent in an otherwise even sentence is jarring; accents should be spread over the whole sentence. Cause of the jump here: a breath after the last vowel,
  read as 371 Hz, lifted the blue line by 17 st. `scene_hand.quiet_ends` now silences such tails for measuring. Also found in 4, 38, 39, 44, 48: EARLIER statistics on
  distance from the line in OUR clips (`wave_stats.py`) may contain the same error and were not run again.
- Line 0 is a pretentious claim: a lecturing tone, "poWINna", "pierWSZEgo", stronger and longer. Line 2: "No już Ósma" in one go, or "Nooo... już ósma" with a flat "no".
- Line 45 needs a pause at the colon. Line 50 mocking, almost asking: good. Line 51 high "Przestań": "really good", the most important one. Keep both.
- The part of A he meant is the talk about the wreath (14-18). There "kilka akcentów" = the words of A and of my score together.
- Page `listen/fragmenty` now holds these; not yet heard.

## Second round of short pieces, and lines written like notes (2026-12-25 21:07, one listener; `bench/scene_notes.py`)

- "A lot grates": too many defects, tones too high. Several accents helped line 3 ("rules"), "Słucham?" with more movement is fine, "wciąż pamiętamy" better than now.
- What he asked for instead of height: a short pause after "na to", "ja nie", before "a dziadek", after "smażył"; slower "minut", "godzin"; falling "wciąż pamiętamy"; a fall AFTER
  the stressed syllable. "Pauses alone can stress." Line 2 moved in steps, without a natural flow. Lines 16, 17: he suspects this goes beyond what the actors did; an exercise.
- Shriek in "wściekł" and "piekle": noise read as a voice of 470-575 Hz and then raised. Pitch range is now limited to the character (Johnny 294 Hz, Barbra 516 Hz).
  In 44 the chosen take has almost no voice in "wściekł"; replaced by take 0043-one-2 of the same speech.
- New way: the whole line written syllable by syllable as one line (`sma:2.5 żył:.5 /.2 pie:3.5*1.35 kle:-4`), peaks 2 to 5 st. The clip keeps its own fine movement.
  To make room, lines 15, 45, 47 start 0.2 to 0.55 s later. Not yet heard.

## Third round: height, fall, pause (2026-12-25 21:33, one listener)

- "powinna" by one means at a time: no stress ok, only up ok, only the fall on "-na" ok but hardly noticeable (4 st, maybe too small), **every version with a pause after the stressed word irritates**.
  His idea: slowing the FOLLOWING words may matter more. This narrows his earlier "pauses alone can stress": a pause belongs between clauses or sentences, not after a stressed word.
- New line 0 better stressed; 12 ok except a metallic voice (likely from moving the pitch; not checked).
- My cuts were misplaced: 44 the pause came after "a" (the clip runs "drzewa a" together), 17 after "i"; 2 kept a piece of silence. Cuts that matter are now given by hand in seconds (`/.3@1.48`, `/.27~.645`).
- He dictated melody for 44 and 45: more movement; high "chło", low "pcze", rising "bę", falling "dziesz", level "się smażył", rising "w pie", falling "kle".
- Limit of the method: "wściekł" has only ~0.15 s of voice, so a melody hardly fits; such words need a new take, not more shaping [inference].
- 21:41, the owner on line 0: a pause after "być" puts the stress ON "być", unnatural. So **a pause stresses the word before it**: never after a small word, never inside a group
  ("powinna być"). Liked: up, fall, then slower; but the slowing after "być" irritates a little. Now: slightly slower "być" only, no pause.
- 21:44: he asks for a break between "powinna" and "być", or a longer sound faded in the middle. Made: 12 dB and 35 dB fades, and a 0.09 s pause. Found on the way: slowing "być" also
  stretched the silence between "ć" and "p" (an unintended pause after "być", also in the versions of 21:42); it is now kept at 0.045 s (`stress_means.tighten`).
- 21:46: fading in the middle is too weak to stress "powinna"; a real pause of 0.09 s is heard.
- 21:48, his idea: words stick together ("powinna być" gives "nab"), so make "-na" longer and let it die away quickly. Made: "-na" 2.5 and 3.5 times longer, sinking by 45 dB
  before "b" (near silence for about 0.09 and 0.15 s), and one with "win" also longer and 4 dB louder. Not yet heard.
- 21:52: long, dying "-na" with a stronger "win" is his favourite; he wants more melody inside "powinna". Made: lower "po" and higher "win" with "-na" sliding 9 st; "win" rising to 8 st and "-na" sliding 12 st; a fall with a small turn up at the end (the turn is nearly inaudible: about 1 st, already fading). Not yet heard.

**Eighth round of "powinna" (2026-12-25, after 21:58).** Owner: "win rises" is good, but "nn" is hardly heard and "-na" is short. Cause, read from the
spectrum of the source clip: the aligner is about 0.05 s late in this word, so I had stretched the end of "a" and the closing of "b", while "nn" (0.98-1.055 s,
0.07 s long) stayed almost as it was. Now the times are given by hand (`stress_means.FIX`, `DUR`): "nn" and "a" about 0.19 s each. Variants: plain, a dip in
loudness in the middle of "nn" (10 dB set), a step down in melody inside "nn" (388 -> 311 Hz). Verdict: open.
Lesson for the automat: before stretching a single sound, check its borders in the spectrum; 0.05 s of alignment error is as long as the sound itself.

**Ninth round (2026-12-25 22:03).** Owner on the eighth: "long nn and longer -na" (no dip) is "almost super", but "-na" should go strongly down. So the dips
between the two n were not chosen. New variants keep the vowel at full strength for longer (65% instead of 45% of it), so the fall is heard, and go
310 -> 172 Hz (before), 327 -> 161 (faster), 328 -> 135 (deeper), 365 -> 121 (deepest). Verdict: open.

**Tenth round (2026-12-25 22:05).** Owner: let "-na" also get quieter while it falls, because the slowing there makes it stand out that a pause belongs there;
and a slightly weaker "win". Now "win" peaks at about 350 Hz instead of 388 and is about 3 dB quieter; "-na" loses about 11-13 dB over 0.12 s of its fall
(two variants), or about 18 dB (the third). Verdict: open.

**Eleventh round (2026-12-25 22:08).** Owner still hears the stretched "a" turn into "o". Cause in the spectrum of the source clip: from about 1.10 s the lips close
for "b" (F1 780 -> 560, F2 1870 -> 1500 Hz), and that part was stretched 2.6x too. Now the voice drops by 40 dB within about 0.03 s before it, and that part only
serves as silence (about 0.12 s until "być"). No silence is inserted. F1 stays at 760-800 Hz to the end of the audible "a". Verdict: open.
Lesson for the automat: stretch only the steady middle of a vowel, never its passage into the next consonant.

**Twelfth round (2026-12-25 22:24).** Owner on the eleventh: "'-na' breaks off suddenly" is fine (CHOSEN so far); now every syllable a bit slower. Variants: only
the three syllables of "powinna" (clip 3.11 -> 3.18 s), the whole line x1.12 (3.47 s), the whole line x1.25 (3.87 s). The scene leaves 3.3 s before the answer. Verdict: open.

**Thirteenth round (2026-12-25 22:26).** Owner: the slower "powinna" is the one (not the whole line), a bit slower still, and more melody inside "win".
Clip 3.18 -> 3.26 s (3.3 s of room). "win", loudness unchanged: rise 250 -> 364 Hz; rise 250 -> 409 Hz; up to 386 and down to about 305 Hz within the same syllable and "nn"
(before: nearly flat at 350). Verdict: open.

**Fourteenth round (2026-12-25 22:29).** Owner's other idea: instead of slowing "powinna", tiny pauses after "po" and after "win" (inside "nn"). Real silence of
30 / 60 / 100 ms at both borders, "po" at its own tempo, "i" and "nn" stretched less than before (1.3x, 2x), "-na" as chosen; melody of "win" the same
in all (250 -> 365 Hz). Clips 3.11 / 3.17 / 3.25 s. Verdict: open.

**Fifteenth round (2026-12-25 22:31).** Owner on the fourteenth: tiny silences after "po" and "win": "no, that is not it" (REJECTED). Instead: long consonants,
"wwww" and "nnnn". "w" (0.045 s in the source) stretched to about 0.11 / 0.18 / 0.24 s and 7 dB louder, "nn" (0.075 s) to about 0.19 / 0.25 / 0.31 s;
"o" and "i" at their own tempo, "-na" as chosen. Clips 3.14 / 3.25 / 3.37 s (3.3 s of room). Verdict: open.

**Sixteenth round (2026-12-25 22:33).** Owner on the fifteenth: making "w" LOUDER had an effect; a long "nnnn" interests them too; many combinations, and a slightly
longer "o". Grid of 9: "w" about 0.11 / 0.18 / 0.24 s x "nn" about 0.19 / 0.31 / 0.45 s, "w" +7 dB everywhere, "o" x1.45 (about +0.025 s). Clips 3.16-3.52 s
(3.3 s of room before the answer). Verdict: open.

**Seventeenth round (2026-12-25 22:36).** Owner on the grid: some are comical; "ww + nnnn" chosen (I took the label nearest to it, "ww + nnnnn", nn 0.31 s), with
"o" a bit lower and longer still. "o" 0.08 s at 240 Hz (reference) / 0.11 s at 222 / 0.15 s at 220 / 0.15 s at 203 Hz. Owner's summary: "we have almost learned to
stress 'powinna' in 'powinna być' although there is almost no pause between them". Verdict on the three: open.

What carried the stress of "powinna" in the end (one listener, one sentence): longer and louder CONSONANTS around the stressed vowel ("w", "nn") with the vowel
"i" at its own tempo; a rise inside the stressed syllable from below; a long "-na" with a deep fall that ends abruptly before the next consonant.
What did not: a pause after the wrong word, tiny silences between syllables, a fade in the middle, slowing the whole line.

**Eighteenth round (2026-12-25 22:39): line 0 GOLDEN.** Owner: "o" clearly lower, and the end of "lata" lower still = golden. The last "a" had a voice for only
0.04 s and then breath, which has no pitch, so lowering the notes alone was hardly audible: the voiced part is now 3x longer and the breath quieter. End of "lata"
before: 196 -> 187 Hz; golden: 178 -> 166 Hz; a still lower one kept for comparison: 161 -> 146 Hz. Golden clip: `learn/hand/gold/0000.wav`, put into the scene
mixes (`note`, `note2`); it ends just before the answer, nothing moved. Whether THIS ending is the one the owner meant: to be confirmed.

**The golden recipe on other lines (2026-12-25 23:05, `bench/scene_accent.py`).** Owner (22:49): use what we changed in "powinna" elsewhere, "Dziadek" would gain;
"Ja nie. Ja nawet" super, though "e" may be badly stretched; "i sześć godzin" fine; "no już" lacks a smooth passage from "o" to "j"; in the long "Nooo" a longer "u"
and a pause between "ż" and "ó". Done:
- 44, 45, 12: longer (and, where quiet, louder) consonants around the stressed vowel, that vowel at its own tempo and rising, lower syllable before it. Borders by eye.
- 15: "nie" was 1.6x longer as a whole; now "n" 2.4x and "e" 1.2x.
- 2: a pause cannot be edited into a passage, so X-Voice got "Nojuż ósma" as ONE word (owner's idea) and, for comparison, "No już" without the comma. In all 10 takes
  that were not "Nooojuż" the voice runs through from "o" to "u" (0% unvoiced between them). So removing the comma alone was enough for that; the glued spelling adds
  nothing measurable. Taken: `glued-1`, because it is the calmest (224-308 Hz on "no", most others go to 460-495 Hz).
Verdicts: open.

**Round 2 on the other lines (2026-12-25 23:09).** Verdicts on the first round: "w piekle": do not stretch the passage from "i" to "e" (BAD): stretch both sounds, or
none, or only "e" and let it die before "kle"; "nojuż" so-so; the long "Nooo" BAD, it came out as the English "no" ("noł"); sweets: "seem untouched" (the melody was
in fact nearly the same as before); "nie": too little fall on "e"; "powinna": "w" perhaps a bit quieter. Done:
- 45: three variants as the owner described. 12: "zo" 122 -> 97 Hz, "sta" up to 166, "s" 2.6x and +9 dB, "ł" 3x. 15: "nie" 142 -> 70 Hz (was 121 -> 90).
- 0: "w" +4 or +1 dB instead of +7; the golden clip itself is unchanged.
- 2, why "noł": in the new takes the "o" is short and already runs into "j" (F2 1400-1800 Hz; in the old take a steady 1150-1200), and stretching made that glide audible.
  Now the "no" of the old take is joined to "o->już" of a take with words before it ("Późno, no już ósma"), and only the steady "o" is stretched.
Same lesson for the third time ("a" -> "o" in "powinna", "i" -> "e" in "piekle", "o" -> "j" here): STRETCH ONLY THE STEADY MIDDLE OF A SOUND. Verdicts: open.

**Round 3 (2026-12-25 23:30).** Verdicts on round 2 (one listener): 45, long "e" dying before "kle" = IDEAL, "that is how one stresses"; "i" and "e" both longer = like
a Russian-speaking actor; nothing stretched = also fine, but no stress. 15 "beautiful". Both are now in `learn/hand/gold/`. 0: a quieter "w" (+4, +1 dB instead of +7) is
not heard as different; "maybe lower, too?". 2: both joined versions BAD, the first-round one better. 12: melody fine, "sta" may go higher, but it says "zostało".
- 12, why: "ł" 3x and its passage into "y" also stretched kept F2 at 870-1150 Hz for 0.1 s, and "y" was a 0.03 s glide, so the ear got "o". Now "ł" 1.7x, only the steady
  0.02 s of "y" 3x: F2 runs 1150-1600 Hz over 0.07 s. "sta" peak 188 Hz. Its fall into "ły" was a 50 Hz jump in 0.02 s; now it slides over 0.08 s.
- 0: "w" down to 182 Hz (golden 227 Hz at the same point), "i" reaches the same 361 Hz; the third version also 10 dB quieter on "w".
- 2: back to the first-round clip; a second one stretches only the steady "o" (0.022 s, 5x) with a dip of 2-3 st.
The rule about steady middles a fourth time; also: a short vowel next to a stretched consonant loses its identity. Verdicts: open.
- Speech-to-text (whisper small) on 12: round 2 "Zostało", round 3 "Zostały": it catches the same defect as the owner. On 2 it hears "No już uzma" in the first-round clip
  and "No i już uzma" with the longer "o", so the glide into "j" may still be too audible there, and "s" in "ósma" may sound voiced.

**Round 4 (2026-12-25 23:35).** Verdicts on round 3 (one listener): 0 with "w" lower AND much quieter = super, new golden (so the first gain of +7 dB on "w" was not needed
once the sound was long and low); 12 now says "zostały", accepted; 2: both fine, the first-round clip kept. 12 and 2 are in `learn/hand/gold/`.
44: the accents are there, but would be heard better if the stressed words were more "syllabled", with consonants longer and lower as in "powinna". Two strengths made
(`dziadek(k)`, stretches x1 and x1.5): syllable before the stress at 86-92 Hz, stressed peak 160-168 Hz, last syllable falling. Clips 3.33 / 3.57 s. Verdict: open.

**Round 5 on line 44 (2026-12-25 23:42).** Owner's direction: "a" down, "dzia" up, "dek" down, "się" down, "wściekł" far up, and a LONG PAUSE after an accent on the last
word of a sentence. A long "cz" starts to sound like "sz": do not stretch it (the vowel before it instead). "wyskoczyłem" may not need a stress at all; if it does, by
melody. Done: "dzia" up to 165 Hz, "się" 98 -> 83, "wściekł" 156 -> 201 Hz, then about 1.05 s of silence (below -32 dB) before "Pogroził mi" (44 starts 0.35 s earlier,
45 0.2 s later). Two versions, "wyskoczyłem" with and without the melody. Speech-to-text hears the right words in both. Verdict: open.
Candidate rule for the automat: an affricate is a closure plus a hiss, so longer hiss changes the sound; stretch voiced consonants, not "cz".

**Round 6 on line 44 (2026-12-25 23:45).** Owner on round 5: "comical with this stress, in a good sense"; the very end of "wściekł" should go down, "the way we end words
and sentences". Now "e" rises 159 -> 212 Hz over 0.09 s and falls to about 95 Hz over 0.1 s ("e" about 5x longer, only its steady part). Candidate rule: a stressed last
word goes up AND comes back down on the same vowel, then the pause; a rise alone sounds unfinished. Verdict: open.

**Round 7 on line 44 (2026-12-25 23:51).** Verdicts on round 6: the melodic stress on "wyskoczyłem" is GOOD now; "wściekł" is odd, "wścieEekł" instead of "wściEkł"; the fall
and the fading on the hardly voiced "kł" should be severe. Cause: "e" 5x longer, starting at 159 Hz and swelling, so the accent came in the middle of the vowel.
Now "e" starts at its top (about 223 Hz) and falls to 112 Hz, 2.6x or 1.5x in its steady part, and "kł" sinks by 5 to 28 dB. In the 1.5x version the fall is too fast for the
pitch tracker, so only its start (221 Hz) is measured. Candidate rule: on a last closed syllable the peak is at the START of the vowel and the rest of it is the fall. Verdict: open.

**Line 44 GOLDEN (2026-12-25 23:55).** Owner: the short "e" is "ideal". Saved in `learn/hand/gold/`, with 0, 2, 12, 15, 45. All six are in the scene `learn/hand/mix/acc`.

**The first automat trial (2026-12-26 00:05, `bench/auto_stress.py`).** Lines 28, 31, 37, 41: untouched by hand before. The words to stress were picked from the text; melody,
lengths and borders of sounds come from the rules alone. Compared with the plain model voice on `listen/fragmenty`. Speech-to-text hears the right words in all four.
What had to be fixed in the PROGRAM on the way (not in the clips): "ś" taken for a voiced sound and stretched ("siebie" became "się mnie"); a vowel looked for past the middle
of the way to the next one ("nie ma"). A rule was missing: with only voiceless consonants around ("kupę") nothing was lengthened, so the vowel itself is, up to 0.2 s.
Measured stressed peaks: "siebie" about 374 Hz (before 321), "kupę" 158 (105), "sam" 224 (155), "sensu" 158 (131). Verdicts: open.

**Automat, round 2 (2026-12-26 00:25).** Verdicts on round 1 (one listener): "siebie" nearly "siuebie", but the stress is heard; "kupę" VERY GOOD, "wydajemy" in the same clip
got rougher; "sam": maybe correct, "I would never stress that"; "sensu" BAD, "sensuuuu", a stylisation: wants it slower, by syllables, no slides, "sen" above "su", an ordinary
fall at the end of the word. Changes to the rules (no clip was corrected by hand):
- "wydajemy": the pitch marks of its "d" were read an octave up (227 Hz for 114), so half of each period was moved. A lower pitch ceiling (1.75x the clip's median) is tried
  when there are such slips and kept if it helps. Harmonicity of "da" in dB (higher = cleaner): model 8/14, round 1 2/7, now 10/14. A likely source of other rough spots.
- A climb inside the vowel only after a voiced consonant (the climb of "win" happens in "w"); after a voiceless one the vowel starts high at once ("sie", "ku").
- Before a comma the last syllable is not lengthened and has no arc: stressed syllable flat and high (155 Hz), last one falls 108 -> 85 Hz. The long last syllable was a means
  against words sticking together, which a pause does by itself.
- "b", "d", "g" only 1.3x between vowels: a long closure with voice is a nasal to the ear (speech-to-text: "siebie" -> "się mnie").
- 37 now stresses the question word "ile"; "sam" just falls. Verdicts: open.

**Automat, round 3 (2026-12-26 00:35).** Verdicts on round 2 (one listener): "sensu" better, but the rest of its sentence has no melody; stresses "even good", but there seem to
be short breaks after the stressed word (I read this as unwanted; to be confirmed); "ile RAzy" as a whole rather than "ile". Changes to the rules:
- Every clause starts high again, and smaller accents after a comma are 4.5 st (3.5 elsewhere, were 3): "nie" 152 Hz, "chodził" 158, "kościoła" 128 -> 70.
- After a stress inside a sentence the last syllable falls only to where the next word begins (it dived to -8 st) and is 1.4x longer, not 2.2x.
- Two words said as a group are both high, with no fall between them ("ile razy" 135 -> 165 Hz). Which words form a group is still decided by hand from the text.
Verdicts: open.
**Octave slips in the whole scene** (`bench/octave_slips.py`, model clips): 19 lines have at least 3 pitch marks more than 1.65x above their surroundings; most have 3-13, line 6
has 57 of 435 (it may be a real wide melody there, not checked). A candidate cause of rough spots in lines changed by hand earlier. Not repaired, no accepted clip touched.

**Automat, round 4 (2026-12-26 00:45).** Owner on round 3: "before" of 28 has a nice melody, it begins high as if "ty" were stressed too, and the automat lost it; in 41 the
melody was wanted only AFTER "sensu", "bo nie ma" should have none. One cause: the automat rewrote whole sentences. New rule: EVERYTHING BEFORE THE STRESS KEEPS ITS MELODY,
only the stress, the low syllable in front of it and what follows are written. Correction: "before" is not the plain model voice, as I had said, but the scene's clip with the melody
of earlier work; the automat takes the melody from it. 28 now begins 362-433 Hz (before 360-425; round 3 269), "bo nie ma" 103-116 Hz (before 104-116; round 3 up to 152).
Verdicts: open.

Verdict on round 4 (2026-12-26 00:31): "beautiful, a very good round" (said of the round as a whole, not line by line). Clips kept in `learn/hand/auto-round4/`.

## 2026-12-28, automat on ten more lines (chosen from the text alone)

Lines 4, 23, 26, 30, 33, 35, 39, 40, 50, 53. Owner's remarks so far cover three of them:
- "Modlić się trzeba w kościele": would stress differently, or not stress "kościele" at all; does not sound good. -> the automat now stresses "modlić".
- "Dawno cię nie widziałam": would not have stressed it either, but it sounds fine.
- "Jesteś okropny": "jhesteś okhropny"; the stress itself is right. The scene's clip already had it, the stress made it worse. Cause: a take that is half whisper (voice over noise 8.4 dB, median of voiced frames, higher is cleaner); the automat stretched the whispered "o" 2x and shifted "kro" by 13 st, its limit. -> another take (13.3 dB), shift now 7 to 8.5 st.

New rules: never stretch a vowel without voice; a pause right before the main word means the syllable before it is not touched; a replaced take must be made as loud as the old one (it was 11 dB louder and clipped the mix).
Lesson: the weak point is now the choice of the word, not how it is stressed. Two of ten choices were not what the owner would do.

## ProMoNet, first test

Public checkpoint (English, VCTK voices), one line (44), melody unchanged, two voices, `bench/promonet_try.py`. Whisper small hears our clip correctly; ProMoNet's as "za ziemię, a Johnny krzywdźciek" and "za dźwięk i dźwięk się wściekł": the start survives, "zza drzewa, a dziadek" does not. One line only.
Laptop CPU: 92-96 s of synthesis for 3.1 s of sound at low priority. Without adaptation it is no replacement for PSOLA. Not tested: adaptation on Polish clips of our two voices (needs a GPU; whether it repairs the consonants is unknown).

### Second pass, 21:50 (owner's remarks at 21:43)

- "okropny": stress right, but an English r ("as if with a bun in the mouth"); F3 minimum of that r 1825 Hz. 14 new takes (X-Voice), 7 with the usual English sample of her voice, 7 with a Polish line of hers as the sample. F3 minimum above 2200 Hz: 2 of 7 with the Polish sample, 0 of 7 with the English one, but the Polish one also gave 3 of 7 under 1750: more seeds matter as much as the sample. `bench/takes_r.py` measures it. Three takes are on the page; "kro" is still moved up by 12 to 13 st, so it may sound rough.
- "No co ty": almost level, should fall over the three words -> a flat clause (span under 3 st) before the main one now falls.
- "Z radiem wszystko w porządku": stress correct, but it then means "yes, it was me who fixed the radio" -> the strong stress is an answer to somebody; a neutral statement gets the topic high ("radiem") and a calm fall.
- "Trochę go wyczyści i jest jak nowy": wants an accent on "wyczyści" too.
- ProMoNet: both samples "hopeless, very like a robot"; stress survives, but it was copied from our finished clip, so it says nothing about ProMoNet choosing stress. Dropped.

### Third pass, 22:04 to 22:20

Owner: "przestań" had no stress at all, which made takes 1 and 2 dreadful; take 3 is lower but its melody holds together. Radio fine ("not pushy"), "trzy godziny" fine, "późno" fine, "nadal" correct but needless, "chodź" came too fast and bored, "tak" wants a stress, the "no" of "No, kwiaty" confirms where it should announce.
- Bug behind "przestań": keeping the clip's melody before the main word also wiped the accents of the sentences before it. Every short sentence or opening word needs a movement of its own (`SHORT`).
- A take which is low as a whole stays low: heights relative to the take, not to the character's usual voice (so far by hand, for line 53 only).
- An announcing "no" leads up to the next word (276, 297, 279 Hz; before 252 falling to 178).
- One-word sentence at the end ("Chodź."): 0.4 s of silence before it, high start, fall. The scene's take had almost no clean voice in it, so the word comes from another take.
- An accent that is correct but not needed is left out: "nadal" is back to the scene's clip.
- Not automatic: `SHORT`, `PAUSE`, `TOPIC`, `ALSO`, `FINE` are my decisions from the owner's remarks, line by line. To be chosen by meaning (kind of "no", order, answer or plain statement), probably by an LLM with the scene as context.
