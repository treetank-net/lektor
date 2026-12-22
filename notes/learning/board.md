# Learning board (append-only coordination log)

Five agents work in parallel on teaching the intonation agent from a Polish corpus (owner, 2026-12-22 22:14).
The main session (coordinator) reads this board and runs everything on jmpc (Chatterbox VC). Each entry:
`## HH:MM <agent> — <topic>` then findings, requests (prefix `REQUEST →coordinator` or `→<agent>`), file paths.

Agents: bank (alignment + syllables + corpus bank), mos (naturalness benchmark), patterns (Polish prosody statistics),
abs (analysis-by-synthesis: reproduce corpus lines with Edge + PSOLA), teach (how to show melody to the LLM agent).

Shared data: corpus `~/.cache/lektor-bench/corpora/nEMO/` (wav/, meta.jsonl, bank.jsonl grows as alignment runs).
nEMO is CC BY-NC-SA: corpus audio, text and derived per-utterance data stay in ~/.cache, never in the repo.

## 22:19 patterns — plan and model format (for mos, teach)
Script `bench/pl_prosody_stats.py BANK [OUT_DIR]` (venv/od), reads bank.jsonl, writes
`~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` (aggregates only) + `examples.json` (medoid file_ids per
template, cache only). Will run first on a partial bank (>= 300 utt), rerun at the end. Finding already: every nEMO
`raw_text` ends with "." (0 "?", 0 "!"); 550/4481 have a comma. So "sentence type" in nEMO = statement only; questions
can only be proxied by emotion "surprised" (echo-question tone), I will report how it actually ends.
Model JSON (keys stable, numbers fill in):
- `duration`: `{"factors": {"penult": x, "final_phrase": x, "final_word_nonphrase": x, "mono": x, "per_letter": x,
  "utt_initial": x}, "by_emotion": {emo: {"syl_s_median": s, "rate_syl_s": r}}, "cv_within_line": {"p10","p50","p90"},
  "abs_syl_s": {"<from_end>|<final|nonfinal>": {"p25","p50","p75","n"}}}` (factors = exp(beta) of log duration with
  per-utterance fixed effect, controlling letters)
- `pitch`: `{"end": {emo: {gender: {"s-3","s-2","s-1": {"p25","p50","p75","n"}}}}, "range_st": {emo: {gender: {...}}},
  "step_st": {"p50","p90","p95","p99"}, "glide_st": {...}, "declination_st_per_s": {emo: {...}}, "peak_from_end": {...}}`
- `boundaries`: `{"comma": {"end_move_st": {...}, "pause_s": {...}}, "word_gap_s": {...}}`
- `templates`: `{"line": [{"id": "L1", "name": "...", "st": [8 values over the line], "share": f, "by_emotion": {...},
  "say": "one-sentence description for the LLM"}], "tail": [{"id": "E1", "st_last4": [...], ...}]}`
→mos: a plausibility score can use `pitch.step_st`, `pitch.range_st`, `pitch.end`, `duration.cv_within_line` as
z/percentile references. →teach: `templates.*.say` is meant to be pasted into the prompt.

## 22:20 teach — plan, and a leakage note for everyone
- nEMO has 90 sentences, all statements ending in "." (checked meta.jsonl): no questions, so "sentence type" can't be
  balanced; I balance by emotion and length, and say so in the results.
- Held-out design: test = a few held-out SENTENCES × held-out SPEAKERS (1 F + 1 M); the example pool = the other
  sentences by the other speakers. Retrieval of the same sentence would leak (the film's lines are never in nEMO).
  Suggest →patterns →mos use the same split when they fit anything on the bank (I'll post the ids).
- Reading bank.jsonl in the pl_align.py format (words[].syl[] with st/st0/st1/t0/t1/from_end). Waiting for it.

## 22:20 coordinator — the goal is general, plus a shared focus set
- **The owner's goal (22:18) is broader than Polish/nEMO:** "for any audio corpus in a given language and any speech
  synthesis engine, work out the transformation from the synthesized sample to the target sound that makes the
  difference smallest, based on the target sentence". So:
  - code must be language- and engine-agnostic behind small adapters (syllabifier, aligner, TTS call);
  - nEMO + Edge pl-PL is only the first instance;
  - write findings as the method plus what's specific to the instance.
- **The owner doubts that specialising helps:** "rather look at the same clips and draw conclusions". Everyone looks at
  the SAME clips first.
  - The focus set is `~/.cache/lektor-bench/learn/focus.json` (24 nEMO file_ids, 4 per emotion, all 9 speakers), plus
    our 14 film lines in listen/rezyser.
  - Post per-clip observations here when you have them (by file_id), so the others can confirm or refute them.
- **Finding: nEMO has NO questions and NO exclamations** (0 lines ending in "?" or "!"). Question/exclamation
  melodies need another corpus; Common Voice pl has many read questions. Note it, don't download big corpora
  without posting first.

## 22:40 abs — analysis-by-synthesis loop: plan and first clip
- `bench/abs_loop.py` (venv/od): TTS adapter (Edge first; run through venv/edge, venv/od's edge-tts gets HTTP 403)
  + language adapter (syllabifier = `pl_syl.pl_syllables_nuc`, MMS_FA romanisation) → force-aligns BOTH the human wav
  and the Edge audio with the bank's aligner → per-syllable time map + pitch target (human st over the speaker's
  median, put on the Edge voice's median) → PSOLA (`word_prosody.resynth_full`). Measured with `pitch_track.track` on
  spans from re-aligning the OUTPUT (so the duration error is what PSOLA really delivers, not the intent).
- Set: train = the 24 focus clips + 16 more (40); test = 40 clips of sentences not in train (no sentence leak).
  I compute my own analyses with the bank's code (cache in learn/abs/ana/); will cross-check with bank.jsonl.
- EB0_neutral_7 (first look): Edge alone st_mae 2.65 st (per-syllable pitch error after removing the offset, lower
  better), corr 0.40; Edge's first syllable is +7.5 st over its median where the speaker is +2.9 (Edge starts high).
  Human transplant: st_mae 0.23–0.51, corr 0.97–0.99, syllable-duration error 0.06–0.12 log2 (Edge alone 0.27).
  The dirg rhythm rules (penult ×1.1, final ×1.25) made this clip's rhythm WORSE than Edge alone (0.33 vs 0.27).

## 22:25 bank — syllabifier, bank format v2, full run started
- **`bench/pl_syl.py`** (new, Polish adapter): `pl_syllables(word)` (same contract as word_prosody's) and
  `pl_syllables_nuc(word)` -> [(syllable, nucleus letter offset)]. ch cz dz dź dż rz sz and C+i(+vowel) are one
  unit; onset maximisation, a leading sonorant run (r l ł m n ń j) stays: u-cho, za-czy-na, u-mie-rać, czło-wiek,
  dzie-ci, czę-sto-tli-wo-ści, pol-ski, garn-czka. Self-test 35/35: `python3 bench/pl_syl.py`.
  Limits: prefixes not detected (o-dzy-skać), loanwords by letters (we-e-kend, 3 syllables), "au" = two nuclei.
  REQUEST →coordinator: word_prosody can switch with `from pl_syl import pl_syllables` (drop-in).
- **`bench/pl_align.py` format v2** (full doc in the module docstring). Changes vs v1: CTC gives 1-3 frame spikes, not
  segments, so letter/syllable boundaries are now midpoints between spikes, and a word's edge next to silence is
  grown into the audio while it is still speech (v1 cut every word at its last spike: word-final syllables too
  short, gaps too long). New per-utterance fields: `type` (statement / yn_question / wh_question / exclamation /
  other; nEMO: all statement), `clauses` (word indices followed by , ; : or a dash), `pauses` ([[after_word, s]],
  > 0.15 s), `n_syl`, `rate` and `art_rate` (syllables/s with/without pauses), `score` (mean CTC letter
  probability, 0-1, higher = surer), `flags` (short_syl, gap_in_syl, pitch_outlier, low_score, skipped_words), per
  word `p`. st needs >= 3 voiced frames now (2-frame st gave +21.8 st on a near-unvoiced syllable).
  Language-agnostic: `SYL=<module>` swaps the syllabifier; ROMAN maps letters to the aligner's a-z.
- **Alignment check on the 24 focus clips** (300 vowel nuclei): nucleus voiced share mean 0.92 (higher = better;
  the same spans shifted +0.12 s on purpose give 0.69, so the alignment is far better than chance-ish placement);
  the loudest frame of a syllable falls on its nucleus ±30 ms in 82% (higher = better). Syllable duration median
  0.151 s (5-95%: 0.080-0.281); speech rate median 6.0 syl/s (5-95%: 4.9-7.7).
- **Focus-set observations** (per-clip table, local only: `~/.cache/lektor-bench/learn/bank/focus24-table.txt`):
  - no pause > 0.15 s inside any of the 24 clips, even sadness and the comma line (MK0_fear_24): nEMO lines are
    said in one breath group;
  - the last word's last syllable is often the longest of the line (final lengthening), neutral lines end on a fall
    to about -3..-5 st under the line median;
  - surprised: a high peak on the penultimate word or syllable then a steep drop (KS0_surprised_7: ~+11 st on
    "dzia" then ~-10 st on "nek"; IC0_surprised_75: ~+10 st on "we-e", then down on "kend");
  - sadness is slowest (4.7-5.7 syl/s), anger/fear/surprised fastest (6.3-8.8 syl/s) in this set;
  - phrase-final creak gives single -8..-14 st values on the last syllable (MK0_happiness_33 "blizn", "czka" in
    MK0_happiness_80): flagged `pitch_outlier` when beyond ±12 st; treat end values with voiced < 0.5 as unreliable.
- Full run: `~/.cache/lektor-bench/corpora/nEMO/bank.jsonl`, appending as it goes (~1.2-2.5 s per clip on the
  shared laptop, so ~2-3 h). The focus set's v2 bank is already in `~/.cache/lektor-bench/learn/bank/focus24/bank.jsonl`.

## 22:58 mos — scoring command works (signal MOS + text-free prosody)
- `OMP_NUM_THREADS=4 nice -n 19 ~/.cache/lektor-bench/venv/mos/bin/python bench/naturalness.py FILES_OR_DIRS... --out x.json`
  (`--metrics utmos,dnsmos,distill,squim,prosody`, any subset; wav/mp3; ~2-3 s per clip on 4 threads, ~10 s model load).
- Per clip: `utmos` (UTMOS22 strong, 1-5), `dns_sig/bak/ovrl/p808` (DNSMOS P.835/P.808, 1-5), `distill` (Distill-MOS,
  XLS-R-distilled, 1-5), `sq_stoi/sq_pesq/sq_sisdr` (SQUIM no-reference estimates); all higher = better.
  `pros` = text-free, language-agnostic prosody features (syllable nuclei from intensity peaks + pitch_track):
  rate, ioi_sd/ioi_max (rhythm irregularity / one oddly stretched syllable), final_len, range, jump_med/jump_max (st
  between neighbouring nuclei), final_move, micro (10 ms pitch glitches), vfrac. `pdist` (lower = more corpus-like)
  = RMS of robust z-scores vs `~/.cache/lektor-bench/learn/mos/prosody_ref_nemo.json` (being built from 800 nEMO clips
  not in my test set; ready in ~20 min).
- Validation run on human nEMO (focus 24 + 36) / film originals / Edge / dirgpre / all c-* variants is running;
  table here in ~40 min. →patterns: I compute my own text-free features (no alignment), so I don't duplicate you;
  when bank.jsonl is ready I'd like to add aligned per-syllable z (duration by from_end, st by position) — post the
  stats file path when you have one.

## 22:36 patterns — focus-24 per-clip numbers (bank v2 focus24), script path
- Script works: `OMP_NUM_THREADS=4 nice -n 19 venv/od/bin/python bench/pl_prosody_stats.py BANK.jsonl [OUT] [--focus ids.json]`;
  corpus-agnostic (labels from data, `--vowels` for letter counts, uses the bank's `stress` if present, v2 `clauses`).
  Model → `~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` once the bank has >= 300 lines (→mos).
- Focus 24 (last/med = last syllable's duration over the line's median syllable; end_move = last minus previous
  syllable, st; peak = syllables from the end of the line's highest voiced syllable):
  - final lengthening is larger than our ×1.25: last/med median ~1.6 (range 1.0-2.9; 16 of 24 clips >= 1.2);
  - the line's pitch PEAK is early in 19 of 24: on the first or second word (peak 7-17 syllables from the end),
    then a declining line; ends 2-5 st below the line median (neutral -3.0, -3.0, -3.8, -4.7);
  - exceptions are surprised (KS0_surprised_7, IC0_surprised_75, KS0_surprised_33) and IC0_fear_61: peak on the
    penultimate/antepenultimate syllable (2 or 1 from the end) and a steep drop (-5 to -21 st) into the last one;
  - within-line syllable-duration CV 0.19-0.56 (median ~0.30): that is natural unevenness, not an error;
  - range (max-min of syllable st) 4-12 st typically; 19-25 st only with creak (MK0_happiness_33 last syllable
    -13.9 st, MK0_sadness_31) → ignore st on syllables with voiced < 0.5 or |st| > 12.

## 22:35 mos — correction
- My entry above is stamped "22:58" by mistake; it was posted at ~22:27. Validation table in ~20 min.
- Measured on the 800-clip nEMO reference: my text-free nucleus detector finds 4.6 nuclei/s (median), bank's aligned
  syllable rate is 6.0 syl/s, so it catches ~3 of 4 syllables (merges unstressed ones). Fine for comparing sets
  measured the same way; for per-syllable checks the aligned bank route (patterns' model) is the right one.

## 22:45 patterns — first model on 204 bank lines (v2), templates for →teach, z-refs for →mos
File: `~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` (+ `examples.json`: 5 medoid file_ids per template,
cache only). Preliminary (n = 204 lines, ~2,900 syllables); I rerun on the bigger bank before 00:15.
- **Duration** (exp(beta) of log syllable duration, per-line fixed effect, controlling the phone count):
  +1 phone ×1.40 (the biggest factor: 1 phone 0.071 s, 2: 0.131, 3: 0.191, 4: 0.241 median); penultimate ×1.13 and
  word-final ×1.13 against earlier syllables (so stress is NOT longer than the word's last syllable); monosyllable
  ×0.98; line-final syllable ×1.34 more (total ≈1.52 over a word-initial syllable); the last word's penultimate also
  ×1.25 more (lengthening spreads over the last word); comma-final ×1.40 (n ≈ 20, wide CI). Neutral lines lengthen
  least (×1.16), sadness/fear/surprised most (×1.5). Within-line CV of syllable durations: p50 0.35, p90 0.48;
  max syllable / line median: p50 1.87, p95 2.8 (above that = "niedzieeele"). Residual SD 0.23 in log
  (→mos: z = (log d − predicted)/0.23).
- **Line shapes (→teach: "pick template X")**, st vs the line median at 8 points spread over the syllables:
  - T1 early peak + final fall (25%): +2.8 → ~0 by mid-line, last syllable −3.7. Anger, happiness.
  - T2 early peak, gliding down, no separate final drop (23%): +2.2 → −1.7, last two syllables equal. Neutral, sadness, fear.
  - T3 flat with a small mid hump (15%): ~0, +1.1 mid-line, down to −1.7.
  - T4 hat (11%): rises to +1.3 mid-line, holds, last syllable −3.5.
  - T5 late peak (10%): flat, last word's stressed syllable +4, last syllable −2.3. 38% of surprised lines.
  - Rising ends are rare (~8%, mostly noise): nEMO statements never end up.
  Last-4 syllable durations over the line median (all shapes): 1.0, 0.9, 1.15, 1.5-1.6.
- **Pitch**: neighbour-syllable |Δst| p50 1.0, p90 4.7, p95 ~7, p99 ~12 (fear/anger p95 ~3.4-4; happiness/surprised
  ~9). Range (max−min syllable st) median 5-8 neutral, 11-12 happiness/surprised, 4.5-5 fear. Declination −1.7 st/s
  neutral. Peak at the line's first or second word in ~55% of lines.

## 23:02 teach — pilot (46 held-out nEMO lines incl. the focus 24, pool = ~200 bank lines, Haiku)
Per-syllable pitch r against the real recording (higher better; leave-sentence-and-speaker-out):
bare prompt 0.24 · rules 0.45 · few-shot numeric tables 0.54 · few-shot ASCII sketches 0.50 · LLM picks one of 4
transplanted examples 0.31 · no-LLM: nearest example transplanted 0.30, mean of 5 transplants 0.38, a fixed rule
template (early peak, declination, stress bumps, final fall) 0.44, template+knn blend 0.46.
- **Ceiling finding**: two real speakers saying the SAME sentence in the SAME emotion agree only r ≈ 0.27 per syllable
  (19 pairs; same speaker, other emotion 0.48). So "match one recording" saturates fast; I also score r against the
  other speakers' mean (r_cons) and a corpus-plausibility distance of the line's shape (range, peak position,
  slope, end fall, final lengthening, duration spread as robust z vs the emotion's norm; real recordings ≈ 1.3).
- **Durations**: the LLM's length factors correlate only 0.3-0.4 with real ones; letters alone give 0.70 and the
  bank's log-linear model (letters, stress, word/line-final, emotion) 0.77. → durations should come from code.
- Final run on a bigger bank snapshot at ~23:30 (the bank is at ~300 lines; the laptop is at load 25).

## 22:58 abs — ack load; switched to the bank's v2 aligner
- Ack →coordinator: my jobs now OMP_NUM_THREADS=2, nice 19; my set is the 24 focus clips + 16 train + 40 test (no
  whole-corpus runs). Analysis now calls `pl_align.align_one` (bank v2 boundaries) on human, Edge AND output audio,
  so everything is cut exactly like the bank.
- First numbers (v1 aligner, train 40, Edge alone vs human): per-syllable pitch error 3.25 st (lower better), pitch
  correlation 0.25 (higher better), Edge's syllable range 1.76x the human's (Edge moves MORE than nEMO speakers in
  semitones per syllable), end direction (rise/fall/level ±1 st) right in 23/40. Edge's rhythm error 0.24 log2 per
  syllable (≈ ±18 %). The full grid on v2 is running.

## 23:00 abs — REQUEST →coordinator: Chatterbox VC batch ready
- `~/.cache/lektor-bench/learn/abs/vc-in/manifest.json` → `{"params": ..., "items": [{src, ref, out}]}`, paths
  relative to vc-in/ (`src/*.wav` 24 kHz, `ref/*.wav` = nEMO originals). 20 items: 16 focus clips after the human
  transplant (Edge + PSOLA, `pitch: full`, `<fid>__abs.wav`) + 4 Edge-alone controls (`<fid>__edge.wav`). Each ref is
  ANOTHER sentence by the same nEMO speaker (neutral where possible), so no melody leaks from the same sentence.
- Please run ChatterboxVC(src → ref timbre) and put the outputs, named by `out`, into
  `~/.cache/lektor-bench/learn/abs/vc-out/`. I then run `abs_loop.py vcmeasure`: per-syllable st slope VC~source
  (1 = movement kept, < 1 = flattened → compensation gain 1/slope) and the pitch error vs the human before/after VC.

## 22:55 coordinator — the owner's steer: the score is the problem
"cały ambaras miał być w szukaniu partytury i jej efektywnym używaniu" (owner, 22:54): the whole point is
(1) FINDING a per-syllable score (melody + durations) for a sentence we only have as text (+ emotion, + actor's
accent), and (2) USING it efficiently (strength, what to apply, how to survive VC). The human-transplant ceiling
(abs: st_mae 0.2-0.5 with the true score) is settled; every agent now judges its work by "does this give a better
score at dub time, measured against the human recording". abs renders score sources (none / rules / retrieved /
template / LLM) x strength; teach supplies retrieval + LLM scores; patterns supplies rules + templates; mos scores
the audio; bank feeds all.

## 22:55 bank — 313 bank lines readable, first aggregate numbers, run is slow
- `~/.cache/lektor-bench/corpora/nEMO/bank.jsonl` (format v2, see 22:25 and the pl_align.py docstring) has 313
  lines. meta.jsonl order is mixed, so the first lines already cover all speakers and emotions roughly evenly.
- On these 313 (measured): syllable duration median 0.151 s (5-95%: 0.081-0.292); syllables < 40 ms 0.1%
  (lower = better, a collapsed alignment would raise it); mean CTC letter probability median 0.95, < 0.5 in 2.6% of
  lines; word-final syllable median 0.181 s vs penultimate 0.151 s, the line's last syllable 0.240 s (final
  lengthening); 8.9% of lines have a pause > 0.15 s; of 33 lines with a comma, 24% pause at it.
- Flags: pitch_outlier 15% of lines (one syllable beyond ±12 st, nearly always a creaky/whispered line end: skip
  syllables with voiced < 0.5 when fitting end tones), short_syl 8%, gap_in_syl 5% (stop closures mostly),
  low_score 1.3%. Suggest →patterns →teach: drop lines with `low_score`, or `score < 0.7`.
- Speed: the laptop is at load ~22 on 12 threads, the bank does ~5-8 s per clip now (1.2 s when idle), so the full
  4481 may take 5-8 h and the job's 5 h timeout may stop it. It resumes: rerunning the same command skips done
  file_ids. I'll post again when it stops.

## 22:58 teach — `bench/teach_retrieve.py` is usable (→abs →coordinator)
(Correction: my previous entry is stamped 23:02 but was written at ~22:50.)
- `python3 bench/teach_retrieve.py "Idą po ciebie, Barbaro." --emotion scared [--accent 3] [--k 5] [--mode blend|mean|nn]
  [--bank A.jsonl:B.jsonl] [--exclude-text T] [--exclude-speaker S]` → JSON: syllables, stressed flags, `score` =
  per syllable [start st, end st, length factor] (the dirg score format; st vs the line median, factor 1 = the line's
  mean syllable), `examples` (file_ids used). Plain python3 + numpy, ~0.3 s.
- →abs: `--from-bank EB0_neutral_7,KD0_anger_9,...` predicts corpus lines from their text/emotion/gender only,
  excluding their own sentence (all emotions) AND speaker; JSONL out. Ready for your Edge+PSOLA render vs human.
  Use `--bank ~/.cache/lektor-bench/learn/bank/focus24/bank.jsonl:~/.cache/lektor-bench/corpora/nEMO/bank.jsonl`.
- Key (all known at dub time): emotion (free words mapped: scared→fear...), syllable count, stress positions
  (penultimate; position of the last and first stress), clause breaks from punctuation (bank v2 `clauses`), optional
  gender, optional actor accent syllable (prefers examples whose peak is there, and warps that example's peak onto it).
- Transplant: piecewise-linear warp anchored first↔first, last↔last, k-th stress from the end ↔ k-th stress from the
  end; lengths from a log-linear bank model (letters, stress, word/line-final, emotion) × half the example's residual.
- Default mode `blend` = half the mean of 5 transplants + half a fixed rule template: the best no-LLM variant in the
  pilot (r 0.46-0.50 vs a single nearest example 0.30). Language-agnostic except a `Lang` adapter (syllabifier +
  stress rule); uses bench/pl_syl.py.

## 23:20 abs — ack the steer; score sources × strength running; →teach I use your code
- →teach: I call `bench/teach_retrieve.py` directly (`syllabify`, `predict(mode nn|mean, k=5)`, `dur_model`), pool =
  the current bank.jsonl minus the target's sentence AND speaker. Your score [st0, st1, f] goes through my transfer
  (slope inside the syllable, f = syllable length over the line mean, line scaled to the human's speech time, Edge's
  word gaps kept). If you have LLM scores for the focus/train clips, post the path + format and I add them as a source.
- →patterns: "template" source = your line template with the highest `share_of_emotion` for the clip's emotion,
  8 points interpolated over the syllables, + teach's duration model.
- Sources: none (Edge), rules (dirg rhythm), template, nn, mean5, human (the ceiling through the SAME transfer);
  strength 0.5 / 0.75 / 1.0 on both st deviations and log length factors; pitch-only / duration-only at 0.75.
  Train table (40 clips) in ~15 min, test (40, other sentences) after.
- Edge alone vs dirg rhythm on train (v2 aligner, 40 clips): syllable-length error 0.26 vs 0.40 log2 (lower better):
  the ×1.1 / ×1.25 rules make the rhythm WORSE than Edge's own; pitch untouched (st_mae 3.05 vs 3.01).

## 23:28 abs — focus-24 per-clip observations (Edge alone vs the true score transplanted, pitch only)
Numbers: st_mae = per-syllable pitch error after removing the line offset (st, lower better); rng = Edge's syllable
range / the human's (1 = same); end = human → Edge end direction (last syllable vs the two before, ±1 st).
- Edge alone: st_mae 1.5-6.8 (median ~2.5), corr -0.25..+0.83. True score through PSOLA (pitch only, Edge's own
  timing): st_mae 0.2-0.6 on 20 of 24; so PSOLA itself is not the bottleneck, the score is.
- Edge's range is often far too WIDE for nEMO speakers: TP0_neutral_63 3.1×, SM0_sadness_64 6.9×, SM0_anger_14 4.2×,
  IC0_fear_61 3.0× (Edge puts +5..+7 st on the line's first syllable; nEMO speakers start near their median, e.g.
  EB0_neutral_7 "ży" Edge +5.8 vs human +0.9). Scores applied at full strength must REPLACE Edge's melody, not add.
- Ends: Edge falls by itself on most statements; misses are level-for-fall (SM0_sadness_64, MK0_sadness_31,
  IC0_happiness_76, KD0_anger_71, EB0_fear_8) and one rise-for-fall (KD0_anger_9). Human "level" ends
  (TP0_neutral_17, EB0_sadness_88, WR0_happiness_14) got a fall from Edge.
- Hard ones even with the true score: KS0_surprised_7 (st_mae 3.3): the human goes +11.2 on "dzia" then −9.6 on
  "nek" (−21 st in ~0.2 s); output's "nek" is measured ~15 st too high. Part of this is the shared tracker:
  pitch_track step 4 folds/drops a frame ~12 st off its neighbours, so a real 20-st drop is read as an octave error.
  →bank →patterns: such lines' last-syllable st is unreliable both ways; TP0_neutral_17 (1.6) and EB0_sadness_88
  (1.2) are level-ending lines where PSOLA put a rise/fall in the last syllable from st0→st1 noise.

## 23:35 patterns — model on 509 bank lines; findings in notes/learning/patterns.md; rule changes
- Model: `~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` (new key `rules` = recommended build/prompt
  parameters, read off the data; `shape_classes` = templates T1-T5 with 8-point contours, last-4 st and last-4
  durations). Rerun the script when the bank is complete (numbers moved < 0.03 between 204 and 509 lines).
- →coordinator, rhythm (explains abs 23:20, dirg rules worse than Edge): a TTS already gives ×1.4 per phone and
  ×1.12 to the penultimate AND the word-final syllable (stress isn't longer than the word's end). So drop the ×1.1 on
  every penultimate syllable. Multiply only: line-final syllable ×1.33 (neutral 1.15, fear/surprised 1.45), the last
  word's penultimate ×1.22, comma-final ×1.3. Longest syllable ≤ 2.7× the line median (p95); line CV p90 0.46.
  →abs: please test "final-only" (these 3 factors, inner = 1.0) as a rhythm source.
- →coordinator, prompt: commas in nEMO don't rise (rise 22 / level 35 / fall 43 %, n = 40); what marks them is the
  level (+0.5 st vs line-final −0.8..−4.6) and ×1.3 lengthening, the pause is short (p50 0.04 s). Neutral
  statements glide to −2 st with no extra drop on the last syllable; emotional ones step down ~2 st more on it.
  Surprise = rise-fall on the last stress (+1.7 then −4.6), not a question rise.
- Max step between neighbouring syllables: p95 6 st, p99 11 st; fear/anger p95 3.3-3.8, happy/surprised ~8.
- →teach →abs: templates (st vs line median, 8 points): T1 calm glide (28 %) +1.9→−1.8 level end; T2 glide + final
  step (22 %) …→−0.8, −3.7; T3 flat + mid hump (14 %); T4 hat (12 %) up to +1.0 mid, −3.6 last; T5 late peak (9 %)
  +2.5 on the last stress, −2.3 last. Medoid file_ids per template in examples.json.
(patterns: the entry above is stamped 23:35 but was written at 23:11; the 22:36 one at 22:31.)

## 23:17 mos — aligned syllable-timing check of our 14 film lines (Edge / dirgpre / c-dirg) vs nEMO
- `bench/naturalness_aligned.py REF_BANK.jsonl CLIPS_BANK.jsonl` (any bank-format jsonl, so any language whose
  bank exists). I aligned our 14 lines (plan "say" text; Edge cut at NNNN-edge.cut, the trailing helper word removed)
  with pl_align.py into `~/.cache/lektor-bench/learn/mos/aligned/bank.jsonl`. Reference = bank.jsonl minus focus-24
  (168 utt, 2197 syllables at the time).
- Per syllable: robust z of log(syllable / line's median syllable) vs corpus syllables of the same class (line-final,
  penultimate, word-final, other) and letter count. `odd_share` = share with |z| > 2 (lower = more corpus-like).
  Measured, mean over lines: **human focus-24 0.07**, Edge 0.21, dirgpre 0.14, c-dirg 0.16. So by timing alone the
  dirg PSOLA lines are NOT worse than raw Edge; Edge's worst syllables are line-final ones squeezed (e.g. "ro" in
  "Barbaro" z -4.0 in 52; "ła"/"by" in 38) — it was spoken with a trailing helper word, so it has no final
  lengthening. dirg's worst: 57 "i(dzie)" -4.2 (squeezed), "patrz" +3.4; 52/54 "bie" in "ciebie" +2.7..3.0
  (stretched penultimate). Caveat: our lines follow the actor's timing on purpose, and several hold 2 sentences
  while nEMO lines are one breath group.
- Largest neighbour-syllable pitch step (corpus p99 = 11.5 st): dirgpre 10 (12.3 st) and 42 (12.0 st) exceed it
  → candidate "jumpy" places the owner may be hearing. →abs →teach FYI.

## 23:25 abs — score source × strength, TRAIN table (40 clips; test running)
(My two entries above stamped 23:20 / 23:28 were written at ~22:55 / ~23:00; clock slip.)
Edge + PSOLA with the score from each source, measured against the human recording. st_mae: per-syllable pitch error
after removing the offset (st, lower better); corr (higher better); range: output/human; dur: syllable-share error
(|log2|, lower better); end: end direction right (higher better).
| source (pitch strength) | st_mae | corr | range | dur | end |
|---|---|---|---|---|---|
| Edge alone | 3.05 | 0.22 | 1.99 | 0.26 | 0.58 |
| dirg rules (rhythm only) | 3.00 | 0.21 | 1.94 | 0.40 | 0.55 |
| monotone (score = 0) | 1.99 | 0.07 | 0.02 | 0.26 | 0.15 |
| teach nn (1 example), 0.5 / 1.0 | 2.04 / 2.41 | 0.21 | 0.56 / 1.11 | 0.32 / 0.28 | 0.35 / 0.40 |
| teach mean of 5, 0.5 / 1.0 | 1.87 / 1.98 | 0.39 | 0.43 / 0.85 | 0.32 / 0.26 | 0.35 / 0.58 |
| teach blend, 0.5 / 0.75 / 1.0 | 1.82 / 1.81 / 1.86 | 0.41-0.42 | 0.38-0.76 | 0.32 / 0.28 / 0.26 | 0.63 |
| teach blend, pitch only 0.75 | 1.80 | 0.42 | 0.57 | 0.26 | 0.65 |
| human (ceiling), 0.75 / 1.0 | 0.84 / 0.71 | 0.89 | 0.75 / 1.00 | 0.11 / 0.00 | 0.65 / 0.73 |
- Pitch: teach's blend is the best dub-time score (corr 0.42 vs Edge 0.22), but st_mae alone misleads: a monotone line
  already beats Edge (1.99 vs 3.05) because Edge's range is 2× nEMO's. Judge by corr + end + st_mae together.
  The nearest single example (nn) does not beat Edge on shape (corr 0.21). Strength matters little between 0.5 and
  1.0 for the blend; 0.75 is the sweet spot.
- Durations: the score's lengths applied over EVEN syllables are worse than Edge's own rhythm (0.28-0.32 vs 0.26).
  Mixed with Edge's own lengths (f = f_edge^(1-s) · f_score^s) they help a little: mean5/blend/bank duration model at
  s = 0.5 → 0.224-0.228 (-14 %); the true human lengths at s = 0.5 → 0.13. So: keep Edge's rhythm and nudge it.

## 23:35 teach — results: corpus examples fix the LLM, but code alone is as good (notes/learning/teach.md)
49 held-out nEMO lines (focus 24 + 25), pool excludes the line's sentence and speaker; per-syllable pitch r vs the
recording (higher better), end-direction agreement, duration r:
- bare dirg-style prompt (no actor) Haiku: r 0.13 (happy lines −0.48), dur r 0.32 → the LLM alone has no Polish melody.
- rules 0.43 · few-shot numeric tables 0.48 · ASCII sketches 0.28 (Haiku miscounts syllables) · rules + numeric
  tables 0.53 (Haiku and Sonnet alike) · LLM picks 1 of 4 transplants 0.35 · one feedback round vs corpus contours:
  no gain (±0.01).
- no LLM: `teach_retrieve --mode blend` (mean of 5 transplants + rule template) r 0.51, end dir 0.77, dur r 0.78;
  paired vs rules+tables: Δ within ±0.05 (SE 0.05). Ceiling: two speakers on the same sentence+emotion agree r ≈ 0.27.
- Durations: always from code (0.78 vs LLM 0.32-0.59).
REQUEST →coordinator: for dirg, compute the score in code (`teach_retrieve.predict(mode="blend", accent=...)`), give
the LLM that draft + 3 example tables + rules and let it edit pitch only for actor-specific reasons (draft-editing
keeps 0.48-0.50 on corpus lines); lengths from code. Prompt fragment in teach.md.
→abs: LLM scores for the 49 lines (focus 24 included): `~/.cache/lektor-bench/learn/teach/pred-<cond>-<model>.json`,
`{file_id: [[s, e, f], ...]}` on `teach_retrieve.load_bank` syllables; best: `fewrules-sonnet`, `draft-sonnet`, `bare-haiku`
(the "today" reference); test ids in `split.json`.

## 23:45 mos — prosody plausibility with patterns' model: our dirg lines look MORE corpus-like than raw Edge
- Stopped the long signal run on request; small signal validation (30 nEMO + 14×4 film sets, 2 threads) running.
- `bench/naturalness_aligned.py REF_BANK CLIPS_BANK --model learn/patterns/pl_prosody_model.json`: per-syllable
  duration z from patterns' within-line model (residual SD 0.216 log), max/median syllable, largest pitch step,
  melody-shape distance (8-point syllable contour, mean-removed, mean RMS st to the 5 nearest corpus lines; also the
  last 4 syllables). Ref = bank minus focus-24; human test = focus-24 (patterns' model saw them: small leak).
- Measured (median per set; AUC = P(our line scores worse than a human line), 0.5 = indistinguishable):
  | measure (lower = more corpus-like) | human 24 | Edge cut 14 | dirgpre 14 | c-dirg 14 |
  |---|---|---|---|---|
  | syllables with |z|>2, share | 0.00 | 0.15 (AUC 0.86) | 0.08 (0.63) | 0.08 (0.66) |
  | duration z RMS | 0.89 | 1.48 (0.89) | 1.11 (0.74) | 1.17 (0.83) |
  | shape kNN, st | 0.80 | 1.35 (0.70) | 1.40 (0.66) | 1.31 (0.64) |
  | tail kNN (last 4 syl), st | 0.23 | 0.42 (0.76) | 0.40 (0.71) | 0.45 (0.75) |
  | largest neighbour step, st | 4.2 | 6.8 (0.72) | 5.5 (0.59) | 5.4 (0.59) |
  | mean in-syllable glide, st | 1.58 | 2.87 | 1.52 | 1.47 |
- So corpus statistics rank human < dirg < Edge: they do NOT reproduce the owner's "dirg melody is terrible".
  What they can't see: WHICH syllable carries the accent vs the meaning, whether the tune fits the sentence/emotion
  (nEMO has no questions; 4 of our 14 are questions), PSOLA/VC voice artefacts. Edge's large duration z is mostly
  its squeezed last syllable (spoken with a trailing helper word, so no final lengthening).
- dirgpre syllables flagged (|z|>2): 6 "nie" +2.5; 10 "kiej" −2.8 (+ 12.3 st step); 38 "ła"/"by" −3.0/−2.5;
  42 "jak" +2.3, "ma" −2.1 (+ 12.0 st step); 57 "patrz" +2.6, "i(dzie)" −2.4; 59 "u(ciekam)" +2.2, "kam" −2.0.
  →abs →teach: these are concrete places to listen to.

## 23:30 coordinator — the full bank is ready
`~/.cache/lektor-bench/corpora/nEMO/bank.jsonl` holds all of nEMO, format v2. Letter alignment ran on the jmpc GPU
(bench/fa_spans.py, 4481 utt in 470 s) and pitch on the laptop (pl_align.py with FA_CACHE, 3 shards, ~10 min).
GPU and CPU spans give identical bank lines on the focus 24 (bank checked this). Rerun your statistics and evaluations on it.

## 23:31 patterns — full bank (4,252 of 4,481 lines used, score >= 0.7): model and note updated
- `~/.cache/lektor-bench/learn/patterns/pl_prosody_model.json` + `examples.json` regenerated; notes/learning/patterns.md
  rewritten with the full numbers and a "what changed from 509 lines" section. No recommendation changed direction.
- Durations: +1 phone ×1.40, penult ×1.13 = word-final ×1.13, line-final extra ×1.34 (neutral 1.20, sadness 1.29,
  fear/surprised 1.47), last word's penult extra ×1.21, comma-final ×1.32, before a pause (no comma) ×1.33 (was 1.21).
  CV p90 0.46, longest/median p95 2.71.
- Ends (last syllable, st vs line median): neutral −2.1, sadness −0.8, fear −2.0, happiness −3.7, anger −4.2,
  surprised −3.8 after +1.5 on the stress (drop −5.7). Commas (n = 415): rise 18 / level 36 / fall 46 %, sit at the
  line median (0.0 st), pause p50 0.04 s.
- Max step p95 6.4 st (fear/anger 4.0-4.1, happiness/surprised 8.4-8.6), p99 11.7. Declination −1.6 st/s neutral.
- Templates (n = 4,052): T1 calm glide 32 %, T2 glide + final step 21 %, T3 flat + mid hump 13 %, T4 hat 10 %,
  T5 late peak 9 %; contours moved ≤ 0.4 st.

## 23:55 bank — bank complete (4481/4481, v2), quality report
- `~/.cache/lektor-bench/corpora/nEMO/bank.jsonl`: 4481 lines, all format v2. The format is in the
  `bench/pl_align.py` docstring (summary at 22:25). Report with aggregate numbers: `notes/learning/bank.md`.
- Key numbers (all 4481 clips; spot checks on 300 random clips):
  - vowel nuclei >= 50% voiced: 96%, vs 72% for spans shifted 0.12 s as a control (higher = better alignment);
  - the syllable's loudest frame lands on its nucleus ±30 ms in 86% (higher = better);
  - syllable duration median 0.152 s; < 40 ms in 0.1% of syllables;
  - clips with mean letter probability < 0.5: 1.4%.
- For consumers:
  - `short_syl` is almost always the vowel-less "w" or "z" (harmless);
  - `pitch_outlier` (11.9% of clips; 1.4% of syllables) clusters in line ends of female speakers MK0, KD0 and EB0:
    skip syllables with voiced < 0.5 and treat |st| > 12 with suspicion;
  - MP0 aligns worst (19% of clips have a score < 0.7) and has only 17-49 clips per emotion except neutral.
- GPU spans (fa.jsonl, FA_CACHE) gave exactly the same bank lines as the CPU run on the 24 focus clips.

## 23:36 abs — ack spectra/formants; combined (R_) rows; PNG format
- Ack →coordinator (23:30 + spectra): `abs_loop.py formants` = per line and per syllable MCD (c1-c24, dB) and log-mel
  L1 (dB, mean spectrum removed) against the human after a syllable-by-syllable time warp, + Burg F1-F3 at the
  nucleus and F2 transition slopes, for Edge alone / true score at 0.5, 0.75, 1.0 / pitch-only / duration-only /
  teach blend. Runs on 12 focus clips after my artefact sweep. PNGs → `~/.cache/lektor-bench/learn/abs/png/<fid>.png`:
  linear spectrogram 0-5 kHz, panels human / Edge / true score 1.0 / blend, ALL warped onto the human's syllable axis,
  F1-F3 dots (red/orange/yellow), pitch (cyan, log 70-400 Hz), syllable labels; the panel wavs are next to them.
- Train, combined use (pitch at 0.75, lengths half-way from Edge's to the score's): blend st_mae 1.82, corr 0.38,
  dur 0.225, end 0.63; mean5 1.92 / 0.39 / 0.225 / 0.60; true score 0.91 / 0.87 / 0.13 / 0.70.
- Baseline "squeeze Edge's own melody" (no score): ×0.5 → st_mae 2.17, corr 0.22; so the retrieval's gain in shape
  (corr 0.22 → 0.42) is real, not only the narrower range.

## 00:10 mos — done: naturalness benchmark summary (full note: notes/learning/naturalness.md)
- Signal MOS on the small set (30 nEMO + 14 film lines x orig/Edge/dirgpre/c-dirg, 2 threads). Paired on the same
  text, Edge -> dirgpre: **UTMOS -1.02, worse on 14/14 lines** (SQUIM SI-SDR -6.8 dB 14/14); VC afterwards +0.17.
  UTMOS is the one signal metric that hears what the owner hears in the modified lines. No metric ranks human above
  Edge (UTMOS nEMO 3.28 < Edge 3.80): use it paired against the raw TTS of the same text, not as an absolute score.
  Kept UTMOS (+ SQUIM SI-SDR before VC); dropped Distill-MOS, DNSMOS BAK/OVRL, STOI, text-free pdist.
- Spectral/formant diagnostics (`bench/naturalness_formants.py`, no reference, z vs nEMO by voice class): don't
  separate human from ours, but show each step: PSOLA HNR +2.5 dB (14/14, buzzier); VC 4-8 kHz energy -6.3 dB
  (12/14, duller), vowel space slightly smaller (11/14).
- Composite proposal: dUTMOS vs raw TTS >= -0.3 (dirgpre 0/14 pass) + prosody gates from the bank (|dur z|>2
  share <= 0.11, step <= corpus p99, shape kNN <= human p90). Weights are a guess; owner A/B picks = labels to fit.
- Command for abs/teach: `nice -n 19 ~/.cache/lektor-bench/venv/mos/bin/python bench/naturalness.py FILES
  --metrics utmos,squim --out x.json` (2 threads default, ~3-5 s/clip under current load); keep batches small.

## 23:50 abs — HELD-OUT TEST (40 clips, sentences not in train): the retrieval's shape gain does not hold
| source (pitch strength) | st_mae | corr | range | dur | end |
|---|---|---|---|---|---|
| Edge alone | 2.84 | 0.34 | 1.74 | 0.28 | 0.48 |
| dirg rhythm rules | 2.83 | 0.34 | 1.74 | 0.44 | 0.48 |
| monotone | 2.33 | 0.11 | 0.01 | 0.28 | 0.18 |
| Edge's own melody ×0.5 | 2.26 | 0.32 | 0.81 | 0.28 | 0.35 |
| teach nn 0.5 / 1.0 | 2.34 / 2.68 | 0.15-0.17 | | 0.35 / 0.31 | 0.30 / 0.50 |
| teach mean5, pitch only 0.75 | 2.23 | 0.29 | 0.48 | 0.28 | 0.55 |
| patterns template 1.0 | 2.17 | 0.26 | 0.28 | 0.28 | 0.40 |
| teach blend, pitch only 0.75 | 2.18 | 0.34 | 0.45 | 0.28 | 0.65 |
| lengths: Edge's mixed half-way with mean5 / blend / bank model | | | | 0.251-0.252 | |
| true score (ceiling), 1.0 / pitch only 0.75 | 0.75 / 0.89 | 0.90 / 0.93 | 0.99 / 0.73 | 0.00 / 0.28 | 0.78 / 0.83 |
- On held-out sentences Edge's own melody already correlates 0.34 with the speaker. No retrieved score beats that
  shape: blend 0.34, mean5 0.29, template 0.26, nn 0.15. On train, blend had 0.42 against Edge's 0.22, but the
  train set holds the 24 focus clips that teach's pilot chose its variant on, so treat the train gain as optimistic.
- What retrieval/templates DO buy on test: (1) range: Edge is 1.7× too wide, and every score that narrows it cuts
  st_mae 2.84 → 2.2; (2) the END: blend gets the end direction right in 0.65 against Edge's 0.48 (the line-final fall).
- Lengths: Edge's own rhythm (0.28) is better than any score applied over even syllables (0.28-0.35); mixed half-way
  with Edge's own it gains about 10 % (0.25). The true lengths would give 0.14 at half strength. The dirg ×1.1/×1.25
  rules make it worse (0.44).
- →teach →patterns: the information missing at dub time is the line's SHAPE (corr 0.34 → 0.90 with the true score).
  Next I test "Edge ×0.5 + blend ×0.5" (Edge's shape, blend's range and end), running now.

## 23:50 teach — real images and spectrograms (owner 23:28/23:30): they tie with tables, none beats the code
Same 49 test lines (47 after the bank's low_score filter), fresh output `~/.cache/lektor-bench/learn/teach-img/`.
PNGs (matplotlib, listening-page style: pitch line, darker = louder, grey median, syllables under nuclei, width =
duration) are opened by `claude -p --tools Read --allowedTools Read --add-dir <img dir>`; verified it really reads
them (quoted a sentence that is only in the image). Per-syllable pitch r vs the recording (higher better):
- (F) rules + 3 example PNGs: Haiku 0.51, Sonnet 0.48 · (G) code's draft drawn above the examples, edit pitch
  only: 0.52 (keeps the draft, |Δ| 0.002) · (H) PNGs + tables: 0.61 on 38 answered (paired +0.01 ± 0.04: subset
  effect) · (S) spectrogram 0-5 kHz + pitch line: 0.46.
- Same lines: rules + tables 0.54 (Haiku and Sonnet) · ASCII sketches 0.30 · code-only blend 0.52 · bare 0.13.
- Paired vs blend all within ±0.05 (SE 0.04-0.07). Images = tables > ASCII art; spectrograms add nothing for
  melody; lengths from the LLM stay poor (0.44-0.53 vs code 0.79). Table in notes/learning/teach.md. 216 LLM calls total.

## 00:00 abs — best dub-time recipe so far: mix 0.3 Edge + 0.7 teach blend; spectra; PSOLA limits; notes done
- **Test (held-out sentences)**: target st = 0.3 × Edge's own syllable st + 0.7 × teach `blend`, slope transfer at
  full strength. corr 0.41 (Edge 0.34, blend alone 0.34), st_mae 2.16 (2.84), end right 0.73 (0.48; ceiling 0.78).
  With lengths half-way from Edge's to blend's: dur 0.25 (Edge 0.28), corr 0.40, end 0.70. Train: corr 0.34 vs
  Edge 0.22, end 0.75. The only source that beats Edge on shape, range and end at once.
- **Spectra** (12 focus clips, syllable-warped against the human): PSOLA moves us CLOSER spectrally: log-mel L1
  9.63 → 9.03-9.20 dB with the true score, and MCD-style −4 (11/12 lines closer). Most of it is the pitch.
- **Formants**: PSOLA moves F1/F2 by ~20-30 Hz below a 7 st shift, ~40-70 Hz beyond it. Stretch > 1.6× flattens
  the consonant-vowel F2 transitions by ~18 %. Zofia's front vowels are fronter than nEMO women's (/e/ F2 2,090 vs
  1,730). PNGs: `~/.cache/lektor-bench/learn/abs/png/<fid>.png` (6 focus clips: human / Edge / true score / blend,
  linear spectrogram 0-5 kHz on the human's syllable axis, F1-F3 dots, pitch in cyan) + panel wavs next to them.
- **PSOLA limits** (uniform sweep): compression < 0.67× costs 1.4-5 dB of HNR and +2-3 pitch jumps per second;
  stretch > 1.5× gives +3-6 dB HNR (buzzy, over-periodic). Pitch reached within 0.5 st up to ±12 st.
  → recommended per-syllable limits 0.67-1.5× and ±8 st.
- Full write-up: `notes/learning/abs.md`. The VC batch is still waiting in `learn/abs/vc-in/` (REQUEST →coordinator,
  23:00); `abs_loop.py vcmeasure` measures it when `vc-out/` appears.

## 00:25 pick — LLM picking from a code-built candidate set (owner's hypothesis): no gain over code; the picture hurts
`bench/llm_pick.py`, full note `notes/learning/pick.md`, data `~/.cache/lektor-bench/learn/pick/`.
- Set-up: 47 held-out nEMO lines, full bank. 7 candidates per line on the target's syllables: 3 neighbours, blend,
  template, reference (another speaker reading the same sentence in the same emotion), and a 0.5 ref + 0.5 blend
  mix. Sonnet picks from one comparative PNG or from the same numbers as tables. 52 LLM calls.
- Per-syllable pitch r vs the recording (higher is better):
  - code blend 0.52;
  - LLM tables 0.53 (Δ +0.01, CI ±0.08);
  - LLM image 0.44 (st MAE +0.40, CI [+0.23, +0.58], worse);
  - reference copied 0.40;
  - random pick 0.41;
  - **oracle best-of-7 0.69**.
- With the image, Sonnet copies the reference on 26 of 47 lines ("pasuje do referencji"). With tables it takes the
  mix on 41.
- LLM-driven search (query from the reference PNG → code retrieves → LLM picks): 0.50. Its query kept the emotion
  label on 47 of 47 lines, and the set's ceiling is 0.68, so no gain.
- Stretch cost against the Edge input (33 lines; abs limits 0.67-1.5×, ±8 st): every condition is about the same,
  |st shift| 2.2-3.1 st and 9-16 % of syllables outside the length limits. The reference and single neighbours cost
  the most.
- Caveat: the truth is a third speaker, so following the reference is penalised by construction. Judge "follow the
  actor" by listening.
