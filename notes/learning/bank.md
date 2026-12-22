# nEMO syllable bank: method and quality (agent "bank", 2026-12-22)

Aggregate numbers only: nEMO is CC BY-NC-SA, so the per-utterance bank stays in
`~/.cache/lektor-bench/corpora/nEMO/bank.jsonl` (4481 lines, format v2) and never enters the repo.

## Method (language- and engine-agnostic parts marked)

1. **Syllables** (`bench/pl_syl.py`, the Polish adapter): written syllables, one per vowel nucleus. ch cz dz dź dż rz
   sz and consonant+i before a vowel are one unit. Onset maximisation: a consonant cluster opens the next syllable,
   except that a leading run of sonorants (r l ł m n ń j) stays in the closing syllable. Self-test: 35/35 words
   (`python3 bench/pl_syl.py`). Old `word_prosody.pl_syllables` split "ucho" as uc-ho, "człowiek" as człow-iek, and so on.
   Another language needs only a module with `VOWELS` and `pl_syllables_nuc(word)`, selected with `SYL=<module>`.
2. **Letter alignment** (generic): torchaudio MMS_FA (a multilingual CTC model on romanised letters; ROMAN maps
   language letters to a-z). It can run elsewhere (`bench/fa_spans.py` on the jmpc GPU, read back with `FA_CACHE`).
   On the 24 focus clips the cached GPU spans gave exactly the same bank lines as the laptop CPU run.
3. **CTC spikes into segments** (generic, the main fix over v1): CTC marks each letter with a 1-3 frame spike
   (20 ms frames), not a segment. Letter, syllable and word boundaries are the midpoints between spikes. A word's edge
   next to silence is grown into the audio while loudness stays above the utterance's speech threshold (noise floor +
   30% of the floor-to-speech range), by at most 0.35 s. v1 cut every word at its last spike, so word-final
   syllables were too short and the gaps between words too long.
4. **Pitch** (generic): `pitch_track.track`, the same tracker the melody sketches and the director LLM use. st is in
   semitones against the utterance's median and needs at least 3 voiced frames.
5. **Per-utterance fields**:
   - `type`: from final punctuation and the first word (a Polish wh-word list).
   - `clauses`: word indices followed by `, ; :` or a dash.
   - `pauses`: gaps over 0.15 s between words.
   - `rate` and `art_rate`: syllables/s, with and without pauses.
   - `score`: mean CTC letter probability.
   - `flags`: alignment warnings.

   The full format is in the `bench/pl_align.py` docstring.

## Quality (measured on all 4481 nEMO clips unless stated)

| what | value | against what / how to read |
|---|---|---|
| clips in the bank | 4481 / 4481 (100%) | none failed or were skipped |
| clips with mean letter probability < 0.5 | 1.4% | higher score = surer alignment; median score 0.956 (5-95%: 0.70-0.99) |
| clips with `low_score` (< 0.3) | 0.4% | drop these |
| vowel nuclei that are >= 50% voiced (random 300 clips, 3781 nuclei) | 96% (mean voiced share 0.92) | control: the same spans shifted +0.12 s give 72% (0.68); higher = better alignment |
| syllable's loudest frame on its nucleus ±30 ms (same 300 clips) | 86% | higher = better; chance would be roughly the nucleus share of the syllable (~40%, est.) |
| syllable duration (56,227 syllables with a vowel) | median 0.152 s; 5-95%: 0.081-0.292 s | syllables < 40 ms: 0.1%, > 0.5 s: 0.1% (both low = no collapsed or stretched alignments) |
| nucleus (vowel) duration | median 0.060 s; 5-95%: 0.040-0.101 s | 20 ms resolution (the CTC frame) |
| word-final vs penultimate syllable | median 0.181 s vs 0.151 s | final lengthening; the utterance's last syllable: 0.233 s |
| voiced share per syllable | mean 0.79, median 0.85 | st missing in 1.1% of syllables |
| speech rate | median by emotion: anger 6.38, happiness 6.04, surprised 5.77, fear 5.74, neutral 5.60, sadness 5.32 syl/s | pauses barely change it (art_rate within 0.05) |
| pauses > 0.15 s | in 8.0% of clips; median pause 0.21 s | of 550 clips with a comma, 20% pause at the comma |
| pitch range within a clip (p95-p5 of syllable st), median | happiness 9.1, surprised 9.1, neutral 6.5, sadness 6.5, anger 6.1, fear 4.6 st | wider = livelier |
| last syllable's st, median | anger -4.5, surprised -3.8, happiness -3.7, neutral -2.3, fear -2.0, sadness -0.9 st | under the clip's median; all statements end falling, sadness least |
| sentence type | 100% statement | nEMO has no questions or exclamations; question melody needs another corpus |

Flags (share of clips):

- `pitch_outlier` 11.9%: 827 syllables (1.4% of all) beyond ±12 st. 52% are in the last word, and 19% are mostly
  unvoiced. Likely causes are creak at the line end and octave errors.
- `short_syl` 10.1%: almost all are the vowel-less prepositions "w" (421) and "z" (61), which is expected and harmless.
- `gap_in_syl` 6.8%: mostly stop closures.
- `low_score` 0.4%.

Counts per speaker × emotion: 90 per cell for 7 speakers, give or take one, as in the corpus. Speaker MK0 (F) has
no "surprised" clips in the corpus. Speaker MP0 (M) has only 17-49 clips per emotion except neutral (90).

Per speaker:

- Median alignment score is 0.87-0.98. The lowest are MP0 (0.87; 19% of clips < 0.7), EB0 (0.94; 13%) and MK0
  (0.91; 11%).
- `pitch_outlier` is most common in MK0 (29% of clips), KD0 (21%) and EB0 (17%), all female, and rare in the male
  speakers (1-11%).
- Low scores cluster in surprised (26 of 65 clips < 0.5) and fear (15).
- The lowest-scoring sentences are the shortest one and those with loanwords.

## Open problems

- Octave or creak errors on female voices at line ends. Patterns and teach should skip syllables with `voiced` < 0.5
  and treat |st| > 12 with suspicion, or the tracker needs a creak or octave check per speaker.
- Boundary precision is 20 ms (CTC frame), and syllable boundaries are spike midpoints, not acoustic landmarks. This
  is good enough for durations and levels but not for consonant-vowel timing inside a syllable.
- Loanwords are syllabified by letters (we-e-kend, 3 syllables), and prefixes are not detected (o-dzy-skać).
- One-letter prepositions (w, z) are their own syllable-less "syllables". The director merges them with the next
  word, so the bank's consumers should do the same.
- No questions or exclamations in nEMO, so `type` is always "statement" here. The question logic is untested on
  real data.
