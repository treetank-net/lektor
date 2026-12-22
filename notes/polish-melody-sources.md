# Polish melody: sources, examples for the LLM, feedback loop

Research note, 2026-12-22. Every claim is marked **[pub]** (with a URL) or **[est]** (my estimate / proposal).
Nothing was downloaded; only web pages and three PDFs, read as text.

## Summary: next steps, in order (effort)

1. **Code the Polish rules first** (2 h): add the checked rules from section 1.3 to SCORE_PROMPT and to a checker.
   Yes/no question: low on the stressed penultimate syllable, then a rise on the final unstressed syllable, which is
   also the longest. Statement: falls on the last stressed syllable. Wh-question: peak on the focus word, ending
   low. Call: the vocative chant. The owner guessed that Polish uses a narrower range. Published data says the
   opposite for read speech (1.2), so do not compress the range "for Polish".
2. **Strip glitches from the actor's melody before the agent sees it** (2-3 h): remove cracks and yelps (jumps
   > ~6 st in < 80 ms, low HNR), and give energy as numbers (range, level, peak position, tempo) apart from the
   shape. This deals with "nachalnie" without any data.
3. **Deterministic check, at most 2 revision rounds** (half a day): render, re-track with `pitch_track.py`, and
   compute end tone, nucleus peak, range and per-syllable jumps in code. Call the LLM again only on failure, with
   a numbers-only diff. Cost (est.): about +0.3 LLM calls per line on average.
4. **Polish melody bank from nEMO** (1 day): track all 4,481 clips with our tracker plus `prosogram.py`. Store
   per-syllable levels with stress marks, labelled by emotion, sex and sentence type (from punctuation). nEMO has
   90 sentences, each said in 6 emotions by 9 speakers, so emotion is the only thing that varies.
5. **Retrieve 2-3 bank examples per line** (half a day): match on type, emotion and sex, syllable count ±3 and
   stress pattern. Give them as text rows in the same format as the score, as in-domain few-shot examples.
6. **"Polish-ness" score** (half a day): z-scores of end slope, range and peak position against the bank's
   distribution for (type, emotion). Use it to stop the loop and to flag lines for listening.
7. **Blend energy with the norm** (2-3 h): the director picks how far to follow the actor, from 0 (Polish norm)
   to 1 (follow the actor). Use about 0.7 for "adapt" lines and 0.3 for "own" lines.
8. Optional: add Common Voice PL questions (CC0) to the bank for neutral norms, and try an image of the melody
   sketch next to the text (an A/B test on about 14 lines; 2 h).
9. Licence: nEMO is CC BY-NC-SA. Keep the bank and anything derived from it out of the public repo; keep it in
   `~/.cache/lektor-bench/`.
10. Skip for now: PoInt, Spokes and the broadcast emotion databases. Each needs requests or has an unclear
    licence, and the gain over nEMO plus rules is small within a one-week project.

## 1. Sources of real Polish melody with labels

### 1.1 Corpora

| source | what / size | labels | licence | access | caveats |
|---|---|---|---|---|---|
| **nEMO** (AMU, LREC-COLING 2024) | 4,481 clips, ~3.07 h, 24 kHz; **90 sentences × 6 emotions × 9 speakers** (4 F, 5 M, aged 20-30; 3 trained voice actors, 6 amateurs) [pub](https://arxiv.org/html/2404.06292v1) | emotion (anger, fear, happiness, sadness, surprised, neutral), speaker_id, gender, age, raw and normalized text [pub](https://huggingface.co/datasets/amu-cai/nEMO/blob/main/README.md) | **CC BY-NC-SA 4.0**: non-commercial and share-alike [pub](https://huggingface.co/datasets/amu-cai/nEMO/blob/main/README.md) | HF `amu-cai/nEMO`, ~532 MB | Acted. Recorded at home on one condenser mic. Sentences were chosen for phoneme coverage, not emotion, so few are questions [pub]. The parallel design (same text in every emotion) is ideal for "how does emotion X change the melody" [est] |
| **Common Voice PL** (Mozilla) | v23: 147k clips, 191 h (176 h validated), 3,453 speakers [pub](https://datacollective.mozillafoundation.org/datasets/cmflnuzw6srrr8hlbizqk5115) | self-reported sex/age (optional), text | **CC0** [pub](https://datacollective.mozillafoundation.org/datasets/cmflnuzw6srrr8hlbizqk5115) | Mozilla Data Collective | Read prompts in a flat "reading" style, with very uneven mic quality [est]. Sentence type has to come from punctuation; a "?" subset gives neutral yes/no and wh norms [est]. Licence-wise the safest choice |
| **Spokes / SpokesMix / SpokesBiz** (PELCRA, Łódź) | Spokes: 1,594 transcripts, ~1,024 h of conversation [pub](https://wiki.clarin-pl.eu/en/nlpapplications/list/spokes) (wiki page is JS-only, figure from search snippet) | speaker metadata, transcripts; **no prosody or emotion labels** [est] | Unclear: NC for SpokesBiz via a form [pub](https://www.arxiv.org/pdf/2312.12364); the BIGOS card says CC BY-NC-ND for SpokesMix/Biz [pub](https://huggingface.co/datasets/pelcra/pl-asr-pelcra-for-bigos); the LREC 2018 paper says the new collections are CC-BY [pub](https://aclanthology.org/L18-1678/) | form / gated HF | Real spontaneous melody, but overlapping speech and no labels. Useful later as a "natural conversation" norm |
| **PoInt** (Polish Intonational Database, AMU, ~2002) | 43 speakers, both sexes; read literary text, quasi-spontaneous monologues, map-task dialogues; broadcast monologues [pub](https://www.cstr.ed.ac.uk/downloads/publications/2005/oliverclark_interspeech05.pdf), [pub](https://pressto.amu.edu.pl/index.php/il/article/view/9012) | **Jassem-style tone heights** (xL, L, M, H, xH) on accented syllables, IP boundaries [pub](https://www.cstr.ed.ac.uk/downloads/publications/2005/oliverclark_interspeech05.pdf) | not stated anywhere I found | none public; ask M. Karpiński (AMU) [est] | The only Polish corpus with hand-labelled intonation. Old, with no download path |
| **Demenko & Wagner BOSS corpus** | 4 h read by a professional radio speaker; plus ~1,000 phrases (Bulgakov chapter, female and male) [pub](https://acoustics.ippt.pan.pl/index.php/aa/article/view/763) | 6 accent types, 5 phrase types, boundary tones, sentence mode (?, !, .) [pub] | not public [est] | — | Mainly useful for the published rules (1.3) |
| **Paralingua** (Klessa, Wagner, Oleśkowicz-Popiel, Karpiński 2013) | conversational and emotionally marked speech, annotated in Annotation Pro (incl. continuous rating scales) [pub](https://wwwhomes.uni-bielefeld.de/gibbon/TGA/Papers/TRASP2013-KlessaKarpinskiWagner_2013_07_01_04.pdf) | paralinguistic features, emotion ratings | unknown | ask AMU | Size not found |
| **Lodz Univ. of Technology emotional DB** | 8 actors (4 F, 4 M) × 5 sentences × 6-7 emotions ≈ 240 clips [pub, search snippet of a 2016 paper; I did not open it] (sources disagree on 6 vs 7 emotions) | emotion | shared for research [pub] | by request | Tiny; nEMO supersedes it |
| **Polish TV-discussion emotional DB** (EURASIP JASMP 2017) [pub](https://link.springer.com/10.1186/s13636-017-0100-x); **Polish Radio/TVP spontaneous emotions** (Warsaw UT, Archives of Acoustics 2021) [pub](https://czasopisma.pan.pl/Content/119922) | natural, broadcast speech | emotion labels from human raters | not verified (pages behind login or timing out) | by request [est] | Closest to film speech in naturalness; worth one email if the project continues [est] |
| **CML-TTS Polish** (HF `freds0/cml_tts_dataset_polish`) | 10k-100k rows (audiobooks, LibriVox-based) [pub](https://huggingface.co/datasets/freds0/cml_tts_dataset_polish) | text, speaker; no emotion | not verified | HF | Read-aloud narration: a "lektor" norm, not a dub norm [est] |

No Polish ToBI corpus was found. Polish annotation uses either Jassem's tone heights (PoInt) or the BOSS/PitchLine
accent types (Demenko). [pub: searches above; absence is my finding]

### 1.2 Pitch range: Polish is wider than English, not narrower

- Andreeva, Demenko, Möbius et al., Interspeech 2014, compared read passages: BABEL (Polish, 48 speakers) against
  EUROM-1 (English, 60 speakers). Polish and Bulgarian speakers had a **significantly higher mean/median f0, IQR and
  f0 span in semitones** than English and German speakers, and higher f0 SD ("more liveliness").
  [pub](https://www.coli.uni-saarland.de/~moebius/documents/andreeva_etal_is2014.pdf)
- A small AMU study (2 male speakers per language) found Polish narrower than English
  [pub](https://repozytorium.amu.edu.pl/items/27dab97b-1d82-4870-90ad-8b71ebcfd687). It is weak evidence.
- Consequence [est]: when the Polish sounds stiff, it is not because Polish needs less range. Edge's Polish voice
  is a flat newsreader voice. Keep the actor's range by default. Cut only local spikes (cracks), and cut the range
  only where Polish puts no event (no stress there).

### 1.3 Published descriptions usable as rules

- **Stress:** lexical stress on the penultimate syllable. Jassem holds that Polish stress is tonal, i.e. signalled
  mainly by pitch. [pub, via Petecka](https://journals.lub.lu.se/LWPL/article/download/16938/15317/43220)
- **Statements and wh-questions:** "the intonation curve falls on the last stressed syllable and lies below the
  level of the preceding syllables" (Dłuska's "cadence"). Yes/no questions use the rising "anticadence". [pub, ibid.]
- **Unmarked yes/no question** (no "czy"): same as the statement except for the final tonal segment, which rises.
  **The F0 maximum falls on the final, unstressed syllable regardless of focus position, and that syllable is the
  longest in the utterance.** Rise in the final syllable: 85-120 Hz (small sample). [pub, ibid.]
- **Wh-question:** maximum on the focused syllable. A smaller final rise (40-65 Hz) was heard as rising by
  listeners. Older literature says wh-questions fall like statements, and Dukiewicz reports a fall-rise, so both
  are acceptable. [pub, ibid.] Rule for us [est]: wh = peak on the question word or focus, then fall, optional
  small final lift.
- **Accent and boundary inventory** (Demenko & Wagner 2007, Archives of Acoustics 32(1)), clustered from a radio
  speaker [pub](https://acoustics.ippt.pan.pl/index.php/aa/article/view/763):
  - Rising accents are realised on the post-accented syllable (LH) or on the stressed syllable. Falling accents:
    HL on the post-accented syllable, or a fall on the stressed one. There is also a level accent marked by
    duration, and a rise-fall.
  - Boundaries: a steep rise is used by **all questions** (and some continuations). A gentle fall (−22 Hz) ends
    statements. A steep fall (−124 Hz) marks exclamations and some statements. A moderate rise marks continuation.
  - A steep rise-fall at the **start** of a phrase is typical of exclamations.
- **Pitch accent types for Polish TTS** (Oliver & Clark 2005, from PoInt): Jassem has 2 prenuclear accents (H, L)
  and 9 nuclear ones. After clustering they were reduced to rise-fall (LHL), rising (R) and falling (F). Content
  words get a "hat" pattern on their stressed syllable. [pub](https://www.cstr.ed.ac.uk/downloads/publications/2005/oliverclark_interspeech05.pdf)
- **Calls** (Arvaniti, Żygis & Jaskuła, Phonetica 2016/17): there are two melodies. The routine call is a vocative
  chant, whose sustained level pitch at the end gives its chanting quality [pub](https://kar.kent.ac.uk/57971); the
  urgent call signals disapproval of the addressee [pub, ibid.]. The "high, then a step down to a sustained level"
  shape is from my memory of the paper, not checked [est]. Relevant to "Barbra!" / "Johnny!" lines.
- Fuller models exist but I did not read them: Demenko's 1999 book (the first explicit model of the Polish
  intonational phrase), Wagner's 2008 AM-framework thesis, and Karpiński's 2016 review of Jassem
  [pub](https://pressto.amu.edu.pl/index.php/linpo/article/download/linpo-2016-0002/28521/70819).

## 2. Giving the LLM melody examples

**Retrieval** [est]:
- Key: (sentence type, emotion, sex), syllable count within ±3, and position of the nucleus counted from the end.
  Polish stress is fixed, so the stress pattern follows from the syllabified text.
- Take k = 2-3 nEMO examples. When nEMO has no question of that type, fall back to rules plus Common Voice
  questions.
- Prefer the same sentence in different emotions: the contrast shows the emotion's effect directly.

**Stylisation** (which format to show):
- *Prosogram* (Mertens): per syllable nucleus, a level or a glide, with a glissando threshold that models what
  listeners hear [pub](https://sites.google.com/site/prosogram/). We already have this: `bench/prosogram.py` uses
  0.32/T² st/s. It is the best fit, because our score is also per syllable [est].
- *MOMEL/INTSINT* (Hirst): spline targets with abstract labels (T, M, B, H, S, L, U, D). INTSINT cannot show a
  short glide on one syllable [pub](https://sites.google.com/site/prosogram/polytonia). Too abstract to render from
  [est].
- *ToBI-like labels*: none exist for Polish (1.1). Useful only as a short label on top, such as "nucleus L*, end
  H%" [est].
- *Our RDP segments*: fine for the actor's long English gestures, but not aligned to syllables. Show the Polish
  examples in **the same format as the score** (`syllable stress? start_st end_st dur_factor`), so the model copies
  a format it has seen [est].

**Text vs image:**
- No benchmark tests vision LLMs on pitch-contour plots. Audio-LLM benchmarks show that pitch perception from audio
  is still unreliable (PitchBench [pub](https://arxiv.org/pdf/2605.26176)).
- VowelPrompt (2026) turns vowel-level pitch, energy and duration into text descriptions for a text-only LLM and
  beats other emotion-recognition methods [pub](https://arxiv.org/abs/2602.06270). This supports text as the
  primary channel.
- Use an image only as an extra, and A/B test it [est].

**Loudness and voicing** [est]:
- One field per syllable: relative loudness in dB against the line median, rounded to 3 dB steps, and only where
  it is over +4 or under −6.
- A voicing flag only for whisper, creak or a cut end. These change the meaning, and our PSOLA renderer cannot make
  them anyway.
- More than that adds tokens the model tends to over-imitate.

## 3. Feedback loop for the agent

**Loop** [est]:
1. The score is rendered (PSOLA, then voice conversion), and `pitch_track.py` re-tracks the result.
2. Code computes the metrics below (plan vs score vs result, and the actor).
3. If every check passes, stop. Otherwise send the agent a short diff and ask for a revised score: "syll 7 planned
   +3→−2, got +1→+0.5 (VC flattened it)".
4. At most 2 rounds, then keep the best version.

Check the render after PSOLA and after the voice swap. Edge and VC already flattened endings once (design.md:
"end tones … 6 of 14 → 14 of 14" after the trailing " i" fix).

**Metrics, in order of what listeners notice** [est, partly pub]:
- **End-tone direction and size**: last voiced 120 ms against the 350 ms before (our `ends.py`). It decides the
  sentence type in Polish (1.3).
- **Nucleus peak placement**: max/min on the planned syllable ±1. Demenko shows that listeners hear early vs late
  peaks [pub](https://acoustics.ippt.pan.pl/index.php/aa/article/view/763).
- **Range**: p90−p10 of syllable levels against the plan, ±30%.
- **Largest jump between neighbouring syllables**: over ~8 st on unstressed syllables means a glitch.
- **Timing**: phrase durations within ±10% of the actor's window; syllable-duration correlation with the plan.
- Optional: an AutoPCP-style learned similarity (Meta's prosody-similarity predictor, trained on human ratings).
  Seamless also measures pause and rate as Spearman correlation of syllable rate
  [pub](https://arxiv.org/abs/2312.05187). The model weights are gated, so I would not use it this week [est].

**When to stop** [est]: all checks pass, or 2 rounds done, or no improvement between rounds. In practice most
failures come from rendering (VC, creak), not from the score. When the fault is in rendering, fix the renderer, not
the score.

**Cost and latency** [est]:
- A score call is roughly 2-3k input and ~0.5k output tokens, about 10-20 s with `claude -p` Sonnet.
- Checks in code: under 1 s. A re-render: a few seconds plus VC.
- If ~30% of lines need one revision, that is about +0.3 calls per line: 14 lines ≈ 4 extra calls, a 2-hour film
  (~1,200 lines) ≈ 400 extra calls.
- Look up current API prices before quoting money.

**Prior art:**
- Amazon automatic dubbing:
  - Prosodic alignment: split the translation to match the source's pauses and phrases. Federico et al.,
    Interspeech 2020 [pub](https://www.isca-archive.org/interspeech_2020/federico20_interspeech.html); off-screen
    variant [pub](https://arxiv.org/pdf/2204.02530).
  - Isochrony-aware MT with pause markers, Tam et al. 2022
    [pub](https://www.isca-archive.org/interspeech_2022/tam22_interspeech.pdf). This supports design.md's "length
    budget" (a translation that roughly matches the original's syllables and phrase breaks).
- Brannon, Virkar & Thompson, TACL 2023, studied 319 h of human dubs. Human dubbers relax isochrony and ignore
  isometry, and the source audio influences the dub through **channels other than the words (emphasis,
  emotion)** [pub](https://aclanthology.org/2023.tacl-1.25). In other words, professionals transfer energy and
  emphasis, not melody 1:1.
- Meta SeamlessExpressive transfers rate, pauses and vocal style, not a pitch-contour copy, and evaluates with
  AutoPCP [pub](https://arxiv.org/abs/2312.05187).
- LLMs controlling prosody:
  - An LLM generates SSML pitch/rate/volume/breaks for French TTS (2025) and reports that plain LLMs undergenerate
    tags and give imprecise numbers [pub](https://arxiv.org/html/2508.17494v1).
  - PROEMO: an LLM predicts pitch, energy and duration for FastSpeech 2 [pub](https://arxiv.org/pdf/2501.06276).
  - Multi-round "director" style refinement (NTT, SSW13 2025) [pub](https://arxiv.org/abs/2507.00808).
  - I found **no published inference-time loop of render → measure → LLM revise for prosody**. Related work does
    this at training time: preference/DPO for prosody [pub](https://arxiv.org/html/2509.18531v2), RLAIF-SPA
    [pub](https://arxiv.org/html/2510.14628v1).

## 4. Situation-first director: Polish norm plus the actor's energy

**Split the actor's melody into energy and shape** [est]:
- **Energy** (transferred): register (mean level against his median), range, tempo and pauses, which word he
  lifts, loudness peaks, drawn-out syllables.
- **Shape** (Polish decides): where the accents sit (Polish penultimate stress), the nuclear accent type and the
  boundary tone, which follow from the director's type and from 1.3.
- **Noise** (dropped): cracks, yelps, creak, breaths, and pitch from another speaker. Filter these out before the
  LLM sees anything: jumps > ~6 st within < 80 ms, low HNR, and the existing 12-st other-speaker filter.

**Template plus blend** [est]:
- Template = the median bank contour for (type, emotion, sex), resampled to the Polish syllables with the nucleus
  and stress aligned. Fall back to the rule contour when the bank has nothing.
- Per syllable, score = template + w·(actor's gesture mapped to Polish syllables − template), with w = 0.7 for
  "adapt" and 0.3 for "own".
- Then rescale to the actor's register and range (energy), and force the boundary tone from the rules.
- The LLM decides w, the situation and exceptions, such as irony, where the English melody contradicts the words.
  It does not need to write every number. This answers "drętwo": the template comes from real Polish emotional
  speech, not Edge. It also answers "nachalnie": the actor's local events are dropped and his gesture is damped.

**Emotion norms from nEMO** [est; to measure in step 4]:
- Per emotion: mean register shift, range, end slope and speech rate against neutral, for the same sentences.
- Use these to calibrate the template when the director says "fear" or "anger". Test them against the actor's
  values: if the actor's anger is far outside Polish anger, damp it.

**Check by listening:** an A/B page on the 14 NOTLD lines comparing (a) today's score, (b) rules + glitch filter,
(c) + bank template blend. [est]
