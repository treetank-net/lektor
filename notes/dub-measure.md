# Can a program tell which dubbed take is better, without ratings?

2026-12-23. Goal: a measure of a dubbed line that needs no human ratings to build and carries over to other languages.
The owner's choices are used here only as a test. Nothing was trained or tuned on them.

Marks: **[pub]** a number from a paper, **[ours]** measured here, **[est]** an estimate.
Agreement in papers is a rank correlation with listeners (Spearman): 1 is perfect, 0 is none, higher is better.
"System" agreement averages many clips of one voice engine. "Clip" agreement is about single lines, which is what we need
and is always weaker.

## Summary (PARTIAL, 2026-12-23 18:25: the human-dub test has no result yet)

Known so far:

- **A classifier of real against synthetic speech is not a measure of quality** [ours]. It separates the two almost
  perfectly, but called a clip with a flattened melody more real than the same clip with its own melody in 16 of 16 pairs.
- **Distance to the nearest real Polish clips is a weak hint** [ours]. It preferred the living melody in 12 to 14 of 16
  pairs (chance is 8). Noise breaks it, and the result depends on which real recordings are used.
- **People agree with each other only at about 0.5 to 0.6 on single clips** [pub], so no measure can be expected to do
  much better.
- **There is open material for learning acting transfer without ratings**, but no open Polish dub was found.

Not known yet:

- (Agreement with the owner's choices is now measured, section 4: nothing is reliable enough to choose alone.)
- Whether a measure learned on Spanish-English pairs holds for Bengali, Japanese, French and Russian pairs. A first run
  crashed and measured nothing: the speech features covered 600 of 1398 clips, all Spanish-English. It is queued again,
  with 14 Spanish-English conversations instead of 24 to save time. That cut was made before any result was seen.

There is no recommendation until that is in.

## 1. What is published

### Naturalness: how close is a clip to real speech?

| Measure | Languages tested | Ratings needed to build it | Agreement with listeners [pub] | Licence |
|---|---|---|---|---|
| Distance between sets of synthetic and real speech in features of a self-supervised speech model ([2509.04830](https://arxiv.org/abs/2509.04830)) | 7, with Polish | no | Polish, 15 systems, 8 clips each: 0.79 (XLSR-53), 0.93 (mHuBERT), 0.94 (Whisper encoder). System level only, and the best layer was picked after the fact | models are open |
| UTMOS, on the same Polish set | trained mostly on English | yes | 0.84, system level | open |
| TTSDS2 ([2506.19441](https://arxiv.org/abs/2506.19441)) | agreement checked in English only; runs in 14 languages | no | mean 0.67 over 12 tests, system level | MIT |
| Fake-speech detector used as a quality score (Miniconi, SSW 2025) | English, French | no | clips 0.34 to 0.50; more detector training made it worse (0.26) | not checked |
| SpeechLMScore ([2212.04559](https://arxiv.org/abs/2212.04559)) | English | no | clips about 0.52 to 0.58, systems 0.71 to 0.75 | not checked |

These compare whole engines on plain sentences. None was shown to choose between takes of one line by one engine.

### Acting: did the performance survive?

| Measure | Languages tested | Ratings needed | Agreement with listeners [pub] | Licence |
|---|---|---|---|---|
| AutoPCP ([2312.05187](https://arxiv.org/abs/2312.05187)) | English with de, es, fr, it, zh | yes, about 800 pairs per direction, plus unlabelled video pairs | clips 0.49 on average (0.44 to 0.58). Plain XLSR similarity: 0.31. One human against the others: 0.46 | CC-BY-NC 4.0 |
| HuBERT layer 24 similarity (Ward et al., Interspeech 2024) | English, Spanish | no; yes for the version with 103 chosen features | 0.40 to 0.45 plain, 0.53 to 0.74 with chosen features. Chosen on English, used on Spanish: 0.53 | open model |
| Best entry with published figures in the 2026 TOPI challenge | Spanish to English | not checked | 0.51; human against human 0.61 | not checked |
| Prosody metrics in COMPASS ([2606.03241](https://arxiv.org/abs/2606.03241)) | English, Japanese | no | up to 0.91, but over only 4 or 5 systems. AutoPCP 0.71, UTMOS and NISQA near zero or negative | not checked |

Two facts limit what is possible. People agree with each other only at about 0.5 to 0.6 on single clips. And in professional
dubs the pitch line follows the original only weakly: correlation 0.23 to 0.25, against 0.01 for shuffled pairs
([2608.27848](https://arxiv.org/abs/2608.27848)). A measure that rewards copying the melody is therefore not a measure of
good dubbing.

## 2. Which recordings exist

| Set | Content | Licence | Used |
|---|---|---|---|
| DRAL | 2893 short Spanish-English pairs (over 2 h), 70 speakers; small Bengali, Japanese and French sets. The same person says the line again in the other language | CC0 | yes |
| Morevna ep. 3 and 4, Pepper&Carrot ep. 6 | Animations with Russian and English voices. Both versions carry the licence | CC-BY-SA 3.0 / 4.0 | yes |
| FLEURS, MLS, CML-TTS | Read speech, Polish included | CC-BY 4.0 | FLEURS |
| nEMO | Acted Polish, one studio | CC-BY-NC-SA 4.0 | yes, kept out of the repo |
| PragSim | 689 pairs with human similarity ratings, English and Spanish | none stated | no; ask the authors |
| Heroes | 7000 English-Spanish segments of a TV show | open metadata, show still under copyright | no |
| MELD-ST, Anim-400K | en-ja, en-de | gated, commercial recordings | no |
| SeamlessAlignExpressive | about 228 GB, crawled from the web | rights to the audio unclear | no |
| Turkish-Arabic dubbed series ([2203.03601](https://arxiv.org/abs/2203.03601)) | 17 h | not checked | no |

No openly licensed Polish dub corpus was found. "Dual audio" films on archive.org marked public domain are plainly
commercial and were left alone. DRAL is a person re-enacting their own line, not a dub by another actor. The animations are
real dubs by other actors, but the set is small.

## 3. Test A: is "sounds like real speech" a usable measure? [ours]

Two versions: (1) a classifier trained on real against Piper speech, with the same damage (mp3, low-pass, noise) added to
both sides; (2) distance to the nearest real Polish clips (nEMO and FLEURS). Neither saw the owner's clips.

| Check (XLSR-53, layer 9 / layer 3) | Classifier | Nearest real clips |
|---|---|---|
| Real above a synthesiser it never heard (Pocket): chance a real clip scores higher, 0.5 is guessing | 0.97 / 1.00 | 0.77 / 0.92 |
| Human above Edge, same 16 sentences | 16 / 16 | 15 / 16 |
| Edge above the same Edge clip after signal processing | 0 / 0 of 16 | 12 / 8 of 16 |
| Own melody above a flattened melody | **0 / 0 of 16** | 12 / 14 of 16 |
| Real clip with noise above clean Piper, 0.5 is guessing | 1.00 / 1.00 | 0.42 / 0.51 |

The classifier is nearly perfect at its task and useless for ours. It calls a flattened, processed clip more real than the
untouched one, every time. It learned what a synthesiser's output looks like, not what is natural, and adding damage to both
classes did not cure this. Distance to real clips does prefer a living melody, but noise breaks it.

The reference matters too: with nEMO alone, real FLEURS recordings scored below Pocket (0.13 at layer 3). A reference of
read speech would in the same way mark shouting and whispering as unnatural.

## 4. Agreement with the owner's choices [ours]

One listener, 14 distinct film lines, mostly the same lines in every round. All 16 measures were written down before any
score was seen. Cells show how often the measure's top clip was his choice; higher is better.

| Measure | Closest to the original, 14 lines | Best in Polish, 14 lines | Goes into the film, round 2, 8 lines | Round 3, fresh lines kept apart, 7 lines |
|---|---|---|---|---|
| *guessing* | 4.7 | 4.7 | 2.8 | 3.4 |
| *always the clip made from the actor's own line* | *9* | *6* | - | - |
| our pitch shape | 10 | 8 | 4 | 5 |
| AutoPCP | 10 | 7 | 2 | 3 |
| XLSR layer 9 similarity | 10 | 7 | 1 | 3 |
| the same, voice removed | 10 | 6 | 1 | 3 |
| HuBERT layer 24 similarity | 8 | 5 | 2 | 5 |
| the same, voice removed | 7 | 6 | 1 | 2 |
| length only (control) | 6 | 6 | 1 | 4 |
| real-or-synthetic, layer 9 | 10 | 7 | 6 | 4 |
| real-or-synthetic, layer 3 | 5 | 3 | 2 | 3 |
| nearest real clips, layer 9 | 4 | 7 | 5 | 3 |
| nearest real clips, layer 3 | 3 | 5 | 4 | 3 |
| word errors (Whisper small) | 4.8 | 4.3 | 3.2 | 3.6 |
| quiet ending (not cut) | 3 | 4 | 3 | 6 |
| sounds Polish (Whisper's language guess) | 9 | 7 | 2 | 1 |
| UTMOS | 4 | 6 | 5 | 2 |
| mean rank of AutoPCP, real-or-synthetic, word errors | 10.7 | 6.7 | 4 | 4.2 |
| *best of all 16 by luck, typical* | *7* | *7* | *5* | *5* |
| *chance that luck gives a best score this high* | *0.007* | *0.48* | *0.32* | *0.46* |

Fractions come from ties, which share the point.

**AutoPCP's 10 of 14 is not evidence.** It picked the clip made from the actor's own line on 13 of 14 lines, whatever the
owner chose. Always picking that clip gives 9. Where the owner preferred another clip, AutoPCP was right on 1 line of 5.
Between takes made the same way, rounds 2 and 3, it scored 5 of 15 (guessing: 6.2). The three XLSR and HuBERT similarities
that also picked it on 13 lines behave alike.

**Our pitch shape** picked that clip on 8 lines and was right on 3 of the other 5. Rounds 2 and 3 together: 9 of 15.

**Real-or-synthetic, layer 9**, has the highest total of the single measures over closest, round 2 and round 3: 20 of 29,
pitch shape 19, guessing 10.9. With 15 measures tried, luck reaches 20 about once in 100 tries. But adding these rounds up
was decided after seeing them, and the lines repeat. The same measure prefers flattened speech (section 3), so it cannot be
trusted alone.

**The earlier 5 of 7 is fragile.** On the same seven lines the pitch shape now agrees on 7 of 7. The clips are the same; the
trimming and resampling before the measurement differ. So two of seven verdicts depend on preparation. AutoPCP gets 6 of 7
there and always picks the own-line clip.

Other questions:

| Measure | Pairs of acted Polish clips, 13 (guessing 6.5) | Naturalness 1-5, 30 clips | Four melodies 1-5, 24 clips | Pronunciation of r 0-2, 20 clips |
|---|---|---|---|---|
| nearest real clips, layer 9 / 3 | 9 / 9 | 0.37 / 0.29 | 0.42 / 0.36 | -0.33 / -0.09 |
| real-or-synthetic, layer 9 / 3 | 8 / 5 | 0.19 / 0.42 | -0.18 / 0.01 | 0.72 / 0.42 |
| UTMOS | 7 | -0.09 | 0.04 | -0.43 |
| quiet ending | 10 | -0.11 | -0.17 | -0.09 |
| sounds Polish | 10 | 0.21 | -0.06 | 0.33 |
| AutoPCP | - | - | 0.33 | -0.50 |
| pitch shape | - | - | -0.09 | -0.06 |

The first column counts right answers; the others are rank correlations with his ratings (1 best, 0 none). The two values that
look best do not help to choose a take: comparing versions of the *same* line, 0.72 becomes -0.11 and 0.42 (four melodies,
layer 9) becomes 0.06. They tell easy lines from hard ones. The one that survives this check is real-or-synthetic at layer 3
on naturalness (0.55 within a line, 12 lines), a single hit among dozens of comparisons.

## 5. Test B: human dubs, and languages the measure has not seen

Not measured yet; running since 18:14.
