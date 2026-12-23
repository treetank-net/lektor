# Can a program tell which dubbed take is better, without ratings?

2026-12-23. Goal: a measure of a dubbed line that needs no human ratings to build and carries over to other languages.
The owner's choices are used here only as a test. Nothing was trained or tuned on them.

Marks: **[pub]** a number from a paper, **[ours]** measured here, **[est]** an estimate.
Agreement in papers is a rank correlation with listeners (Spearman): 1 is perfect, 0 is none, higher is better.
"System" agreement averages many clips of one voice engine. "Clip" agreement is about single lines, which is what we need
and is always weaker.

## Summary (PARTIAL, 2026-12-23 17:45: two of the three tests have no result yet)

Known so far:

- **A classifier of real against synthetic speech is not a measure of quality** [ours]. It separates the two almost
  perfectly, but called a clip with a flattened melody more real than the same clip with its own melody in 16 of 16 pairs.
- **Distance to the nearest real Polish clips is a weak hint** [ours]. It preferred the living melody in 12 to 14 of 16
  pairs (chance is 8). Noise breaks it, and the result depends on which real recordings are used.
- **People agree with each other only at about 0.5 to 0.6 on single clips** [pub], so no measure can be expected to do
  much better.
- **There is open material for learning acting transfer without ratings**, but no open Polish dub was found.

Not known yet:

- Agreement with the owner's choices: scoring was at 90 of 169 clips.
- Whether a measure learned on Spanish-English pairs holds for Bengali, Japanese, French and Russian pairs. A first run
  crashed and measured nothing: the speech features covered 600 of 1398 clips, all Spanish-English. It is queued again,
  with 14 Spanish-English conversations instead of 24 to save time. That cut was made before any result was seen.

There is no recommendation until both are in.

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

## 4. Owner's choices, and test B on human dubs

Not measured yet.
