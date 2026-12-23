# Can a program tell which dubbed take is better, without ratings?

2026-12-23. Goal: a measure of a dubbed line that needs no human ratings to build and carries over to other languages.
The owner's choices are used here only as a test. Nothing was trained or tuned on them.

Marks: **[pub]** a number from a paper, **[ours]** measured here, **[est]** an estimate.
Agreement in papers is a rank correlation with listeners (Spearman): 1 is perfect, 0 is none, higher is better.
"System" agreement averages many clips of one voice engine. "Clip" agreement is about single lines, which is what we need
and is always weaker.

## Summary

1. **No measure tried here can choose the better take of a line by itself.** The best looking ones recognise *how* a clip was
   made, or *which line* it renders. Neither is the question "which of these takes is better".
2. **Real-or-synthetic (A): rejected.** It separates real from synthetic speech almost perfectly, but called a flattened melody
   more real than the clip's own melody in 16 of 16 pairs. Distance to real clips is a weak hint that noise breaks.
3. **Learning from human dubs (B): carries over to other languages, but answers an easier question.** Features compared after
   removing the voice pick the true dub over another line of the same speaker in 53 to 78 % of cases for Bengali, Japanese and
   French, against 50 % by guessing. No training was needed for that; training on Spanish-English added nothing clear. On the
   owner's rounds of similar takes, the same measures did no better than guessing.
4. **Simple combination (C): no gain that holds.** It was best on one question (10.7 of 14) and near guessing on the others.
5. **Same words, human against a flat synthetic reading (added 23 December, section 8): passed**, 34 of 52 lines in Spanish and 28 of 37 in Japanese. The measure
   notices a flat reading more often than not. It still does not choose between similar takes.
6. **Recommended:** a chain of cheap rejects, then a short list for a native ear. Before any learned measure is trusted, it must
   pass a test with takes of the *same words* (section 6); it has now passed the easy form of it, against a flat reading.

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

The heads of section 5 were tried on the same questions after this table was known, so they count as extra attempts (measures
17 to 19):

| Head trained on Spanish-English | Closest, 14 (always own-line: 9) | Best in Polish, 14 | Round 2, 8 | Round 3, 7 |
|---|---|---|---|---|
| on XLSR | 10 | 8 | 2 | 2 |
| on HuBERT | 10 | 6 | 2 | 2 |
| both | 12 | 8 | 0 | 4 |

12 of 14 is the best result on that question. Yet the same measure got 4 of 15 in rounds 2 and 3 (guessing: 6.2). It tells
one way of making a clip from another; it does not choose between takes made the same way.

## 5. Test B: human dubs, and languages the measure has not seen [ours]

Task: given the original line, rank its true translation, spoken by a human, above other lines of the same speaker of similar
length (within about 30 %). The number is how often the true one wins: 0.5 is guessing, 1 is perfect, higher is better. In
brackets, the 95 % interval. No ratings are involved.

| Measure | Spanish, held-out conversations, 59 lines | Bengali, 38 | Japanese, 41 | French, 27 | Russian animations, 7 |
|---|---|---|---|---|---|
| length only (control) | 0.63 | 0.64 | 0.52 | 0.50 | 0.50 |
| our pitch shape | 0.69 (0.59-0.77) | 0.60 (0.47-0.72) | 0.49 (0.37-0.60) | 0.56 (0.43-0.70) | 0.43 |
| AutoPCP | 0.79 (0.72-0.85) | 0.69 (0.56-0.80) | 0.69 (0.58-0.79) | 0.60 (0.45-0.74) | 0.86 |
| XLSR similarity | 0.81 (0.72-0.87) | 0.69 (0.57-0.81) | 0.74 (0.63-0.85) | 0.61 (0.49-0.72) | 0.86 |
| HuBERT similarity | 0.81 (0.74-0.87) | 0.75 (0.64-0.86) | 0.73 (0.61-0.83) | 0.57 (0.42-0.71) | 0.79 |
| XLSR, voice removed | 0.87 (0.81-0.92) | 0.71 (0.58-0.82) | 0.77 (0.67-0.86) | 0.71 (0.56-0.85) | 0.93 |
| HuBERT, voice removed | 0.85 (0.78-0.90) | 0.77 (0.66-0.89) | 0.78 (0.68-0.86) | 0.53 (0.37-0.67) | 1.00 |
| head on XLSR, trained on Spanish | 0.86 (0.79-0.92) | 0.73 (0.61-0.83) | 0.74 (0.62-0.83) | 0.70 (0.57-0.81) | 0.93 |
| head on HuBERT, trained on Spanish | 0.81 (0.74-0.88) | 0.74 (0.62-0.86) | 0.77 (0.66-0.86) | 0.62 (0.46-0.75) | 0.86 |
| both heads | 0.85 (0.79-0.90) | 0.77 (0.67-0.87) | 0.84 (0.76-0.91) | 0.70 (0.57-0.82) | 0.93 |

"Voice removed" means the speaker's average in that language was subtracted.

- **Carry-over is real.** Something about how a line is said survives translation in language pairs the heads never saw. It is
  weaker there than in Spanish.
- **Training added nothing clear.** The intervals overlap those of the untrained versions. There were only 237 training pairs.
- **AutoPCP, built on human ratings, was not better** than the plain features it uses.
- **Our pitch shape does not carry over.** Outside Spanish every interval includes 0.5.
- **Russian says almost nothing**: 7 lines were left out of 44, because few had a comparable line by the same speaker. It is the
  only set with real dubbing actors. All other sets are people repeating their own words.

Main weakness of this test: the wrong answers are *different sentences*. Names, laughter, or question against statement may
give the answer away. It shows that a measure finds the matching line, not that it knows a good take from a poor one.

The set was cut from 24 to 14 Spanish conversations for computing time before any result was seen. Four of them were held
out. For Bengali, Japanese, French and Russian the intervals treat lines as independent, although they come from 2 or 3
conversations or films each, so the true uncertainty is larger.

## 6. Recommended design for any language

1. **Reject faults.** Lost or wrong words (Whisper) and cut endings. In our data these did not choose the best take; they are
   for removing broken ones, and each threshold needs checking on known faults. Whisper's language guess is not worth using:
   1 of 7 in the fresh round.
2. **Drop takes far from the original's acting**: XLSR and HuBERT similarity with the voice removed. No ratings and no training
   needed. Use it to discard outliers, never to name the winner. Whether that removes bad takes is not tested.
3. **A native listener picks among the two or three left.** This step stays until a measure passes the test below.

Do not use: real-or-synthetic classifiers, UTMOS, or AutoPCP (no better, and its licence is non-commercial).

**Data for a new language:** a few lines per speaker, to compute the speaker's average. Pairs of original and human dub are
needed only to check the measure, not to run it.

**Cost:** on this laptop about 1.8 s of computing per second of audio for both models [ours, measured while another job ran];
no paid service.

**Checking a second language without the owner:** Spanish with the PragSim ratings, if its authors allow the use (no licence is
stated). Otherwise a native speaker compares takes blind. A useful measure must beat both guessing and "always the same
recipe".

**Smallest next step:** repeat test B with the *same words* on both sides. Take about 40 DRAL lines. The good version is the
human translation; the poor one is a neutral synthetic reading of the same text in the same voice. Pass both through the
same resynthesis, so that the measure cannot simply hear which is synthetic. If the voice-removed similarity does not
clearly prefer the human version in Spanish and in Japanese, drop this route. If it does, use such pairs for training, since
they are the hard examples missing here. It needs no ratings.

## 7. What cannot be concluded

- That any measure agrees with the owner: 14 lines, one listener, the same lines in several rounds, 19 measures. Lines in
  round 2 and 3 had been preselected by the pitch shape or by hand, which makes good and bad takes harder to tell apart.
- That the measures fail for everyone. His choice of "goes into the film" also weighs wording and faults.
- How the measures do on professional dubs: only 7 lines of that kind.
- How far the owner agrees with himself: that was never measured (no line was shown to him twice for this purpose), so we do not
  know the highest agreement any measure could reach.
- Whether he judges a clip alone at all. He says he may judge a line relative to its neighbours in the scene, and no measure of a
  single clip sees the neighbours.

Scripts: `bench/measure_feats.py`, `measure_natural.py`, `measure_pairs.py`, `measure_owner.py`, `measure_head.py`. Data and
results: `~/.cache/lektor-bench/measure/`.

## 8. The same-words test

### 8.1 Rules, written on 2026-12-23 at 22:11, before any score existed

- **Question:** given the original line, does the measure prefer the human translation over a neutral synthetic reading of the
  *same words*, when both have gone through the same voice changer?
- **Lines:** DRAL, English originals with Spanish and Japanese versions. A speaker needs at least 7 lines whose translated clip lasts 1 to 9 s.
  Spanish: 7 speakers drawn at random (seed 1), up to 8 random lines each. Japanese: all lines of all four such speakers. DRAL has
  no transcripts, so Whisper medium writes the words down. A line is left out if Whisper is unsure (mean log-probability of
  -1 or lower) or hears fewer than 8 letters (Japanese: 5 characters). It is also left out if, after the voice changer, Whisper's text of
  *either* version differs from the target text in more than 40 % of characters (Japanese 50 %, because spelling varies). Last, a
  speaker left with fewer than 4 lines is dropped. About 40 lines per language are expected.
- **Good version:** the human translation. **Poor version:** Edge reading the same text (Mexican Spanish or Japanese voice of the same
  sex), with its speed set so that it lasts as long as the human clip. Both then go through Chatterbox VC with the
  same voice sample and the same seed. The sample is made of other lines of that speaker, never the line itself.
- **Primary measure:** cosine similarity to the original with the speaker's average removed, XLSR layer 9 plus HuBERT layer 24. The average is taken
  separately for originals, human versions and synthetic versions. A constant difference between human and synthetic sound
  is thus removed and cannot decide the result.
- **Pass mark:** the share of lines where the human version wins has a 95 % interval (Wilson, over lines) entirely above 0.5 in
  Spanish **and** in Japanese. Anything else is a failure. Lines of one speaker are not independent, so an interval over speakers is reported too.
- **Secondary, reported whatever they show:** each model alone; one common average for both versions; voice kept.
- **Controls:** length only; pitch shape; wider melody wins; and the primary measure against a *wrong* original of the same
  speaker, which should give about 0.5. If it does not, the measure likes human clips in general, not the matching delivery.
- One seed, one attempt. Anything added later is labelled exploratory.

Drawn before scoring: 54 Spanish lines (7 speakers) and 41 Japanese lines (4 speakers); Whisper's transcript was usable for all 95.

### 8.2 Blurring before measuring: exploratory, settings written on 2026-12-23 at 22:12, before any score existed

The owner's idea: melody is the coarse layer and articulation the detail, so blur the detail away on the original and on each
version, then compare. It is scored after the primary measure, on the same clips, and changes neither that measure nor its pass mark.

1. **Muffled audio.** Low-pass at one cutoff for every clip: 400 Hz, unless the 99th percentile of pitch of some speaker (originals and both
   versions together) is above 360 Hz; then 1.1 times the highest such value, rounded up to 10 Hz. Butterworth filter of order 8, run forwards and
   backwards. Then exactly the primary measure (XLSR layer 9 plus HuBERT layer 24, speaker's average removed per version).
2. **Blurred curves.** Pitch in semitones relative to the speaker's median, smoothed as a weighted average (see the change below); loudness in dB per 10 ms, no lower
   than 35 dB under the clip's peak. Each is smoothed with a Gaussian whose width at half height is 0.2 s (about a syllable), 0.5 s (a word) or 1.5 s
   (a phrase), stretched to 100 points, and compared with the original by Pearson correlation. Pitch and loudness are kept apart.

That is 7 extra comparisons per language, 14 in all, and no more will be added. With 14 tries, one interval may well clear 0.5 by luck.
XLSR and HuBERT were probably not trained on muffled speech, so a failure of point 1 would not disprove the idea.

**Change to point 2, 22:16 the same evening, still before any score existed.** Pitch is smoothed as a weighted average: a frame with pitch weighs as much as
its linear energy (mean square over 20 ms), a frame without pitch weighs nothing. Straight lines are drawn only where no pitched frame is within reach of
the Gaussian (4 standard deviations). This replaces the unweighted smoothing with lines across gaps; it is not an added variant, so the count stays at 7 per language.
Reason: in one X-Voice clip of line 54 the pitch dips by about 4.5 semitones for about 50 ms inside the closure of a "d", some 13 dB quieter than the vowels
around it. The dip is real in the signal, the owner cannot hear it, and an unweighted curve treats it as melody. The weighting needs no
aligner, so it works in any language. The control "pitch shape" stays as it was. Loudness curves are not affected.

### 8.3 Result, scored on 2026-12-23 at 23:43 [ours]

**Passed in both languages.** Share of lines where the measure prefers the human version; 0.5 is guessing, higher is better. Brackets: 95 % interval over lines.

| Measure | Spanish, 52 lines, 7 speakers | Japanese, 37 lines, 4 speakers |
|---|---|---|
| **primary: both models, voice removed** | **34 = 0.65 (0.52-0.77)** | **28 = 0.76 (0.60-0.87)** |
| the same, interval over speakers | 0.56-0.75 | 0.63-0.83 (only 4 speakers) |
| XLSR alone | 0.67 (0.54-0.79) | 0.81 (0.66-0.91) |
| HuBERT alone | 0.69 (0.56-0.80) | 0.62 (0.46-0.76) |
| one common average for both versions | 0.69 (0.56-0.80) | 0.65 (0.49-0.78) |
| voice kept (can hear which one is synthetic) | 0.92 (0.82-0.97) | 0.84 (0.69-0.92) |
| control: length only | 0.38 (0.27-0.52) | 0.54 (0.38-0.69) |
| control: pitch shape | 0.64 (0.50-0.75) | 0.61 (0.45-0.75) |
| control: the wider melody wins | 0.40 (0.28-0.54) | 0.46 (0.31-0.62) |
| control: wrong originals, average of all others | 0.35 (0.23-0.48) | 0.24 (0.13-0.40) |

- **The Spanish pass is narrow**: the interval starts at 0.52. The measure is wrong on about one line in three there, one in four in Japanese.
- **The control with wrong originals did not give the 0.5 announced in 8.1, because it was badly designed.** Once the speaker's average is removed, a line's likeness to
  all other originals together is the mirror image of its likeness to its own. The control therefore repeats the main result upside down and
  proves nothing. *Exploratory replacement, chosen after seeing this:* shuffle the originals among the lines of each speaker, 20 000 times. The average rate is then 0.50,
  and a result as good as the real one comes up in 2.1 % of shuffles in Spanish and 0.14 % in Japanese. So the right original matters.
- **Length does not explain it**: the synthetic version lasted 0.86 to 1.04 of the human one (5th to 95th percentile). Nor does a wider melody.
- **Left out: 6 of 95 lines** (2 Spanish, 4 Japanese), all because Whisper lost the words of the *human* version after the voice changer, never the synthetic one.
  All 178 clips that were scored passed Whisper's word check. Nobody listened to them.
- **Pitch limit**: pitch was searched up to 500 Hz. Some frame lies between 450 and 500 Hz in 40 of 156 Spanish and 31 of 111 Japanese clips; over 5 % of the voiced frames
  do in 4 and 4. This touches only the pitch rows, not the primary measure.

**What it shows.** With the words, the voice and the length held equal, the measure still tells a person re-enacting the line from a neutral reading more often than not, in
two languages, without ratings or training.

**What it does not show.** That it can choose between two similar takes: on the owner's rounds 2 and 3 such measures were at guessing (section 4), and nothing here changes that.
That it hears good acting: it hears a delivery *like the original*, which may include pauses, hesitations and stress. Both speakers here are the same person repeating
themselves, not a dubbing actor. A flat reading is also a much worse rival than the takes we choose from.

**Consequence.** By the rule in section 6 the route is not dropped. It may be used to flag flat takes, still not to name the winner. Training on such pairs is the next step it allows; not started.

### 8.4 Correction to the pitch tracker for part B, 2026-12-23 at 23:53, before any clip of the height pilot existed

`bench/pitch_track.py` looked for pitch only up to 500 Hz, and Barbra goes higher when she shouts (about 570 Hz in line 60). Her ceiling is now 777 Hz, three times her usual
259 Hz; Johnny's stays 500. Her usual height does not change. The actress's height: 53 +3.8 -> +5.8 st, 55 +4.6 -> +5.2, 58 +6.9 -> +8.5, 60 +7.4 -> +9.7, 16 and 40 by 0.2 or less. With the
5 st cap the sample moves differently only in 53 (3.8 -> 5.0) and 55 (4.6 -> 5.0); **no line's move changes by over 2 st**. The cap and the acceptance rule stay.
Our own clip of 58, which the owner heard as good, was also measured wrongly: +0.1 -> +5.6 st. Praat's two pitch methods, both searched up to 800 Hz, agree on a peak of about 525 Hz. So it *does* sit high, and the earlier
remark that it sounds good without height no longer holds.

### 8.5 Blurring before measuring: result (exploratory, scored 2026-12-24 at 00:01) [ours]

Settings as fixed in 8.2, same lines as 8.3. The cutoff rule gave 500 Hz (highest speaker's 99th percentile of pitch: 453 Hz). Share of lines where the human version wins.

| | Spanish, 52 | Japanese, 37 |
|---|---|---|
| *primary measure, full sound* | *0.65 (0.52-0.77)* | *0.76 (0.60-0.87)* |
| muffled at 500 Hz, same measure | 0.65 (0.52-0.77) | 0.73 (0.57-0.85) |
| pitch curve blurred over 0.2 s (syllable) | 0.62 (0.48-0.74) | 0.62 (0.46-0.76) |
| pitch curve, 0.5 s (word) | 0.71 (0.58-0.82) | 0.65 (0.49-0.78) |
| pitch curve, 1.5 s (phrase) | 0.58 (0.44-0.70) | 0.68 (0.52-0.80) |
| loudness curve, 0.2 s | 0.60 (0.46-0.72) | 0.49 (0.33-0.64) |
| loudness curve, 0.5 s | 0.63 (0.50-0.75) | 0.54 (0.38-0.69) |
| loudness curve, 1.5 s | 0.63 (0.50-0.75) | 0.51 (0.36-0.67) |

- **Muffling loses almost nothing**: 34 against 34 lines and 27 against 28. It is the only one of the seven with an interval above 0.5 in both languages. So most of what
  the measure uses survives below 500 Hz. That fits the owner's idea, but does not prove it: some of the vowels' own sound also lies below 500 Hz.
- **It is not better than the full sound either**, so there is no reason to switch.
- **Simple pitch curves come close** (0.58 to 0.71), with no width best in both languages. The differences between widths are far smaller than the intervals.
- **Loudness curves**: weak in Spanish, at guessing in Japanese.
- These are 14 extra comparisons; four have intervals above 0.5, and one could do so by luck.
