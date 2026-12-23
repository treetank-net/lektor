# Dubbing weaknesses: who solved them, how, and what to try first (2026-12-23)

Web research only: nothing was installed or run, no model was downloaded. Sources opened on 2026-12-23 unless marked.
It adds to `tts-landscape.md`, `tts-polish-candidates.md`, `prior-art.md` and `polish-melody-sources.md`.

Labels: **[pub]** = stated in a paper, model card or repo (usually by the authors). **[user]** = a user report in an issue.
**[vendor]** = commercial claim. **[ours]** = our own measurement, from `learning/naturalness.md`. **[est]** = my estimate.
**[?]** = not verified. WER = share of words a speech recogniser gets wrong (lower = better).

## Summary

**Why the Polish r breaks.** Our VC turns speech into tokens with a tokenizer trained on Chinese (110,884 h) and English
(99,918 h) only [pub, [CosyVoice 2](https://arxiv.org/pdf/2412.10117), Table 2; Chatterbox uses that tokenizer,
`speech_tokenizer_v2_25hz`]. The Polish sound is probably lost before the actor's sample plays any part, and the English
sample then adds its own accent [est]. Prompt tricks can therefore help only a little, which is what we measured. The
Seed-VC author names the same two causes for the same /r/ complaint (section 1).

**Try in this order:**

### 1. X-Voice: Polish text straight to the actor's voice, no VC

A 0.4B model of the F5-TTS family, 30 languages including Polish, built to clone across languages without the accent. It
needs a 3-8 s sample and no transcript, and the line length can be set exactly.

- **First experiment:** the 5 lines the owner already rated for pronunciation (6, 10, 27, 48, 54). Blind, 0-2 for
  pronunciation and 1-5 for naturalness, plus "is this the actor?" yes/no. Four versions of each line:
  - today's chain;
  - the source slowed before VC (best so far);
  - X-Voice with the actor's pooled sample;
  - X-Voice with the actor's own English line as the sample (tests whether his intent carries over).
- **Keep:** pronunciation mean ≥ 1.7 (today 1.0, slowed 1.4), no line worse than today, naturalness ≥ 4.0, and the
  actor recognised on at least 4 of 5 lines.
- **Drop:** pronunciation ≤ 1.4, or the voice is not recognisable. In between: repeat with 3 seeds on all 12 lines.
- **Main risk:** the melody becomes X-Voice's own, and Edge's melody is what the owner likes (4.5 of 5).

### 2. Seed-VC: keep Edge and its melody, change only the converter

Its content features come from multilingual models (Whisper-small or XLS-R) rather than a Chinese + English tokenizer, and it
can be fine-tuned. Out of the box it has the same type of fault in other languages, so fine-tuning is the real test.

- **First experiment:** the same 5 lines and Edge sources. Three converters: Chatterbox VC, Seed-VC v1 `whisper-small`,
  Seed-VC v1 `xlsr-tiny`. Add one control: **Edge Marek converted into Edge Marek** with Chatterbox VC. If r is damaged
  there too, the tokenizer is guilty and no prompt will fix it.
- **Keep:** Seed-VC beats Chatterbox by ≥ 0.5 on the 0-2 scale. If it is better but still foreign, fine-tune once on
  Polish speech and repeat.
- **Drop:** no gain out of the box and none after one fine-tune.

### 3. An accent judge from Whisper's language guess, read as a logit

We already found that Whisper's P(Polish) spots strong accents, but it sits at 0.99 for everything after VC. A September
2026 dubbing paper uses the **logit** of the same number, which does not saturate, and checked it against human experts.

- **First experiment:** no new audio. Compute logit P(Polish) on the 20 clips from the r page with Whisper medium (already
  on the laptop), then with large-v3. Add a second measure: distance between the Edge source and its VC output in Whisper's
  middle encoder layers, taking the worst word rather than the average.
- **Keep:** Spearman ≥ 0.5 with the owner on the 20 clips **and** again on the new ratings from experiment 1. Many
  measures were already tried on the same ratings, so a good result on the old clips alone proves nothing.
- **Drop:** below 0.3 on either set. Then stay with blind pages.

## 1. Foreign pronunciation after voice conversion

### What the sources say about the three suspects

| Suspect | Verdict | Evidence |
|---|---|---|
| Training languages of the tokenizer | **most likely the main cause** | Chinese + English only [pub]. The authors claim it works for other languages but name Japanese and Korean, not Polish. |
| Training to recognise text (ASR) | **likely adds to it** | Edinburgh, March 2026: "accent information is substantially reduced by ASR supervision" [pub, [2601.19786](https://arxiv.org/pdf/2601.19786)]. Tested on English accents only. |
| Accent leaking from the English sample | **real, second cause** | Ours: r evidence 10.7 before VC, 7.8 with a clean Polish sample, 5.5 with the film sample [ours; this measure did not agree with the owner's ear]. In Chatterbox the sample enters three ways: voice embedding, its tokens, its spectrogram (read in the installed `s3gen/flow.py`). |
| 25 tokens per second too slow for a tapped r | **open** | No paper found that isolates the rate. A tapped r lasts about 20-30 ms and one token covers 40 ms, so it is plausible [est], and slowing the source did help a little [ours]. |

CosyVoice 3 has a newer tokenizer trained on 530,000 h with multilingual recognition [pub,
[2505.17589](https://arxiv.org/pdf/2505.17589)], but the model covers 9 languages without Polish and still runs at 25 Hz.
It would also need its own decoder. Not worth a slot now.

### Voice converters

**Seed-VC** ([repo](https://github.com/Plachtaa/seed-vc), GPL-3.0, archived by its author)
- An open issue is titled "How to fix the accent issue for languages containing the /r/ sound". The author's explanation:
  the training data lacks the source language, and the sample is in a different language
  ([#41](https://github.com/Plachtaa/seed-vc/issues/41)). A user adds that Spanish r and rr fail.
- A dubbing team with our exact setup (Azure TTS in Turkish, English sample) got "a weird accent" in both V1 and V2, V1
  being better ([#185](https://github.com/Plachtaa/seed-vc/issues/185)) [user]. So use V1.
- The author's advice for new languages is to fine-tune ([#111](https://github.com/Plachtaa/seed-vc/issues/111)). The README
  claims at least 1 utterance per speaker and 100 steps, 2 minutes on a T4. That claim is about learning a speaker, **not a
  language**; nobody reports how much data a language needs.
- English WER after conversion: Seed-VC 11.99, OpenVoice 15.46, first CosyVoice 18.98, untouched audio 8.02
  [pub, authors' [EVAL.md](https://github.com/Plachtaa/seed-vc/blob/51383ef/EVAL.md)].
- Hardware: 25M (`xlsr-tiny`) or 98M (`whisper-small`) parameters plus encoder and vocoder. Should fit the GTX 970 with
  `--fp16 False` [est]. GPL is fine for an external command, not for code inside lektor.

**The rest, and why not first**

| Converter | Reason |
|---|---|
| kNN-VC | Best on unseen languages in one test with 8 languages including Polish: WER 33.9 against 21.5 for untouched audio, all languages pooled [pub, [2310.08104](https://arxiv.org/pdf/2310.08104)]. But it builds the output from pieces of the sample, and the authors warn that a sample may lack the sounds Polish needs. The README says quality improves up to about 5 minutes of sample; we have 3-9 s. |
| FreeVC | Same test: WER 34.1 and a much weaker voice match (7.7 against 25.0, higher = closer). |
| LinearVC, Facto | Close relatives of kNN-VC (2025, Nov 2026). English evaluation only. Facto's features also come from WavLM. |
| Vevo / Vevo2 | Public models trained on 6 languages without Polish. CC-BY-NC, Vevo2 NC-ND. Vevo2 uses even fewer tokens (12.5 Hz). |
| FACodec | A codec with separate voice and content. Polish WER 5.22 after plain re-encoding, against 9.09 for SpeechTokenizer [pub, [FuseCodec](https://arxiv.org/pdf/2509.11425), Table 5]. That shows Polish can survive a codec; it is not a conversion result. |
| RVC | Needs training per voice; our 3-9 s is too little [est]. No Polish evidence found. |
| OpenVoice | Weaker than Seed-VC on English in Seed-VC's own test. No Polish evidence found. |

## 2. Polish TTS that clones the actor directly

| Model | Polish WER (untouched human audio 5.12) | Polish intelligibility, listeners, 1-5 (human 4.22) | Voice match in Polish (human 0.726) |
|---|---|---|---|
| **X-Voice** stage 1 / stage 2 | 3.30 / 3.71 | **4.28 / 4.18** | 0.679 / 0.683 |
| OmniVoice | **3.06** | not tested | **0.713** |
| Fish Audio S2 | 6.12 | 3.20 | 0.657 |
| MOSS-TTS | 8.92 | 3.08 | 0.688 |

All from the X-Voice paper [pub by its authors, [2605.05611](https://arxiv.org/pdf/2605.05611), Tables 5-6], with Polish samples
speaking Polish. **English sample to Polish speech was not published for any of them.**

**X-Voice** ([repo](https://github.com/sunnyxrxrx/X-Voice), [weights](https://huggingface.co/XRXRX/X-Voice))
- **Accent:** it adds the language at two levels and strengthens text and voice separately. On English to Chinese the
  language tags cut WER from 6.03 to 1.87 [pub, Table 8].
- **Independent support:** a paper about removing accents from four other models found nothing to remove in X-Voice (accent lost
  through a foreign sample: 0.00-0.33 points on a 1-5 scale, against 1.33 for OmniVoice) [pub,
  [2609.29123](https://arxiv.org/pdf/2609.29123); Korean to English]. A dubbing user reports native accent in the target language
  ([#3](https://github.com/sunnyxrxrx/X-Voice/issues/3)) [user].
- **Limits, from the author:** keep speed between 0.9 and 1.1; laughter and heavy emphasis are not guaranteed to carry over.
  Sample plus output should stay under about 22 s ([#5](https://github.com/sunnyxrxrx/X-Voice/issues/5)).
- **Licence:** code MIT, weights CC-BY-NC. Fine for private use, not for a product.
- **Hardware:** weights 1.36 GB + 0.21 GB for the length predictor. The code picks fp32 by itself on cards older than Volta, so it should
  fit the GTX 970 [est]. Published speed: 0.073 s per second of audio on an RTX 4090. With the 4-10x rule from
  `tts-landscape.md`, about 0.3-0.7 on the 970 [est]. Use the cu126 build of torch, because the README's cu128 does not
  support Maxwell. An unofficial [C++ port](https://github.com/bluryar/X-Voice.cpp) also runs on CPU; speed not published.
- **Trap 1: do not run `prepare_ipa.sh`.** It runs as root and deletes the system's espeak-ng libraries and data before installing its own.
  Build the pinned commit (`b0b605c8…`) into a private folder instead.
- **Trap 2: the espeak-ng version matters.** A different version raised Korean WER from about 2 to 12
  ([#9](https://github.com/sunnyxrxrx/X-Voice/issues/9)) [pub].

**OmniVoice with accent subtraction.** The same accent paper removes the accent while generating, without training: 3.51 to
4.28 on a 1-5 scale, against 4.33 with no sample at all (Korean to English). It keeps two thirds of the voice similarity
that simply weakening the sample would lose. The cost is some likeness: 0.43 to 0.29. The code "will be released"; I did not
find it. Weights are NC and too big for the 970 (`tts-landscape.md` 2.11). Second choice, on a rented or borrowed GPU.

**Chatterbox Multilingual.** The newest checkpoint (V3) got worse in Swedish, Danish and Finnish, and the launch one
(`t3_23lang`) reads them correctly ([#584](https://github.com/resemble-ai/chatterbox/issues/584)) [user, with measurements].
Nobody tested Polish there. Polish users complain of an English accent
([#311](https://github.com/resemble-ai/chatterbox/issues/311), [#286](https://github.com/resemble-ai/chatterbox/issues/286)).
Worth one line with the old checkpoint, no more.

**Netflix** published a training recipe that lowers a perceived accent from 4.3 to 0.5 on a 0-5 scale (20 native listeners, Spanish
to English, F5-TTS) [pub, [2610.07524](https://arxiv.org/pdf/2610.07524)]. It needed about 21M utterances of private data and
releases no model. The useful lesson: the version with the strongest accent also scored the **highest** voice similarity.
Do not choose models by similarity score.

**ElevenLabs** says the same about its own product: a higher "cloning strength" can carry over more of the original accent
[vendor, [docs](https://elevenlabs.io/docs/capabilities/dubbing)]. The trade-off is general, not a fault of our chain.

## 3. The actor's intent in Polish melody

- **Copying the actor's melody directly did not work for Amazon either.** In a dubbing test (English to Spanish, 25 native
  listeners), plain transfer from film audio scored below neutral delivery. It won only after noise was modelled
  separately or clean training data was added, and then closed 11.2 % of the gap to human dubbers [pub,
  [2306.11658](https://arxiv.org/pdf/2306.11658)]. The transferred part was a learned style, not a pitch curve. This fits our
  3.8 for the actor's contour against 4.5 for Edge.
- **Emphasis: mark the word, let the TTS say it.** StressTransfer has an LLM carry emphasis into tags on the translated
  words, then a controllable TTS speaks them: 46.0 % of sentences correct, against 41.3 for GPT-4o-audio and 11.0 for
  SeamlessExpressive (English to Chinese, 4 raters) [pub, [2510.13194](https://arxiv.org/pdf/2510.13194)]. Even the best
  system misses more than half.
- **Real dubbers follow the voice, not the clock.** In 319.57 h of professional dubs, actors would rather break timing than
  change their speaking rate, and the original audio influences the dub beyond the words [pub,
  [2212.12137](https://arxiv.org/pdf/2212.12137)].
- **What to do:** keep Edge's melody (or X-Voice's) as the base. Carry over only the emphasised word, question or statement,
  and overall energy. The word order in the translation is the cheapest tool: put the stressed word last, where Polish
  naturally places it [est]. Stop working on full contour scores until pronunciation is fixed.
- **Emotion:** the simplest route is the actor's own line as the sample. Experiment 1 tests it. No small open model with
  verified Polish emotion control was found.

## 4. Pauses, line ends, fixed style

- edge-tts accepts no custom SSML (`tts-polish-candidates.md`), so this cannot be fixed inside Edge. X-Voice's
  `fix_duration` sets the length, and there is no helper word to cut off.
- Amazon's method first splits the translation into phrases matching the actor's phrases and pauses, and relaxes this when
  the mouth is off screen; viewers preferred the relaxed version [pub, [2204.02530](https://arxiv.org/pdf/2204.02530)]. For us: synthesise each
  phrase separately and place our own silence between them. We already have the actor's pauses from Whisper.
- If Edge stays: cut at the quietest point after the last word, not at the word timestamp, and add a short fade [est].

## 5. An automatic judge

| Judge | Published agreement with people | What it means for us |
|---|---|---|
| Whisper large-v3, logit P(language) | Spearman 0.59 with experts on 154 sentences by Mandarin speakers; separates them from natives, AUC 0.995 [pub, 2609.29123] | **Experiment 3.** Runs on the laptop. Learners' English, not VC faults in Polish. |
| Gemini 2.5 Pro as an accent judge | 0.74 on the same 154 sentences; AUC 0.97 [pub, same paper] | Best number found, but sends audio to a paid cloud service. Owner's decision. |
| Distance between sounds (PPG), formants | Edinburgh, October 2026: at most 0.22 per word fragment. For whole lines PPG gets 0.22, a dialect model (Voxlect) 0.46 [pub, [2610.37912](https://arxiv.org/pdf/2610.37912)] | Weak. Taking the **worst** spot beat the average on every measure, so do that. |
| SpeechJudge (open, 7B) | 77.2 % of pairs, against under 70 % for Gemini 2.5 Flash [pub, [2511.07931](https://arxiv.org/pdf/2511.07931)] | Card lists English and Chinese only, CC-BY-NC, too big for our machines. |
| Pronunciation scoring (GOP) | no Polish result found | Our r evidence is this kind of measure and failed (-0.18). |

- **Correction to `naturalness.md`:** there **is** a check on Polish. UTMOS ranked 15 Polish systems with Spearman 0.843;
  NISQA-TTS got only 0.336 [pub, [2509.04830](https://arxiv.org/pdf/2509.04830), Table II]. So drop NISQA as the "next
  candidate". The result is about ranking whole systems, so it does not contradict our 7 of 13 on single pairs.
- A June 2026 study of 1,248 translation setups also found that naturalness predictors alone do not predict what
  listeners prefer [pub, [2606.03241](https://arxiv.org/pdf/2606.03241)].
- With 20-30 ratings, a correlation of 0.4 can easily be chance. Collecting 10 more ratings per page is worth more than a
  new metric [est].

## 6. Short, noisy film samples

- **3 s may be enough.** X-Voice's author recommends 3-8 s, Seed-VC accepts 1-30 s [pub]. Quality of the sample matters more than
  length [est].
- **Sidon** ([repo](https://github.com/sarulab-speech/Sidon), MIT, about 1 GB) rebuilds noisy speech as clean 48 kHz audio and was
  trained on noise, narrow bandwidth and clipping, which is what old film has. Voice similarity to the input 0.971, but WER rose slightly
  (0.040 to 0.045) [pub, [2509.17052](https://arxiv.org/pdf/2509.17052), clean English]. No test on old film. Should run on
  the laptop CPU for a few samples [est]; the repo has CPU files.
- **Caution:** cleaning the sample can remove part of the voice. A Microsoft paper found that training a model to tolerate
  noise beats cleaning the sample first [pub, abstract only, [2406.05699](https://arxiv.org/abs/2406.05699)]. X-Voice cleans
  samples with DeepFilterNet by default in its examples, so test it on and off.
- **Test:** the same X-Voice lines with the sample raw, after Demucs, and after Demucs + Sidon. Only if experiment 1 succeeds.
- For the actor with 2.9 s: join several short lines from the same scene before trying any "extension" by synthesis. Our
  Polish sample made from our own outputs already helped less than slowing the source [ours].

## Candidates at a glance

"Effort" is what a first test needs: **S** = script on installed tools, **M** = new environment plus about 1-3 GB of downloads,
**L** = training or a bigger GPU. Hardware columns are estimates unless noted in the text.

| Candidate | Weakness | Polish evidence | Licence | Laptop CPU | GTX 970 | Effort |
|---|---|---|---|---|---|---|
| [X-Voice](https://github.com/sunnyxrxrx/X-Voice) | pronunciation, pauses, short samples; partly melody | WER 3.30, listeners 4.28 of 5 | weights CC-BY-NC | slow | yes, fp32 | M |
| [Seed-VC V1](https://github.com/Plachtaa/seed-vc) | pronunciation | none; Turkish and Spanish complaints | GPL-3.0 | slow | yes, fp32 | M; fine-tune L |
| Whisper language logit | judge | ours: spots strong accents only | MIT | yes | yes | S |
| Tokenizer control (Marek to Marek) | pronunciation (diagnosis) | n/a | n/a | slow | yes | S |
| [Sidon](https://github.com/sarulab-speech/Sidon) | noisy samples | none found; trained on a 102-language set | MIT | yes | yes | M |
| Emphasis tags + word order | melody | none | n/a | yes | n/a | S |
| [Chatterbox `t3_23lang`](https://github.com/resemble-ai/chatterbox/issues/584) | pronunciation | none | MIT | very slow [ours] | yes | S |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) + [accent subtraction](https://arxiv.org/pdf/2609.29123) | pronunciation | WER 3.06 without the subtraction | weights CC-BY-NC | no | no | L |
| [kNN-VC](https://github.com/bshall/knn-vc) | pronunciation | in a pooled 8-language test | see repo | slow | yes | M, but too little sample |

## Not verified

- X-Voice, or any model here, with an **English sample speaking Polish**: no published number. This is the main unknown.
- Speed and memory of X-Voice and Seed-VC on our hardware.
- How much Polish data Seed-VC needs before its r improves.
- Whether 25 Hz itself loses the tapped r.
- Whether the Polish voice in Chatterbox V3 got worse, as the Scandinavian ones did.
- Which languages Chatterbox's own decoder was trained on: not found.
- ElevenLabs' claims about keeping emotion and timing: vendor text only.
- The Microsoft PDF returned HTTP 403, so only the arXiv abstract was read.
