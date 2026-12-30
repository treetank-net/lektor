# What tells the ear which word carries a sentence (2026-12-30)

Asked by the owner (14:36): find out how to get better melody and stress; use Dulska, Polish against Polish.

## Question and method (`bench/main_word.py`)
An LLM read passages of two plays (Dulska 450 sentences, Rozmowy 150) and named, from the text alone, the word which should stand out.
Then the sound of the actresses was measured word by word. 583 sentences of 4 to 14 words could be used.
Share of sentences where the cue's first choice is the LLM's word; higher = better; [95 % interval].

**Is the LLM's choice of the word sure?** No: two models (Sonnet, Opus) name the same word in .55 of 144 sentences. So often more than one word can carry a line
(the owner about "dawno": "would not stress it, but it sounds good"). An order of stress is a proposal, and missing it by one likely word is not a gross fault.

**Which cue?** Control: only content words inside a phrase compete (the last word is long and followed by a pause anyway).

| cue | Dulska (150) | Rozmowy (57) |
|---|---|---|
| chance | .34 | .31 |
| height of the stressed vowel against the sentence's fall | .38 [.30 .45] | .32 [.21 .44] |
| fall after it | .37 | .39 |
| loudness | .44 [.37 .52] | .28 |
| length of the vowel | .41 | .40 |
| **length of the consonants which open the stressed syllable** | **.48 [.40 .56]** | .40 [.28 .53] |
| **movement of pitch inside the word** | **.44 [.36 .51]** | **.53 [.40 .65]** |
| all cues, weights learned on other acts / on the other play | .51 [.42 .59] | .44 [.32 .56] |
| the weights of `detect.py`, set by hand | .44 | .33 [.23 .46] |

Together, weight [95 %]: opening consonant .66 [.29 1.07], movement inside the word .65 [.26 1.10], length of the vowel .39 [.06 .72], loudness .27 [-.04 .58], **height -.02 [-.22 .15]**.

- The labels are one LLM's opinion, so all numbers are pulled down towards chance; differences between cues count, not their size. Long and rare words may help the length cues; not checked.
- Agrees with [Łukaszewicz & Łukaszewicz 2024](https://www.isca-archive.org/speechprosody_2024/lukaszewicz24b_speechprosody.pdf) (the opening consonant of a stressed syllable is longer, most of all in contrast) and with the owner's "wwww" and "nnnn" in "powinna" (25 December).
- **Our program did the opposite of both**: `direct.py` marked stress ONLY by whether the stressed syllable is the highest, and its correction had lost the longer consonants of the golden recipe (they lived in `auto_stress.py`).

## Generators seen on the way (nothing run)
- [OGG TTS](https://huggingface.co/FashionFlora/ogg-tts): 0.8B, Polish among 8 languages, 24 tags in the text (emotion, [slowly], [pause]) and the neighbouring lines as context; preview, its card calls the tags "still weak"; weights "for research". The only new one with Polish AND orders in the text. Needs OmniVoice's code; memory not stated.
- [WordVoice](https://huggingface.co/XXH333/WordVoice-base-0.5B): height, length, loudness and pause per word, which is what we want, but Chinese and English only. [WhiStress](https://pages.cs.huji.ac.il/adiyoss-lab/whistress): finds the stressed word, English only.

## The same cues read by our own tools (`bench/ear.py`), 14:50-15:10
209 sentences of the plays, stressed-word candidates inside a phrase, chance .33, higher = better: movement .45, vowel .40, slow word .40, opening consonant .36 (its lead above does not repeat
with borders taken from the spectrum), height .35, hand weights of `detect.py` .38, weights learned on the other play .43 [.36 .50].
On the 16 clips where the OWNER named the stressed word: `ear.py` alone 10, `detect.py` 12, both added 13 (any weight from .5 to 2). So `clip_report.py` now adds both.
16 clips are few: 13 against 12 is no proof, only no harm.

## How big is a natural stress, and is ours too weak? (`bench/natural_size.py`)
Middle over sentences; Dulska and Rozmowy are the yardstick, not "more is better".

| | raw takes | after our correction | Dulska | Rozmowy |
|---|---|---|---|---|
| highest to lowest vowel, st | 6.0 | 7.2 | 9.0 | 10.1 |
| widest movement inside one word, st | 6.2 | 6.2 | 8.0 | 8.9 |
| highest stressed vowel over the sentence's fall, st | 2.0 | 2.8 | 2.5 | 3.2 |
| longest opening consonant, times the usual | 2.0 | 2.0 | 2.2 | 2.1 |
| movement inside a vowel, st | 1.1 | 1.4 | 1.6 | 1.6 |

**The stress is strong enough; the melody as a whole and inside words is too narrow.**
Widening it by our own tool (SWELL 1.3 with ONSET 1.35 in `direct.py`, 25 lines) gives little: 7.4 -> 7.9 st, movement in a vowel 1.0 -> 1.1, no more damage. Not heard by the owner.

## Where a lively melody comes from: the sample and the choice (`bench/liveliness.py`)
Number: 5th to 95th percentile of the pitch, semitones, no text needed. Plays, 152 sentences: a tenth is under 5.5, middle 10-11.6.

| sample given to the generator (3 lines, 3-4 takes each) | middle |
|---|---|
| the speaker's constant sample | 6.0 |
| this very line from a first pass, already in Polish ("two passes") | 7.8 |
| bank of Polish lines from a first pass | 8.4 |
| **ends with the actor's own line** | **12.3** |

- Three lines are few, but nearly every own-line take is above the middle of the constant sample.
- The voice does not suffer: likeness to the actor's constant sample (3D-Speaker cosine, higher = closer; another actor of the film .22) is .34 for own-line takes, .30 for the constant sample, 9-12 takes each.
- 123 raw takes of the first scene: a third under 5.5 (natural: a tenth). The liveliest take of each line has a middle of 10.5, i.e. natural.
- **The choice made it worse**: chosen 6.1, all candidates 7.6; the marks "fit" and "clean" prefer calm takes (correlation with fit -.26).
- The owner's old blind choices: the chosen clip was livelier by .4-1.7 st on average, but "take the liveliest" names their choice hardly above chance (6 of 14, 6 of 14, 4 of 8, 6 of 13).
  So liveliness only takes flat clips away, it does not find the best one.

Built in: weight .4 in the choice (`scene_script.choose`; simulated on 47 lines: under 5.5 17 -> 10, total mark .554 -> .534); the best four versions of a line are measured as they sound (`clip_report.listen`: a wrong tempo,
a lost stress or a hole lowers the mark) BEFORE one is taken; every line gets one take with the actor's own line in the sample, slow and acted lines get it in every round.

## Read about, not used
[SpeechJudge](https://arxiv.org/abs/2511.07931): a judge of naturalness trained on people's choices, on a 7B model; too big for the card at home, no Polish claimed in what was read.
[No Verifiable Reward for Prosody](https://arxiv.org/abs/2509.18531): choosing by intelligibility alone makes the melody monotonous; the same thing as our choice did; a few hundred human pairs per round repaired it.

## Our clips stress the END of the sentence (15:35)
Share of sentences whose last content word stands out most (detect.py + ear.py), single sentences with three or more content words:
plays 24 % of 68 (by chance 24 %); raw takes of the first scene 36 % of 64 (chance 23 %); after our correction 39 %. The takes repeat the same lines, so this is a hint, not a proof.
It was first taken for a fault of the measure (a last word is longer and falls); the plays show it is not.
So the generator tends to "dawno cię nie widziałam w KOŚCIELE", and our correction does not take it away.

## Stress ordered BEFORE the take is said (trial running, `bench/ipa_stress.py`)
X-Voice reads phonetic text WITH stress marks (vocab has ˈ and ˌ, trained with them); espeak puts a full mark on nearly every word: all words equal. New item fields in `xvoice_run.py`: `stress` = words,
`how` = low (the other words get the secondary mark) / none (no mark) / long (none + the ordered word's vowel marked long). Nothing about this was in our notes; the web search found no one describing it for the F5 family
(the original [F5-TTS](https://arxiv.org/abs/2410.06885) reads letters, so it has no such marks). Trial: 5 lines, 3 seeds, 16 steps, on the laptop (`venv/xvcpu`), `out/accent_try`.

First result (16:26, 5 lines, one seed, 16 steps, marks taken off the other words against the usual input). Number: the ordered word's stand-out minus the strongest other word's; higher = better, over 0 = it stands out most.

| line, ordered word | usual | marks only on the ordered word |
|---|---|---|
| siebie | -1.9 | -0.3 |
| sensu | -3.2 | -1.3 |
| idą | +0.2 | +0.9 |
| nikogo | +5.6 | +5.8 |
| dawno | +0.1 | -0.1 |

Four of five better, by 1.0 on average, but no line which missed its word now hits it, and the melody stays nearly the same with the same seed. Five pairs prove nothing. NOT built in.
Tonight on jmpc (timer `lektor-accent`): 75 takes, 3 seeds, 32 steps, also with the ordered vowel marked long and with a stronger pull towards the text (cfg2 6.5). Read with the margin above.
