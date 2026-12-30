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
