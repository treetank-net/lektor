# Who else controls stress, and what we can take (2026-12-28)

Search asked by the owner. Five web searches, seven papers or model cards opened (some in part). Nothing here was run by us.

| Work | What it does | Polish | Use for us |
|---|---|---|---|
| [Łukaszewicz & Łukaszewicz, Speech Prosody 2024](https://www.isca-archive.org/speechprosody_2024/lukaszewicz24b_speechprosody.pdf) | Measures 1728 consonants: the consonant that OPENS a stressed Polish syllable is longer, most of all under contrastive focus; so is the vowel | yes (Warsaw) | Agrees with the owner's "wwww". A source of natural sizes for our stretches |
| [Łukaszewicz 2018](https://doi.org/10.1017/s0952675717000392) | Secondary stress in Polish is carried by consonant length, not by the vowel ("consonantal rhythm", idea of Dłuska 1932) | yes | the same |
| [WordVoice, July 2026](https://arxiv.org/abs/2607.06461), [weights, Apache-2.0](https://huggingface.co/botp/WordVoice-base-0.5B) | Per word: duration, pause (5 levels), energy, pitch, shape of melody (flat, rise, fall, peak, valley...). Can be set by hand | no (zh, en) | The notation is nearly ours. Training needed 4.7k h of annotated speech |
| [MAGIC-TTS, April 2026](https://arxiv.org/html/2604.21164) | F5-TTS configuration with length of every token and pause given in frames; error 10.6 ms | no (zh, en), no code found | Closest to X-Voice (F5 family): shows that such control can be trained into it |
| [StressTransfer, Oct 2025](https://arxiv.org/html/2510.13194v1) | An LLM carries the stressed word over to the translation, TTS gets a tag | no (en to zh) | Answers "WHICH word", which our automat still gets by hand |
| [ProMoNet](https://github.com/maxrmorrison/promonet) ([paper](https://arxiv.org/pdf/2407.05471)), MIT | Neural replacement of PSOLA: pitch, loudness, periodicity, sounds. Pitch shift by 6 st rated 68.9 against 61.1 for TD-PSOLA and 45.0 for WORLD (0-100, higher is better, 35 listeners); stretching 64.0 against 63.3, no significant difference | not stated | May remove the metallic sound. Needs adaptation to every new voice |
| [No Verifiable Reward for Prosody](https://arxiv.org/html/2509.18531v2) | Optimising automatic scores gives monotone speech; about 200 human A/B pairs per round do better | no (Korean) | Same lesson as our first days: measures were blind to melody |

None of them does the whole of what we do for Polish: this was not an exhaustive search, so "nobody" would be too strong.
