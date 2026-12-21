# Polish TTS candidates beyond what we tested (2026-12-22)

Web research only, all sources checked **2026-12-22**: nothing was installed, downloaded or run, apart from one
`edge-tts --list-voices` call with the existing bench venv. It complements `notes/tts-landscape.md` (2026-12-21),
which has more detail on hardware, servers and duration control. This note answers one narrower question: **which
model gives natural Polish pronunciation with lively intonation**? Its output then goes through Chatterbox VC for
timbre, so cloning is a bonus, not a requirement.

Baseline from our own listening: Edge `pl-PL-MarekNeural`/`ZofiaNeural` are best on pronunciation. Supertonic 3 is
good but sometimes worse than Edge. Piper pl is robotic. Chatterbox Multilingual with an English reference has a
foreign accent (dental "ł"). Pocket TTS was also tested. Paid instruction-cloud TTS is out of scope.

Conventions: **published** = stated at the link (usually by the authors). **est.** = my estimate, with the reasoning
given. "N× real time" = 1/RTF.

## Summary table

| Candidate | Polish | Polish quality evidence | Cloning | Licence (commercial?) | Size | Laptop CPU / GTX 970 4 GB | Link |
|---|---|---|---|---|---|---|---|
| **Canora Polish** (Kokoro-82M / StyleTTS2 fine-tune, EmpirioLabs) | **dedicated**, 2 voices (zofia, jakub) | published (authors, 200 unseen sentences): WER 2.25 % / 1.15 %, **UTMOS 4.04 / 4.10**; Piper gosia 3.47, darkman 3.40, mc_speech 3.18. int8 ONNX: UTMOS 3.55 / 3.67. No listening test. | no | **Apache-2.0, commercial OK** | 82M; int8 ONNX 115 MB | published: **3.2–3.7× real time on 4 threads of an EPYC 7452** (PyTorch, ONNX fp32, int8). est.: about real time ×2–3 on the laptop. GPU not needed | [card](https://huggingface.co/empiriolabsai/canora-polish) (`kokoro-polish` shows the same card) |
| **Edge "Multilingual" voices** (Ava, Andrew, Emma, Brian, William, Hyunsu) | official per Microsoft: pl-PL in their language list | none for Polish. A Microsoft Q&A user reports wrong language detection on single foreign words with Andrew and Ava | no | same unclear terms as Edge (personal use) | cloud | online | [MS blog](https://techcommunity.microsoft.com/t5/ai-azure-ai-services-blog/introducing-more-multilingual-ai-voices-optimized-for/ba-p/4012832), [Q&A](https://learn.microsoft.com/en-us/answers/questions/1663230/ssml-using-(lang-xml-lang-)-within-a-multilingual) |
| XTTS-v2 (Coqui) | official (1 of 17) | ISD 2026 paper uses it as "local state-of-the-art baseline" (and beats it). A hobbyist fine-tune "basically tied" with stock (Whisper WER). No MOS | **yes** (6 s), accent follows the reference | **CPML, non-commercial**; Coqui is gone, so no licence can be bought | ~0.47–0.52B | third party: 4 GB "minimum"; ~6 GB peak fp16 in one vendor test. est.: fits fp32 on the 970 for short cues; CPU slow | [HF](https://huggingface.co/coqui/XTTS-v2), [hobbyist log](https://kwikiel.github.io/new-model-every-day/day-01.html) |
| F5-TTS "Marek" Polish (Sticzu) | fine-tune, 1 male voice | samples only (5 literary texts, no metrics). Trained on **~60 min**, 1,845 clips, RTX 4060 | yes (ref + transcript) | card says MIT. **Caveat:** upstream F5 *weights* are CC-BY-NC (code MIT), so commercial use is doubtful | 336M | est.: fits the 970 in fp32 (~1.3 GB weights); CPU slow (32-step flow) | [card](https://huggingface.co/Sticzu/marek-f5tts-polish) |
| F5-TTS EN/DE/PL (Gregniuki) | fine-tune | a user reports "not using Polish accents" | yes | CC-BY-NC-4.0 | 336M | as above | [card](https://huggingface.co/Gregniuki/F5-tts_English_German_Polish), [discussion](https://huggingface.co/Gregniuki/F5-tts_English_German_Polish/discussions/1) |
| F5-TTS Polish (PJATK, ISD 2026 paper) | fine-tune (includes a pro studio corpus with Piotr Fronczewski) | paper claims it beats XTTS-v2 on UTMOS, WER and MUSHRA (values not on the abstract page) | yes | **no weights or code released** | 336M | n/a | [abstract](https://aisel.aisnet.org/isd2014/proceedings2026/datascience/6), [PDF](https://aisel.aisnet.org/cgi/viewcontent.cgi?article=1835&context=isd2014) |
| VoxPolska V1 (Orpheus 3B Polish, GGUF) | fine-tune, voice "tara" trained on **mc_speech** (24k pairs; same speaker as Piper mc_speech) | only claims ("natural intonation"), no metrics | not mentioned | Apache-2.0 (card); the Llama 3.2 base licence also applies | 3B; Q4_K_M 2.09 GB, Q8 3.52 GB | est.: Q4 fits the 970 under llama.cpp CUDA. Orpheus needs ~85 tokens/s for real time, so est. RTF ~2–3 on the 970 and ~6+ on the laptop | [card](https://huggingface.co/salihfurkaan/VoxPolska-V1-GGUF) |
| OuteTTS 1.0 0.6B (Qwen3-based) | official (trained language) | none for Polish | yes (~10 s) | **Apache-2.0** | 0.6B | est.: fits the 970 (fp32 ~2.4 GB) or llama.cpp; 150 tokens/s of audio, so slow on CPU | [card](https://huggingface.co/OuteAI/OuteTTS-1.0-0.6B) |
| OuteTTS 1.0 1B (Llama-based) | official, "moderate training data" tier | none | yes | CC-BY-NC-SA-4.0 + Llama 3.2 | 1B; GGUF | est.: 970 via GGUF; slow | [card](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B) |
| Llasa-1B-Multilingual | official via MLS-pl | none | yes (16 kHz prompt) | CC-BY-NC-4.0 | "1B" (card metadata says 2B) | est.: borderline on the 970 | [card](https://huggingface.co/HKUSTAudio/Llasa-1B-Multilingual) |
| Llasa-1B Polish (GameRuiner) | fine-tune on Common Voice pl (BIGOS) | none; 10 downloads/month | not stated | card says Apache-2.0, but the base is CC-BY-NC | 1B | as above | [card](https://huggingface.co/GameRuiner/Llasa-1B-Multilingual-Polish) |
| Fish OpenAudio S1-mini | official ("Polish (pl)", 1 of 13) | none for Polish (English WER 1.1 %); 66 emotion/tone markers | yes | CC-BY-NC-SA-4.0 | 0.5B | est.: might fit the 970; untested | [card](https://huggingface.co/fishaudio/openaudio-s1-mini) |
| OmniVoice (k2-fsa) | official, 912 h pl | vendor-side Polish test: "Excellent" vs Chatterbox "Good", no method | yes | **CC-BY-NC** weights | ~0.6B+ | published: 5.6 GB peak fp16 on an RTX 5090. est.: too big for the 970 in fp32 | [report](https://fieldreports.pages.dev/omnivoice-vs-chatterbox/index.html) |
| Meta MMS-TTS pol | official, 1 voice | WER 12.2 % (neutts card); VITS on Bible readings, so expect flat prosody (est.) | no | CC-BY-NC-4.0 | 36M | CPU, 55× real time (AMD GPU, neutts card) | [HF](https://huggingface.co/facebook/mms-tts-pol) |
| Kokoro-82M (official) | **none**. Polish exists only as fine-tunes (Canora; Software Mansion's ExecuTorch KOKORO_POLISH, docs now 404) | – | no | Apache-2.0 | 82M | – | [HF](https://huggingface.co/hexgrad/Kokoro-82M) |
| Zonos v0.1 | **none** (en, ja, zh, fr, de) | – | yes | Apache-2.0 | ~2B; needs RTX 30xx+, 6 GB | no | [card](https://huggingface.co/Zyphra/Zonos-v0.1-transformer) |
| Higgs Audio v2 | not confirmed ("4 languages", unnamed) | – | yes | "other" | 6B bf16 | no | [card](https://huggingface.co/bosonai/higgs-audio-v2-generation-3B-base) |
| MaskGCT | **none** (trained on en + zh Emilia) | – | yes | CC-BY-NC-4.0 | – | – | [card](https://huggingface.co/amphion/MaskGCT) |
| CosyVoice 2/3, IndexTTS2, Orpheus (official), Qwen3-TTS | **none** (see landscape §3) | – | – | – | – | – | `notes/tts-landscape.md` §3 |
| VoxCPM 1.5 / VoxCPM2 | 1.5: zh/en only. 2: Polish, WER 5.0 % / 1.14 % | – | yes | Apache-2.0 | 0.8B / 2B | 2: ~8 GB, so not the 970 | [1.5](https://huggingface.co/openbmb/VoxCPM1.5), landscape §2.12 |
| FireRedTTS3 | official; best published Polish WER (1.22 % authors, 4.5 % third party) | – | yes | Apache-2.0 | 2.1B | not the 970 (est.) | landscape §2.13 |

Polish projects searched and found irrelevant or unverifiable: nothing TTS-related in the Bielik ecosystem, no
Polish StyleTTS2 fine-tune other than Canora (which is StyleTTS2-family through Kokoro), only early-stage SpeechT5
fine-tunes, and a Matcha-TTS Polish robot model announced on LinkedIn whose Hugging Face page could not be found.

## Edge / Azure: what edge-tts actually exposes (measured today)

- `edge-tts --list-voices` (edge-tts in `~/.cache/lektor-bench/venv/edge`, 2026-12-22): 311 voices. **Polish:
  only `pl-PL-MarekNeural` and `pl-PL-ZofiaNeural`.** Multilingual voices: `en-US-{Andrew,Ava,Brian,Emma}MultilingualNeural`,
  `en-AU-WilliamMultilingualNeural`, `ko-KR-HyunsuMultilingualNeural`.
- Azure itself now also has `pl-PL-AgnieszkaNeural`, `pl-PL-Agnieszka:DragonLatestNeural` (multilingual) and preview
  HD voices `pl-PL-Harper:MAI-Voice-2.1` (styles: narrator, audiobook, …) and `pl-PL-Grant:MAI-Voice-2.1`
  ([language support](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts)).
  **None of them is reachable through edge-tts**, and Azure keys are ruled out.
- Microsoft says the Multilingual voices "auto-detect the language of the input text" without SSML, and lists pl-PL
  for Ava/Andrew/Emma/Brian. edge-tts does not accept custom SSML, so a `<lang xml:lang="pl-PL">` hint is impossible;
  short cues could be misdetected (est., from the Q&A report). Their Conversation/Copilot style is livelier than
  Marek's. Whether their Polish sounds native is **not verified**. It is a 5-minute test.

## Other free online options

- **Google Translate TTS** (`gTTS`, unofficial endpoint): has Polish, one voice, no rate control beyond "slow". Its
  quality was not checked today and is generally considered below Edge neural (est.). Not worth a slot.
- **Gemini TTS** (`gemini-2.5-flash-tts`, `gemini-3.1-flash-tts-preview`, …): pl-PL is **GA** and it takes style
  prompts ([docs](https://docs.cloud.google.com/text-to-speech/docs/gemini-tts)). The free AI Studio quota is
  undocumented; forum users report about 10 requests per day
  ([forum](https://discuss.ai.google.dev/t/gemini-lies-about-free-tier-quota-limits-sudden-resource-exhausted-blockers-on-tts-models/177531)).
  A film has 1,000+ cues, and beyond the free quota it is paid instruction TTS, so it is ruled out. It could still
  serve as a quality reference for a handful of lines.

## Ranked shortlist (what to try next)

1. **Canora Polish (Kokoro-82M fine-tune).** The only new candidate with published Polish naturalness numbers: UTMOS
   ~4.1 against ~3.4 for the Piper voices we found robotic, with low WER. Apache-2.0, CPU-only at ~3× real time
   (published, EPYC 4 threads), ONNX/int8 and transformers.js. Kokoro's `speed` should carry over (est.), which
   helps slot fitting. It has no cloning, which does not matter because Chatterbox VC does the timbre. Setup needs
   espeak-ng plus the card's `g2p_pl.py`. Caveats: authors' own numbers, and the int8 export loses ~0.4 UTMOS, so
   use fp32.
2. **Edge Multilingual voices (Andrew, Brian, Ava, Emma).** Zero setup, same service as our favourite. Test whether
   their Polish is native and whether the conversational style beats Marek's "reading" intonation. Risk: language
   misdetection on short cues, and an accent.
3. **XTTS-v2 on the GTX 970, with a Polish reference clip** (e.g. an Edge or Canora line, or the actor's line only
   after VC). Official Polish and the accepted local baseline in the Polish literature. Its accent follows the
   reference, so it might fix the Chatterbox-style accent problem. Non-commercial (CPML), so research only.
4. **F5-TTS "Marek" (Sticzu).** A Polish-trained cloning model that fits the 970. Only 60 min of fine-tune data, so
   listen to the five samples before spending a night on it. The licence is ambiguous (base weights CC-BY-NC).
5. **VoxPolska (Orpheus 3B, Q4 GGUF).** The only Polish-trained LLM-style TTS that fits 4 GB. Orpheus is known for
   lively prosody in English; whether that carries over to Polish is unverified. Its voice is mc_speech, which VC
   would replace anyway. Probably slower than real time on the 970 (est.), so batch only.

Not shortlisted: OuteTTS 0.6B (Apache-2.0, Polish trained, but no Polish evidence; try only if 4–5 fail), and
OmniVoice, VoxCPM2 and FireRedTTS3 (best published Polish, but too big for 4 GB Maxwell). Everything else has no
Polish or a non-commercial licence without any quality signal.
