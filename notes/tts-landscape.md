# Polish-capable TTS landscape (December 2026)

Plan item D. Web research only, done 2026-12-21: nothing was installed, run or downloaded. Every claim has a link.
Where a fact could not be checked, the text says so. Nothing in this file is **measured** yet: our own numbers will go
in `notes/bench.md` (items E and F).

## How to read the numbers

- **published** = the number appears at the linked source, measured on the hardware named there.
  **estimate** = our reasoning; the reasoning is given next to it. Treat every estimate as a hypothesis for the
  benchmarks.
- **RTF (real-time factor)** = synthesis time ÷ length of the audio produced. **Lower is better.** RTF 1.0 means one
  minute of speech takes one minute to make. RTF 0.2 means five times faster than real time. Some sources write
  "N× real time" instead; that is 1/RTF, so 43× real time = RTF 0.023.
- **What lektor needs.** Workload, **estimate**: a 100-minute film has roughly 1,000–1,500 subtitle cues, and the
  narrator speaks for something like 40–70 minutes of it. The duration-fit loop re-synthesises the cues that come out
  too long, perhaps 20–40 % of them. Batch time ≈ RTF × 50–90 minutes of synthesised audio. Example: RTF 0.2 →
  roughly 10–20 minutes per film; RTF 1.0 → roughly 1–1.5 hours. For **real-time playback** with the subtitle file
  known in advance, a sustained RTF clearly below 1 (say ≤ 0.5, leaving room for retries and the mixer) is the bar. The
  delay before the first line also matters, but the renderer can start a few cues ahead of playback, so it matters
  less.
- **WER (word error rate)** in Polish below comes from one third-party test: the synthesised audio was transcribed
  by a Polish speech recogniser and compared with the input text. Lower is better. It measures intelligibility, not
  naturalness. Reference point from the same test: studio recordings of a real person (mc_speech) score 3.7 %
  ([neutts-nano-polish card](https://huggingface.co/shefowl/neutts-nano-polish)).

## 1. Hardware constraints

### 1.1 GTX 970 (Maxwell, compute capability 5.2) and PyTorch

- **Which PyTorch wheels still run on sm_52 (published).** PyTorch's own build table for the 2.14.1 release builds the
  CUDA **12.6** wheels for compute capabilities `{50, 60, 70, 75, 80, 86, 90}`. The CUDA **13.0 / 13.2 / 13.4**
  wheels start at **75** (Turing)
  ([`.ci/manywheel/build_env_setup.py` at v2.14.1](https://github.com/pytorch/pytorch/blob/v2.14.1/.ci/manywheel/build_env_setup.py)).
  There is no `52` entry, but code built for 5.0 runs on 5.2. NVIDIA's rule: a cubin "is forward-compatible only with
  GPU architectures of the same major version number"
  ([Maxwell compatibility guide](https://docs.nvidia.com/cuda/maxwell-compatibility-guide/)). So **cu126 wheels run
  on the GTX 970; cu128, cu129 and cu13x wheels do not.**
- **CUDA 12.8/12.9 wheels dropped sm_50–sm_60 from PyTorch 2.8** (published, 2025-07-14,
  [dev-discuss](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)).
  In v2.12.0 the build script still says "Only 12.6 includes legacy Maxwell/Pascal/Volta"
  ([build_cuda.sh v2.12.0](https://github.com/pytorch/pytorch/blob/v2.12.0/.ci/manywheel/build_cuda.sh)).
- **PyTorch 2.14 is the last release with any CUDA 12.x wheel** (published, notice dated 2026-09-04,
  [dev-discuss](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)).
  From 2.15 on, Maxwell needs a source build with `TORCH_CUDA_ARCH_LIST` including 5.0 (or 5.2). The newest cu126 wheel
  in the index today is **torch 2.14.1** (checked in the
  [download.pytorch.org/whl/cu126/torch](https://download.pytorch.org/whl/cu126/torch/) listing on 2026-12-21). GitHub
  lists 2.15.0 (2026-10-28) and 2.16.0 (2026-12-17) as newer releases
  ([releases API](https://api.github.com/repos/pytorch/pytorch/releases)).
- **Driver:** NVIDIA says "The release 580 series will be the last to support GPUs based on the Maxwell, Pascal, and
  Volta architectures"
  ([NVIDIA Unix deprecation schedule, quoted](https://forums.developer.nvidia.com/t/unix-graphics-feature-deprecation-schedule/60588/13);
  [Tom's Hardware](https://www.tomshardware.com/pc-components/gpu-drivers/nvidia-to-axe-maxwell-pascal-and-volta-gpus-with-end-of-driver-support-580-series-drivers-will-be-the-last-to-support-gtx-900-and-1000-cards)).
  Driver 580 supports the CUDA 12.6 runtime the wheels ship, so the driver is not the limit; the wheel is.
- **Precision:** compute capability 5.2 has **no fast FP16 arithmetic** (FP16 is storage only; native FP16 maths
  starts at 5.3/Tegra and Pascal). Source: an NVIDIA forum answer
  ([forum](https://forums.developer.nvidia.com/t/16-bit-float-operations/37529)) and NVIDIA's
  [CUDA 7.5 features post](https://developer.nvidia.com/blog/parallelforall/new-features-cuda-7-5). **bf16** needs
  Ampere (8.0) for hardware support; on Maxwell PyTorch either refuses or emulates it slowly (**estimate**, not tested).
  Practical rule: anything that ships **bf16 weights or forces `.half()` / bf16 autocast must be switched to fp32**.
  That doubles VRAM against an fp16/bf16 figure.
- **Memory:** 4 GB, split **3.5 GB fast + 0.5 GB at about 1/7 speed**. FP32 throughput is **3.9 TFLOPS** at boost
  clock (published, [Wikipedia GeForce 900 table](https://en.wikipedia.org/wiki/GeForce_900_series)). For scale, an
  RTX 4090, where many RTFs below were measured, has about 82.6 TFLOPS of FP32 (NVIDIA's spec,
  [product page](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/); figure from memory, page not
  fetched for this note), roughly 21× more. Small
  autoregressive TTS at batch size 1 is limited more by memory bandwidth and kernel launches than by FLOPS, so the real
  slowdown is probably smaller. **Estimate:** 4–10× slower than a 4090 on the same fp32 code; to be measured (item F).
- **Other traps:** flash-attn, Triton and `torch.compile` do not support sm_52, so they must stay off (they are optional
  in every candidate checked). torchaudio entered maintenance in 2.9; `load`/`save` now go through TorchCodec
  ([torchaudio 2.9 docs](https://docs.pytorch.org/audio/2.9.0/torchaudio.html)). Older TTS repos pinned to cu121/cu124
  torch (2.3–2.6) still contain sm_50 and work, but are a dependency island. **Recommendation:** pin
  `torch==2.14.1+cu126` (or the version a project needs, from the cu126/cu121 index) in a separate venv or container
  per engine. That is exactly why engines should be external "codecs" behind HTTP.
- **Non-PyTorch routes on the 970:** ONNX Runtime CUDA EP, llama.cpp/ggml with **Vulkan** (Maxwell supports Vulkan
  with driver 580). NVIDIA's own ggml Chatterbox plugin officially requires compute capability 7.0+, though
  ([NVIGI model card](https://docs.nvidia.com/ace-for-games/chatterbox-tts/nvigi-chatterbox-model-card.html)).
  Whether community ggml TTS ports run on Maxwell is **not verified**.

### 1.2 Laptop i7-1265U with Iris Xe

- No CUDA. Usable routes: ONNX Runtime on CPU (Piper, sherpa-onnx, Kokoro-onnx, Supertonic), OpenVINO (pre-converted
  Kokoro exists: [OpenVINO/Kokoro-82M-int8-ov](https://huggingface.co/OpenVINO/Kokoro-82M-int8-ov); OuteTTS and
  Parler notebooks: [docs](https://docs.openvino.ai/2025/notebooks/parler-tts-text-to-speech-with-output.html)),
  ggml with Vulkan, and WebGPU in Chrome. No Polish model was found pre-converted for OpenVINO.
- The i7-1265U is a 15 W chip with 2 performance cores and 8 efficiency cores. **Estimate:** sustained CPU throughput is a
  fraction of a desktop i7-6700 under long batch jobs because of thermal limits; measure in item E.

### 1.3 "Typical users' PCs"

Assume no NVIDIA GPU, or one with ≤ 8 GB of VRAM, and 4–8 CPU cores. Only CPU-first models (VITS/Piper class,
Supertonic, Pocket TTS, Kokoro class) are safe defaults. Anything above ~0.5B parameters is an opt-in "quality
codec".

## 2. Candidates with Polish

Order: CPU-class models first, then GPU-class models, then cloud.

### 2.1 Piper (rhasspy → OHF-Voice/piper1-gpl)

- **Project move and licence.** [rhasspy/piper](https://github.com/rhasspy/piper) (MIT) is **archived** (GitHub API:
  `archived: true`, last push 2025-08-26). Development continues in
  [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl), which is **GPL-3.0** (GitHub API license field;
  active, last push 2026-12-21). The PyPI package is `piper-tts`, GPL-3.0-or-later
  ([PyPI](https://pypi.org/project/piper-tts/)). The README notes that Piper embeds espeak-ng (GPL). For lektor this
  argues for calling Piper as a **separate process or HTTP service** (a "codec"), not linking it into our code, unless
  lektor is GPL too.
- **Polish voices** ([rhasspy/piper-voices pl_PL](https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL)):
  `darkman`, `gosia`, `mc_speech`, all **medium** quality (22.05 kHz), one speaker each. Per the agent's reading of
  the [commit history](https://huggingface.co/rhasspy/piper-voices/commits/main), `pl_PL-bass-high` was removed
  (trained on a commercial audiobook without consent) and `pl_PL-mls_6892-low` was retired. I did not re-verify these
  two removals myself.
- **Voice licensing (verified).** HF [discussion #94](https://huggingface.co/rhasspy/piper-voices/discussions/94)
  pointed out that the Polish voices were fine-tuned from the US-English **lessac** voice. Lessac's data is under
  Blizzard 2013 non-commercial terms ([CSTR licence](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html)).
  The voices were then **retrained in late 2026**. The darkman card now says "Finetuned from the rdh base model
  (medium quality; nl_BE, one Flemish speaker, CC0)… Requires Piper 1.5 or higher"
  ([darkman MODEL_CARD](https://huggingface.co/rhasspy/piper-voices/blob/main/pl/pl_PL/darkman/medium/MODEL_CARD)).
  [COMMERCIAL_USE.md](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md) lists
  `pl_PL-darkman-medium`, `pl_PL-mc_speech-medium` and `pl_PL-gosia-medium` with CC0 data. It warns that "A copy
  downloaded before the retrain is the old version and **does not qualify**". mc_speech data: CC0, ~22 h, one speaker
  ([OpenSLR 142](https://www.openslr.org/142)). The community [WitoldG/polish_piper_models](https://huggingface.co/WitoldG/polish_piper_models)
  (4 voices, card says MIT) are tuned from lessac, so they carry the old doubt.
- **Quality (published, third-party):** darkman WER **13.3 %** vs 4.5 % for FireRedTTS3 and 3.7 % for real studio
  speech ([neutts-nano-polish card](https://huggingface.co/shefowl/neutts-nano-polish)). So it is intelligible but
  makes about 3× the recognition errors of the big models. It got 69.5 % of 122 Polish surnames right (FireRedTTS3:
  85.0 %). The card does not say whether it tested the old (lessac-based) darkman or the retrained one. No naturalness score
  exists. Our impression of Piper voices in general (flat, "GPS-like" prosody) is not a published fact; listen in
  item E.
- **Speed (published):** darkman **0.07 s per sentence, 43× real time (RTF ≈ 0.023) on CPU with ONNX**; CPU model not
  given (same card). Raspberry Pi 4, en_US-lessac-medium via sherpa-onnx: **RTF 0.774 on 1 thread, 0.357 on 4
  threads** ([sherpa-onnx VITS table](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)). A Pi 4
  is far slower than either of our CPUs, so **estimate:** RTF ≤ 0.05 on the i7-6700 and on the laptop.
- **Size:** medium VITS voices are ~16M parameters (published, same neutts card); the ONNX file is ~60 MB
  (**estimate** from typical medium voices; not checked for pl_PL).
- **Streaming:** `--output-raw` streams PCM; the CLI reloads the voice on every call, so keep a long-running process
  ([CLI.md](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md)). Time to first audio is one sentence
  of synthesis, a few tens of ms (**estimate** from the 0.07 s/sentence figure).
- **Duration/speed control:** `length_scale` (1.0 default, higher = slower), `noise_scale`, `noise_w`,
  `sentence_silence` ([API_HTTP.md](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_HTTP.md)). Because
  VITS predicts durations explicitly, `length_scale` stretches speech predictably. This is the best property for
  slot fitting: one synthesis, measure, scale, re-synthesise.
- **Voice cloning / emotion:** none (fixed voices).
- **Servers:** Piper's own HTTP server is `/synthesize`, **not** OpenAI-compatible. OpenAI-compatible:
  [speaches-ai/speaches](https://github.com/speaches-ai/speaches) (MIT, Piper + Kokoro; existence verified by the
  agent) and [matatonic/openedai-speech](https://github.com/matatonic/openedai-speech) (AGPL-3.0, **archived**:
  GitHub API `archived: true`).
- **Browser:** [diffusionstudio/vits-web](https://github.com/diffusionstudio/vits-web) (MIT, ONNX Runtime Web + espeak-ng
  WASM) and the fork [@mintplex-labs/piper-tts-web](https://github.com/Mintplex-Labs/piper-tts-web). Whether they
  load the **retrained** Polish voices (Piper ≥ 1.5 format) is **not verified**.
- **Maxwell:** irrelevant (CPU is already fast enough).

### 2.2 sherpa-onnx (packaging, not a model)

- [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache-2.0 code; models keep their own licences. Runs
  VITS (Piper, MMS), Matcha, Kokoro, Kitten, ZipVoice, Pocket TTS and Supertonic on Linux, Windows, macOS, Android,
  iOS and **WebAssembly**.
- **Polish, 8 packaged models** ([list](https://k2-fsa.github.io/sherpa/onnx/tts/all/Polish/index.html)): Piper
  darkman, gosia, mc_speech, the 4 WitoldG voices, and `supertonic-3-pl` (10 speakers, 24 kHz, int8, 2026-05-11).
  **Not verified:** whether sherpa's darkman/gosia/mc_speech conversions predate the retrain. If they do, they are the
  lessac-derived versions; convert from the current piper-voices files instead.
- **Speed:** see Piper (the Pi 4 table above is sherpa's).
- **OpenAI-compatible server:** no official one (sherpa has a websocket server).
- **Browser:** WASM TTS demos exist for English/German Piper, Matcha, ZipVoice and Pocket. No ready Polish demo was
  found; building one from a Piper model should work (**not verified**).
- **Why it matters for lektor:** one C++/ONNX runtime for many small models, with Python, C, Node and WASM
  bindings. It is a candidate for a built-in "default codec" that needs no Python environment.

### 2.3 Supertonic 3 (Supertone)

- Polish among 31 languages (HF metadata, [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3)).
  Polish WER 1.63 on the authors' own benchmark (published by the vendor; method not checked, so not comparable with
  the neutts table).
- Licence: code MIT, weights **OpenRAIL-M** (use restrictions, commercial use allowed under them)
  ([GitHub](https://github.com/supertone-inc/supertonic)). ~99M parameters. RTF 0.3 "on an e-reader" (vendor claim,
  per the agent; not opened by me).
- Fixed voice styles (10 Polish speakers in the sherpa package), **no cloning**. Browser build via WebGPU/WASM. Speed
  control: **not verified**.
- Caveats: the GitHub repo is **archived** and the Voice Builder service shut down on 2026-08-31 (per the agent's
  reading of the repo). A user reports wrong number forms when reading Polish times
  ([discussion #13](https://huggingface.co/Supertone/supertonic-3/discussions/13)). Text normalisation of numbers
  will be lektor's job anyway.

### 2.4 Meta MMS-TTS Polish (facebook/mms-tts-pol)

- Official Polish, one speaker, VITS, **36M parameters**, 16 kHz
  ([model card](https://huggingface.co/facebook/mms-tts-pol)). Licence **CC-BY-NC 4.0** (non-commercial).
- Quality (published, third-party): WER **12.2 %**, about the same as Piper darkman (13.3 %)
  ([neutts card](https://huggingface.co/shefowl/neutts-nano-polish)).
- Speed (published, same card): 0.07 s per sentence, 55× real time (RTF ≈ 0.018) on an AMD GPU with PyTorch. CPU
  numbers: not found; **estimate** similar to Piper.
- Speed control: `speaking_rate` in transformers' VITS ([docs](https://huggingface.co/docs/transformers/model_doc/vits)).
  Non-deterministic unless the seed is fixed.
- Browser: transformers.js has MMS ONNX exports for some languages (e.g.
  [Xenova/mms-tts-eng](https://huggingface.co/Xenova/mms-tts-eng)). A Polish one was not found; a self-made export
  should work (**not verified**).
- Verdict: no advantage over Piper, and a worse licence. A fallback only.

### 2.5 Pocket TTS (Kyutai) and its Polish community distillation

- **Official Pocket TTS:** ~100M parameters, CPU-first, voice cloning from a WAV, streaming. Official languages: EN, FR,
  DE, PT, IT, ES (and Dutch in the README). **No official Polish**
  ([README](https://raw.githubusercontent.com/kyutai-labs/pocket-tts/main/README.md),
  [Kyutai blog](https://kyutai.org/blog/2026-05-04-pocket-tts-multilingual/)). Weights CC-BY-4.0, gated on HF
  ([kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)). Published speed: ~6× real time (RTF ≈ 0.17) on a
  MacBook Air M4 using 2 CPU cores, ~200 ms to the first chunk (same HF page, per the agent).
- **[shefowl/pocket-tts-polish-6l](https://huggingface.co/shefowl/pocket-tts-polish-6l)** (community, CC-BY-4.0
  inherited, not gated): a Polish fine-tune distilled from 24 to 6 layers, **109.5M parameters** (fp32), trained on
  425 h of Polish (mostly public-domain audiobooks).
  - Quality (published, author's own test, 1,339 utterances, two recognisers): **WER 8.5 %** (fp32) / 8.7 % (int8);
    surnames 98.4 % read correctly. This is a different test set from the neutts table, so **not directly comparable**
    with Piper's 13.3 %.
  - Speed (published): **RTF 0.21 (fp32) / 0.11 (int8)** on "a desktop CPU, no GPU" (CPU model not stated), 12
    sentences ≈ 47 s of audio. Load time 0.6–0.8 s.
  - **Zero-shot voice cloning:** speaker similarity 0.946 vs a same-speaker ceiling of 0.958 and a different-speaker
    floor of 0.713 (higher is better). The card warns that the reference clip's speaking rate strongly affects output.
  - Streaming/ONNX/browser for this fine-tune: not mentioned. Community ONNX/WASM ports exist for the base model
    ([OpenVoiceOS/phoonnx-pocket-tts](https://huggingface.co/OpenVoiceOS/phoonnx-pocket-tts)); sherpa-onnx runs Pocket
    TTS. Whether the Polish 6-layer variant converts the same way is **not verified**.
  - Speed/duration control: **not found** (speed follows the reference clip).
  - OpenAI-compatible server: community servers for the base model are mentioned in the Pocket README; none verified.
- **Why it matters:** this is the only Polish model found that does **cloning on a CPU faster than real time**. If the
  quality holds up in listening, it is the "dubbing on a typical PC" candidate. Single-author project, recent
  (last modified 2026-09-18): verify quality ourselves.

### 2.6 NeuTTS Nano Polish (community fine-tune of Neuphonic's NeuTTS Nano)

- [shefowl/neutts-nano-polish](https://huggingface.co/shefowl/neutts-nano-polish): **229M parameters (117M active)**,
  bf16, NeuCodec. Trained on 189 h of Polish. Q8 and Q4 GGUF builds exist
  ([q8](https://huggingface.co/shefowl/neutts-nano-polish-q8-gguf), [q4](https://huggingface.co/shefowl/neutts-nano-polish-q4-gguf)).
- Licence: **NeuTTS Open License v1.0**: commercial use allowed below USD 5M annual revenue. The base model is gated.
- Quality (published, same card): WER **10.9 %** (vs Piper 13.3 %, FireRedTTS3 4.5 %); cloning similarity 0.892
  (ceiling 0.958, floor 0.814; about halfway).
- Speed (published): 1.87 s per sentence, **1.9× real time (RTF ≈ 0.53)** on an AMD GPU with PyTorch, "not an
  optimized deployment". CPU numbers: not given. Its Pocket sibling looks better on every published axis.

### 2.7 Chatterbox Multilingual (Resemble AI)

- **Polish: official** (one of 23 languages in Multilingual V3) ([HF card](https://huggingface.co/ResembleAI/chatterbox)).
  No Polish-specific fine-tune (the six "language packs" are zh, Spanish ×2, Portuguese ×2, Hindi). Polish quality:
  **no published evaluation found**. The HF Space normalises Polish text to NFC before tokenising
  ([Space commit](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS/commit/364e836246aace82f1647d1f4ddefb27e42308f4)).
- **Licence:** MIT (code and weights) ([HF card](https://huggingface.co/ResembleAI/chatterbox)). **PerTh watermark**
  on every output. **Status:** "As of August 2026, Chatterbox and Dramabox are retired commercially, but remain open
  source research… public on GitHub and Hugging Face as an archive, with no support, updates, or paid tier"
  ([Resemble post](https://www.resemble.ai/resources/chatterbox-nano-and-flash-speed-at-the-edge-throughput-at-scale)).
  The GitHub repo is not marked archived and was last pushed 2026-11-04 (GitHub API). In practice: usable, but
  expect no fixes.
- **Size:** 0.5B parameters (HF card). NVIDIA describes a 520M Llama backbone
  ([NVIGI card](https://docs.nvidia.com/ace-for-games/chatterbox-tts/nvigi-chatterbox-model-card.html)). Output
  24 kHz.
- **VRAM (published):** ~3.5 GB for Multilingual TTS only (Turbo ~2.3 GB) in NVIDIA's ggml plugin (same NVIGI card;
  precision not stated). Third-party guide: 6 GB minimum, 10 GB recommended for PyTorch
  ([Clore guide](https://docs.clore.ai/guides/guides_v2-de/audio-and-stimme/chatterbox-tts)).
  travisvn's server: 4 GB minimum, 8 GB+ recommended ([README](https://github.com/travisvn/chatterbox-tts-api)).
  **Estimate for the GTX 970:** PyTorch fp32 is borderline against the 3.5 GB fast segment. It may fit with
  CFG on, short inputs and nothing else on the GPU, or spill into the slow 0.5 GB. Must be measured (item F).
- **Speed:**
  - Multilingual fp16, **median RTF 0.76 (English), 1.20 (German), 1.22 (Spanish)** (published,
    [soniqo benchmark](https://www.soniqo.audio/blog/voice-cloning-benchmarks); hardware **not named**, and the
    implementation is their own Swift port, so likely Apple Silicon, **not verified**). This suggests non-English
    synthesis is slower than real time on that machine.
  - ONNX Runtime CPU, 4 threads, Multilingual: **RTF 14.55 (q4) and 23.50 (fp16)**, i.e. 15–24× slower than real time
    (published in the chatterbox.cpp README per a search snippet; the canonical GitHub page returned 404, the
    [mirror](https://ithub.global.ssl.fastly.net/gianni-cor/chatterbox.cpp) returned 503, so **only seen in a
    snippet**). The same source gives **Turbo** (English only): RTF 0.07 Vulkan RTX 5090, 0.82 on a Ryzen 9 9950X CPU.
  - NVIDIA: Turbo is "roughly 2× faster than Multilingual on the same backend" (NVIGI card).
  - **Estimate, GTX 970 fp32 PyTorch:** RTF around 2–5 for Polish, i.e. a 100-minute film would take several hours in
    batch, and real time is out of reach. **Laptop CPU:** RTF > 10, unusable.
- **Streaming:** in the community servers (travisvn `/v1/audio/speech/stream` with WAV chunks or SSE; devnen
  `stream: true` on `/tts`). Time to first audio: no published figure for Multilingual.
- **Cloning:** zero-shot from a reference clip (travisvn recommends 10–30 s). Language is passed per voice in travisvn's
  server.
- **Emotion/prosody:** `exaggeration` (default 0.5, "higher values tend to speed up speech"), `cfg_weight` (default 0.5;
  ~0.3 improves pacing; **0 recommended for cross-language cloning**, e.g. an English actor's voice speaking Polish),
  `temperature` (HF card, travisvn README).
- **Duration/speed control:** **no speed or target-duration parameter.** Pace only follows `cfg_weight`/`exaggeration`
  and the reference. For slot fitting this means: shorten the text (LLM) or time-stretch afterwards (atempo /
  rubberband), not ask the model.
- **ONNX / ggml / browser:** [KitsuMate/chatterbox-multilingual-ONNX](https://huggingface.co/KitsuMate/chatterbox-multilingual-ONNX)
  (MIT, onnxruntime 1.22.1), [Vocabook q4 ONNX](https://huggingface.co/Vocabook/chatterbox-multilingual-ONNX-q4),
  [hans00 Multilingual GGUF](https://huggingface.co/hans00/Chatterbox-Multilingual-TTS-GGUF) (T3 in stock llama.cpp,
  codec in codec.cpp). Browser: the English model runs in transformers.js v4 on WebGPU
  ([onnx-community/chatterbox-ONNX](https://huggingface.co/onnx-community/chatterbox-ONNX)). One npm package notes the
  multilingual repo "currently lacks the config files Transformers.js needs" (voxshot README, via search). So
  **Polish Chatterbox in the browser is not ready.**
- **OpenAI-compatible servers (verified to exist via GitHub API):**
  - [travisvn/chatterbox-tts-api](https://github.com/travisvn/chatterbox-tts-api): AGPL-3.0, FastAPI,
    `/v1/audio/speech`, voice library, streaming, multilingual (22 or 23 languages, the README says both). It warns that
    upstream "is currently broken for non-CUDA setups" for multilingual. Last push 2025-12-23.
  - [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server): MIT, Original + Multilingual +
    Turbo, OpenAI-compatible, `/v1/audio/voices`, chunking for long text, CPU fallback, NVIDIA cu121/cu128/cu130
    requirement files. cu121 torch still includes sm_50, so this is the likeliest path on the GTX 970
    (**estimate**). Last push 2026-05-26.
- **Maxwell:** must run fp32. The requirement files use cu121 (fine) or cu128 (not fine).

### 2.8 XTTS-v2 (Coqui; maintained fork by Idiap)

- **Polish: official** (one of 17 languages) ([HF card](https://huggingface.co/coqui/XTTS-v2)). Quality: the ISD 2026
  paper (below) used XTTS-v2 as "the current local state-of-the-art baseline" for Polish and beat it. No public
  Polish numbers.
- **Licence:** weights under the **Coqui Public Model License (CPML), non-commercial only**, including outputs used for
  revenue ([CPML text in the HF repo](https://huggingface.co/coqui/XTTS-v2)). Coqui wound down in January 2024
  ([Analytics India Mag](https://analyticsindiamag.com/deep-tech/conversational-ai-startup-coqui-shuts-down/)), so
  there is nobody left to sell a commercial licence (**inference**; I found no source offering one). Code: the
  [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS) fork, **MPL-2.0**, actively maintained (last push
  2026-12-21), PyPI `coqui-tts`, PyTorch 2.2+, Python ≥ 3.11 tested.
- **Size:** ~467M parameters (**not verified**: commonly quoted, not on the HF card); 24 kHz output; cloning from a
  6 s clip; cross-language cloning (HF card).
- **Speed:** "XTTS can stream with <200ms latency" (idiap README news for v0.20.0; vendor claim, no hardware). No
  official RTF found. The XTTS paper ([arXiv 2406.04904](https://arxiv.org/abs/2406.04904)) was not checked for
  timings. **Estimate:** on the GTX 970 in fp32, near real time; on the laptop CPU, several times slower than real
  time. XTTS-v2 has long been run on 4–6 GB cards in the community; the GTX 970 should fit it (**estimate**, item F).
- **Streaming:** yes (`inference_stream`). **Speed control:** `speed` argument in the XTTS inference API (**not
  re-verified for this note**; listed in the idiap docs per general knowledge). No target duration.
- **Emotion:** follows the reference clip; temperature. No explicit control.
- **Servers:** [daswer123/xtts-api-server](https://github.com/daswer123/xtts-api-server) (MIT, FastAPI, made for
  SillyTavern, **not OpenAI-shaped**, last push 2024-07-21). [openedai-speech](https://github.com/matatonic/openedai-speech)
  supported XTTS + Piper behind `/v1/audio/speech` but is archived. The idiap `tts-server` is a demo server, not
  OpenAI-compatible ([docs](https://coqui-tts.readthedocs.io/en/latest/server.html)).
- **Browser/ONNX:** none found.
- **Verdict:** a good-sounding, Maxwell-friendly baseline for **private** dubbing experiments. The licence rules it out
  as a default in a tool others will use.

### 2.9 F5-TTS and Polish fine-tunes

- Base F5-TTS (SWivid): 335.8M parameters, trained on ~95k h of English and Chinese only; **no official Polish**
  ([paper](https://arxiv.org/html/2410.06885)). Code MIT, base weights **CC-BY-NC** (Emilia data)
  ([README](https://github.com/SWivid/F5-TTS)).
- Speed (published): RTF 0.15 (16 steps) / 0.31 (32 steps, the default) on an RTX 3090 (paper); 0.147 in PyTorch,
  0.040 with TensorRT-LLM on an L20 (README). No CPU numbers.
- **Duration control:** the API has `speed=1.0` and `fix_duration=None`
  ([api.py](https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/api.py)). F5 is a non-autoregressive flow
  model, so the total length is an input. This is the **most direct "fit this slot" control** among the cloning models.
  Whether `fix_duration` includes the reference audio length is **not verified** (I think it does, since F5
  generates reference + new text as one sequence; check before use).
- Polish versions:
  - [Gregniuki/F5-tts_English_German_Polish](https://huggingface.co/Gregniuki/F5-tts_English_German_Polish):
    CC-BY-NC-4.0, no metrics. A user says it is "not using polish accents"
    ([discussion](https://huggingface.co/Gregniuki/F5-tts_English_German_Polish/discussions/1)).
  - [F5-TTS discussion #1168](https://github.com/SWivid/F5-TTS/discussions/1168): people trained on 90–142 h of Polish
    and suggest extending `vocab.txt`; no public checkpoint in the thread.
  - ISD 2026 paper, Szołkowski et al., Polish-Japanese Academy of Information Technology
    ([abstract](https://aisel.aisnet.org/isd2014/proceedings2026/datascience/6)): F5-TTS fine-tuned for Polish beats
    XTTS-v2 on UTMOS, WER and MUSHRA. The PDF returned 403, so **no numbers**. No code or weights linked; part of the
    data is a proprietary studio corpus.
- VRAM: no official figure. Maxwell: examples use cu124/cu128 torch; some code paths cast to `.half()` on GPU (per a
  mirrored commit), so check before running on sm_52.
- ONNX: [DakeQQ F5-TTS-ONNX (mirror)](https://huggingface.co/huggingfacess/F5-TTS-ONNX) with CPU builds. OpenAI-style
  servers exist but are small projects: [matthewhand/openai-f5-tts](https://github.com/matthewhand/openai-f5-tts),
  [asaddi/f5-tts-serve](https://github.com/asaddi/f5-tts-serve), [jianchang512/f5-tts-api](https://github.com/jianchang512/f5-tts-api)
  (existence per the agent, not checked by me).
- **Verdict:** great architecture for slot fitting, but **no usable open Polish checkpoint** with a clean licence.
  Worth watching, and a candidate for our own fine-tune only if the owner wants a training project.

### 2.10 Fish Speech / OpenAudio / Fish Audio

- **OpenAudio S1-mini:** 0.5B parameters, 13 languages **including Polish**, **CC-BY-NC-SA-4.0**, ~51 emotion markers
  plus tone markers ([HF card](https://huggingface.co/fishaudio/openaudio-s1-mini)). English WER 1.1 % on Seed-TTS-Eval
  (vendor). No speed, VRAM or Polish-quality figures. The current GitHub README no longer mentions S1.
- **S2-Pro:** ~5B parameters, 80+ languages incl. Polish, BF16, Fish Audio Research License (non-commercial)
  ([HF card](https://huggingface.co/fishaudio/s2-pro)). RTF 0.195 and ~100 ms to first audio on an **H200** (vendor).
  Polish WER **1.26 %** on MiniMax-MLS-Test (published by FireRedTeam,
  [FireRedTTS3 README](https://huggingface.co/FireRedTeam/FireRedTTS3)). Out of reach on 4 GB (estimated ≥ 10 GB even
  quantised; a snippet cites "at least 24 GB").
- **Fish Audio Drama 3** (35B MoE, 3B active): Polish not confirmed, ≥ 48 GB. Not relevant.
- Self-hosted API is `POST /v1/tts` (msgpack), **not** OpenAI-shaped; OpenAI-compatible routes are Fish's cloud and
  vLLM-Omni for S2-Pro ([recipe](https://recipes.vllm.ai/fishaudio/s2-pro)). `--half` flag for GPUs without bf16;
  torch pinned to 2.8.0 with a cu126 extra ([pyproject](https://raw.githubusercontent.com/fishaudio/fish-speech/main/pyproject.toml)).
- Speed/duration control: none found. **Verdict:** licence and size rule it out for lektor.

### 2.11 OmniVoice (k2-fsa / Xiaomi)

- 646 languages; **Polish has 911.68 h** of training data
  ([languages.md](https://raw.githubusercontent.com/k2-fsa/OmniVoice/HEAD/docs/languages.md)). Qwen3-0.6B backbone,
  diffusion language model.
- Licence: code Apache-2.0, **weights CC-BY-NC** (Emilia data) ([HF card](https://huggingface.co/k2-fsa/OmniVoice)).
- **Duration control: yes.** `duration` sets a fixed output length in seconds and overrides `speed`; `speed` is a
  factor; batch JSONL also accepts `duration` ([README](https://raw.githubusercontent.com/k2-fsa/OmniVoice/HEAD/README.md)).
  Cloning from 3–10 s (with or without its transcript; Whisper fills it in); voice design via `instruct`.
- Speed (published): RTF 0.0899 at batch 1, 0.0367 with FlashInfer + CUDA graphs, on a single **H100**, fp16,
  32 steps (README); int8 **RTF 0.17–0.22** across 5 languages on soniqo's unnamed hardware
  ([soniqo](https://www.soniqo.audio/blog/voice-cloning-benchmarks)).
- Polish quality: a side-by-side page with Chatterbox exists
  ([fieldreports](https://fieldreports.pages.dev/omnivoice-vs-chatterbox/index.html)); verdict not read.
- Streaming and ONNX: not mentioned. **Verdict:** technically the best fit for slot timing (explicit duration +
  cloning + Polish), but **non-commercial weights**. Good for private use and as a quality reference in tests.

### 2.12 VoxCPM2 (OpenBMB)

- 30 languages **including Polish**; **Apache-2.0, "free for commercial use"**; **2B parameters**; 48 kHz output;
  BF16 weights; **~8 GB VRAM** ([HF card](https://huggingface.co/openbmb/VoxCPM2)).
- Speed (published): **RTF ~0.30 on an RTX 4090**, ~0.13 with Nano-vLLM (HF card). Polish WER 5.0 % (neutts card's
  test; 1.3× real time on an AMD GPU there) and 1.14 % on MiniMax-MLS-Test (FireRedTTS3 README). Polish cloning
  similarity 0.951 (neutts card; ceiling 0.958).
- Streaming: yes (`generate_streaming`). Cloning from a short clip (+ transcript for "ultimate" mode). Emotion and pace
  via a parenthesised style text; **no speed or duration parameter**, and pace results "vary between runs".
- Maxwell: 2B in fp32 = ~8 GB of weights alone (**estimate**), so **no** on the GTX 970. CPU: not documented.
- **Verdict:** the best clean-licence Polish cloning model found, for users with an 8 GB+ RTX card. Not for our
  hardware.

### 2.13 FireRedTTS3 (FireRedTeam)

- 24 languages **including Polish**; **Apache-2.0**; released 2026-08-05 (Base) and 2026-08-13 (Instruct)
  ([HF README](https://huggingface.co/FireRedTeam/FireRedTTS3)). Size: 2.1B per the neutts card (the official card
  gives no figure in what I read).
- Polish quality (published by the authors, MiniMax-MLS-Test; lower WER and higher SIM are better): **WER 1.22 %**
  (ElevenLabs 0.77, VoxCPM2 1.14, Fish S2 1.26, MiniMax 1.42) and **speaker similarity 89.8** (best in their table).
  Third-party: WER 4.5 %, best of the five open systems in the neutts test; 1.1× real time on an AMD GPU there.
- Instruct variant: voice design and **acoustic editing "adjust the speed to X", X in 0.5–2.0** (README). Not a target
  duration, but a speed knob inside the model.
- VRAM/streaming/ONNX: not checked. Size makes it a ≥ 8 GB GPU model (**estimate**).
- **Verdict:** the top of the open Polish quality range today; same hardware class as VoxCPM2.

### 2.14 Parler-TTS Mini Multilingual v1.1

- Polish with named speakers (Alex, Natalie); Apache-2.0; voice described in text, no cloning
  ([HF card](https://huggingface.co/parler-tts/parler-tts-mini-multilingual-v1.1)). No Polish quality or speed figures
  found; ~0.9B parameters (**not verified**). OpenVINO notebook exists for Parler (English mini). Low priority.

### 2.15 Microsoft VibeVoice

- 1.5B: English and Chinese only; other languages "may produce unintelligible or offensive output"
  ([HF card](https://huggingface.co/microsoft/VibeVoice-1.5B)). MIT, BF16, watermark + audible disclaimer.
- Microsoft removed the VibeVoice-TTS code on 2025-09-05 after misuse ([GitHub](https://github.com/microsoft/VibeVoice));
  the 7B lives on in unofficial mirrors with unclear status.
- **Realtime-0.5B:** "intended for English speech only"; **Polish is one of 9 "experimental" voice sets**
  ([HF card](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B),
  [voice download script](https://raw.githubusercontent.com/microsoft/VibeVoice/main/demo/download_experimental_voices.sh)).
  No cloning (preset voices only), ~200–300 ms to first audio "hardware dependent" (vendor). No speed control.
- **Verdict:** not a serious Polish option.

### 2.16 Microsoft Edge TTS (cloud, unofficial)

- [edge-tts](https://pypi.org/project/edge-tts/) 7.4.2 (2026-11-30), LGPL-3.0 + MIT, maintained. Uses the online voice
  service behind Edge's "Read aloud". **Needs internet; text goes to Microsoft.**
- Polish voices: **pl-PL-MarekNeural, pl-PL-ZofiaNeural** (community voice list,
  [FoloToy wiki](https://github.com/FoloToy/folotoy-server-self-hosting/wiki/Edge%E2%80%90TTS%E2%80%90Voices)).
  Whether the en-US "Multilingual" voices speak Polish here: **not verified**.
- Controls: `--rate=+20%` style rate, pitch, volume; custom SSML not accepted
  ([README](https://github.com/rany2/edge-tts)). The rate is a usable slot-fitting knob.
- Terms: unofficial client of an undocumented service. Microsoft Q&A replies say commercial use is not covered and may
  break the terms without an Azure subscription
  ([Q&A](https://learn.microsoft.com/en-us/answers/questions/2088770/are-opensource-edge-tts-free-for-commercial-use)).
  Periodic 403s from token rotation and rate limits ([issue #458](https://github.com/rany2/edge-tts/issues/458)).
- OpenAI-compatible server: [travisvn/openai-edge-tts](https://github.com/travisvn/openai-edge-tts) (GPL-3.0, "personal
  use", `speed` 0.25–4).
- Speed: network-bound; no published RTF. **Estimate:** a cue returns in well under a second on a normal connection.
- **Verdict:** best-sounding free Polish narrator for a **personal** setup and a useful quality reference. Never the
  default: online, may break at any time, unclear terms.

### 2.17 Browser built-in voices

- `chrome.tts` voices have a `remote` flag; `rate` 0.1–10 (voices may cap lower); `ttsEngine` lets an extension supply
  its own engine ([Chrome docs](https://developer.chrome.com/docs/extensions/reference/api/tts)). Web Speech API has
  `localService` ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService)).
- Chrome's "Google" voices on desktop are network voices
  ([Readium survey](https://readium.org/speech/docs/WebSpeech.html)); "Google polski" specifically: **not verified**.
  Offline Polish in the browser = OS voices (Windows has Polish voices; Linux usually only espeak-ng), or our own WASM
  model (Piper/vits-web, Supertonic, sherpa-onnx WASM). Details go in `notes/chrome-extension.md`.

## 3. Candidates without Polish (checked, for the record)

| Model | Languages / why not | Licence | Note | Source |
|---|---|---|---|---|
| Kokoro-82M | 9 languages, no Polish | Apache-2.0 | Fastest small model (35–100× real time on an RTX 4060 Ti, ~300 ms first audio, per Kokoro-FastAPI); `speed` param. A Polish fine-tune exists only as ExecuTorch/CoreML files in Software Mansion's react-native-executorch (quality and an ONNX export not verified) | [HF](https://huggingface.co/hexgrad/Kokoro-82M), [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI), [SWM docs](https://docs.swmansion.com/react-native-executorch/docs/api-reference/variables/KOKORO_POLISH) |
| CosyVoice 2 / Fun-CosyVoice 3 | zh, en, ja, ko, de, es, fr, it, ru | Apache-2.0 | fp32 by default and torch 2.3.1+cu121: the most Maxwell-friendly design, but no Polish | [card](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512), [requirements](https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/requirements.txt) |
| IndexTTS2 / 2.5 | zh, en (2.5 adds ja, es, ar) | bilibili model licence (commercial OK under thresholds; no training other models on outputs) | Exact-duration control is in the paper but "not yet enabled" in the release; 2.5 has `duration_factor` 0.5–2.0; RTF 0.326 fp16 / 0.375 fp32 on an RTX 4090; torch from cu128 (needs swapping to cu126 on the 970) | [repo](https://github.com/index-tts/index-tts), [arXiv](https://arxiv.org/abs/2506.21619) |
| Kyutai TTS 1.6B | en, fr | CC-BY-4.0 weights | Text-in streaming, 220 ms first audio (L40S) | [HF](https://huggingface.co/kyutai/tts-1.6b-en_fr) |
| Orpheus | 7 language groups, no Polish (an unattributed Polish mirror exists) | Apache-2.0 code | 3B, Llama-based | [collection](https://huggingface.co/collections/canopylabs/orpheus-multilingual-research-release-67f5894cd16794db163786ba) |
| Sesame CSM-1B | English | Apache-2.0, gated | Forces bf16 on CUDA: Maxwell-hostile | [HF](https://huggingface.co/sesame/csm-1b) |
| Qwen3-TTS | 10 languages, no Polish; the community "Qwen3-TTS-Polish" repo has a user report that output is not Polish | Apache-2.0 | | [README](https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/HEAD/README.md), [discussion](https://huggingface.co/agnostic/Qwen3-TTS-Polish/discussions/2) |
| Dia, Spark-TTS, Zonos 2, Kani-TTS, Higgs Audio v2, NeuTTS (official) | no Polish found | various | | links in the research log of the agents; see [Dia](https://huggingface.co/nari-labs/Dia-1.6B), [Spark](https://huggingface.co/SparkAudio/Spark-TTS-0.5B) |

## 4. OpenAI-compatible servers (`POST /v1/audio/speech`)

GitHub metadata checked through the GitHub API on 2026-12-21.

| Server | Engines | Licence | State | Notes |
|---|---|---|---|---|
| [remsky/Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) | Kokoro | Apache-2.0 | active (2026-12-01) | No Polish model. `latest-cu126` image targets "GTX 900-series through RTX 40" |
| [speaches-ai/speaches](https://github.com/speaches-ai/speaches) | Piper, Kokoro (+ STT) | MIT | active (per agent) | The obvious host for Piper Polish voices; check it accepts the retrained (Piper ≥ 1.5) voice files |
| [travisvn/chatterbox-tts-api](https://github.com/travisvn/chatterbox-tts-api) | Chatterbox (+ Multilingual) | AGPL-3.0 | 2025-12-23 | Voice library, SSE streaming |
| [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server) | Chatterbox Original, Multilingual, Turbo | MIT | 2026-05-26 | cu121 requirements (sm_50 included) |
| [travisvn/openai-edge-tts](https://github.com/travisvn/openai-edge-tts) | Edge TTS (cloud) | GPL-3.0 | 2025-07-01 | "personal use" |
| [matatonic/openedai-speech](https://github.com/matatonic/openedai-speech) | Piper, XTTS | AGPL-3.0 | **archived** | Do not build on it |
| [daswer123/xtts-api-server](https://github.com/daswer123/xtts-api-server) | XTTS | MIT | 2024-07-21 | Own API, not OpenAI-shaped |
| [Lex-au/Orpheus-FastAPI](https://github.com/Lex-au/Orpheus-FastAPI) | Orpheus | Apache-2.0 | (per agent) | No Polish |
| vLLM-Omni ([docs](https://docs.vllm.ai/projects/vllm-omni/en/stable/user_guide/examples/online_serving/text_to_speech/)) | Fish S2-Pro, IndexTTS-2.5, others | Apache-2.0 | active | Big-GPU only |

Gaps: **no OpenAI-compatible server found for Pocket TTS Polish, NeuTTS Polish, OmniVoice, VoxCPM2 or FireRedTTS3.**
For those, lektor's "command template" codec mode (or a ~50-line wrapper of our own) is the way in. The OpenAI
schema has no fields for `length_scale`, reference audio or language, so lektor should pass extras as optional
JSON fields (`speed` exists in the OpenAI schema; Kokoro-FastAPI, Orpheus-FastAPI and openai-edge-tts accept it).

## 5. Summary table

Speed column: best **published** figure and where it was measured (lower RTF = faster). "GTX 970" and "laptop"
columns are **estimates** until items E/F.

| Engine | Polish | Licence (weights) | Size | Published speed | Cloning | Speed / duration control | GTX 970 (est.) | Laptop CPU (est.) | OpenAI server | Browser |
|---|---|---|---|---|---|---|---|---|---|---|
| Piper (retrained pl voices) | official, 3 voices; WER 13.3 % | CC0 data; engine GPL-3.0 | ~16M | RTF ≈ 0.023 on CPU (unnamed); 0.36 on Pi 4 ×4 threads | no | `length_scale` (precise) | not needed | fast (RTF < 0.05) | speaches | vits-web (WASM) |
| Supertonic 3 | yes, 10 voices | OpenRAIL-M | ~99M | vendor: RTF 0.3 on e-reader | no | not verified | not needed | fast | no | WebGPU/WASM |
| MMS-TTS pol | official, 1 voice; WER 12.2 % | CC-BY-NC | 36M | 55× real time on AMD GPU | no | `speaking_rate` | not needed | fast | no | self-export |
| Pocket TTS Polish 6L (community) | fine-tune; WER 8.5 % (own test) | CC-BY-4.0 | 110M | RTF 0.21 fp32 / 0.11 int8, desktop CPU (unnamed) | **yes** | none found | not needed | probably < 1 | no | base model has ONNX/WASM ports |
| NeuTTS Nano Polish (community) | fine-tune; WER 10.9 % | NeuTTS Open (< $5M revenue) | 229M | RTF ≈ 0.53 on AMD GPU | yes | none found | maybe | unknown | no | no |
| Chatterbox Multilingual | official; no published Polish score | MIT, watermark; retired upstream | 0.5B | RTF 1.2 (de/es) unnamed HW; CPU ONNX RTF 15–24 | yes | none (cfg/exaggeration only) | borderline VRAM, RTF ~2–5 | unusable | travisvn, devnen | English only (WebGPU) |
| XTTS-v2 | official | **CPML non-commercial** | ~0.47B | "< 200 ms" streaming latency (no HW) | yes (6 s) | `speed` | fits, ~real time | slow (RTF > 1) | none current | no |
| F5-TTS (+ pl fine-tune) | community only, weak | CC-BY-NC | 336M | RTF 0.15–0.31 on RTX 3090 | yes | **`fix_duration`**, `speed` | probably fits (fp32) | slow | small projects | no |
| OmniVoice | yes, 912 h | CC-BY-NC | ~0.6B+ | RTF 0.09 (H100, batch 1); int8 0.17–0.22 | yes | **`duration` (s)**, `speed` | unknown | unknown | no | no |
| VoxCPM2 | yes; WER 1.14 % / 5.0 % | **Apache-2.0** | 2B | RTF 0.30 on RTX 4090 | yes | style text only | no (8 GB) | no | no | no |
| FireRedTTS3 | yes; WER 1.22 % / 4.5 % | **Apache-2.0** | ~2.1B | 1.1× real time on AMD GPU | yes | Instruct: speed 0.5–2.0 | no | no | no | no |
| Fish S1-mini / S2-Pro | yes | CC-BY-NC-SA / research | 0.5B / 5B | S2: RTF 0.195 on H200 | yes | none | S1-mini maybe | no | cloud only | no |
| Edge TTS | Marek, Zofia | Microsoft service terms (unclear) | cloud | network-bound | no | `rate` % | n/a | n/a (online) | openai-edge-tts | n/a |

## 6. Recommendations

### For lektor (one narrator, batch, fit into subtitle slots)

The narrator voice does not need cloning; it needs clear Polish, predictable duration and speed. Lektor in Polish TV
is deliberately neutral and flat, which suits small models better than it suits dubbing.

- **Every tier, default codec: Piper with the retrained `pl_PL-darkman-medium` (male, the traditional lektor) or
  `mc_speech`/`gosia`.** Reasons: CPU-only, RTF ≈ 0.02–0.05 (so a whole film in a minute or two, **estimate**),
  precise `length_scale`, CC0 voice data, and an existing OpenAI-compatible host (speaches). Keep it out of process
  because of the GPL. Download the voices fresh (post-retrain files say "Finetuned from the rdh base model" or
  similar, not lessac).
- **Better-sounding CPU option to evaluate: Pocket TTS Polish 6L** with a fixed, licence-clean reference voice (e.g. an
  mc_speech or Wolne Lektury clip). Published RTF 0.11–0.21 on a desktop CPU means a film in roughly 10–20 minutes
  on the i7-6700 (**estimate**). It has no speed knob, so fitting relies on text shortening plus time-stretch. Second
  candidate: Supertonic 3 (Polish voices, browser build), with care about the archived repo.
- **Desktop with GTX 970:** nothing GPU-class is clearly better *and* licence-clean for a single narrator.
  Chatterbox Multilingual is the only MIT/Polish/cloning model that might fit, at an estimated RTF of 2–5. That would be
  batch overnight only. Measure it once (item F) to have the number, but don't plan around it.
- **Users with an 8 GB+ RTX card:** VoxCPM2 or FireRedTTS3 (Apache-2.0, best published Polish WER). Both offer a
  "quality narrator" codec via a command template; no OpenAI server exists yet.
- **Personal/online:** Edge TTS (Marek/Zofia) as an optional codec. It is the most natural free Polish narrator, but
  online, against unclear terms, and can break. Never the default.

### For dubbing (per-speaker cloning, emotion)

- **Typical PC / laptop (CPU):** Pocket TTS Polish 6L is the only Polish cloning model with a published
  faster-than-real-time CPU figure. Fallback: NeuTTS Nano Polish (GGUF). Expect "recognisable voice, flat emotion".
- **GTX 970:** candidates to measure, in order: **Chatterbox Multilingual** fp32 via devnen's server (MIT; has
  `exaggeration` for emotion; `cfg_weight=0` for cross-language cloning), **XTTS-v2** (fits, good cloning, but
  **non-commercial** licence, so private use only), **F5-TTS** only if a decent Polish checkpoint appears (its
  `fix_duration` is ideal for slots). Batch, not real time (**estimate**).
- **8 GB+ RTX:** **VoxCPM2** or **FireRedTTS3** (Apache-2.0, best Polish numbers, cloning similarity ≈ 0.95 near the
  0.958 ceiling in the neutts test). **OmniVoice** has the best timing control (`duration` in seconds) but
  non-commercial weights, so private use only.
- **Fitting strategy implied by the landscape:** only Piper (`length_scale`), MMS (`speaking_rate`), Edge (`rate`),
  Kokoro (`speed`), F5 (`fix_duration`), OmniVoice (`duration`), IndexTTS-2.5 (`duration_factor`, no Polish) and
  FireRedTTS3-Instruct (speed edit) let us ask for length. For everything else lektor's own loop (LLM shortening
  + bounded `atempo` / rubberband time-stretch) is mandatory. That loop must be engine-independent.

### What to measure first (feeds items E and F)

1. Laptop CPU: Piper darkman (retrained) RTF and first-audio time; Pocket TTS Polish 6L fp32/int8 RTF; Supertonic 3
   pl via sherpa-onnx.
2. GTX 970 (night window): Chatterbox Multilingual fp32 VRAM peak and RTF on Polish; XTTS-v2 RTF (private-use
   reference); confirm `torch==2.14.1+cu126` imports and sees the GPU.
3. Listening comparison on one public-domain clip: Piper vs Pocket PL vs Chatterbox ML vs Edge (reference).

## 7. Not verified (open items)

- Any number on our hardware (nothing is measured yet).
- The chatterbox.cpp benchmark table (seen only in a search snippet; the repo URL 404s).
- Whether sherpa-onnx's packaged Polish Piper voices are the retrained versions.
- Whether `fix_duration` in F5 includes the reference audio length.
- XTTS `speed` parameter and parameter count (from general knowledge, not re-checked today).
- Polish quality of Chatterbox Multilingual, S1-mini, Supertonic 3 and VibeVoice Realtime (no published score).
- ISD 2026 F5-Polish paper numbers (PDF 403).
- The hardware behind the soniqo RTF figures and the unnamed "desktop CPU" in the Pocket TTS Polish card.
- Whether "Google polski" in Chrome works offline; whether Edge's multilingual voices speak Polish.
- Whether community ggml/Vulkan TTS ports run on Maxwell.
