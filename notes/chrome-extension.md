# Chrome extension for live lektor (voice-over) on YouTube, Netflix and other sites

Research notes, 2026-12-21. Desk research only: nothing installed, nothing measured. Every claim has a URL.
Number labels: **published** means someone else's figure (the source is cited), **estimate** means my own reasoning,
**measured** is not used here because nothing was run. Where a source could not be checked, it says so.

Question from the owner: what could a Chrome extension do for speech synthesis on YouTube, Netflix and other sites, in
real time while watching?

**Short answer.** A lektor extension is technically feasible today. The hard part is not TTS: it is getting timed
subtitle text out of each site, and the terms of service. The page already holds the full subtitle track before the
first line plays, so the extension can translate and synthesise ahead of playback. It reads the track either from the
player's own network responses, intercepted in the page's MAIN world, or from `video.textTracks`, with the
DOM-rendered captions as a fallback. Ducking with `video.volume` works even on DRM video. Good Polish voices in the
browser mean Piper-class VITS models running in WASM (about 63 MB per voice), the OS/network voices, or a local
`lektor serve` companion. Chrome's built-in Translator API can translate into Polish on the device. The built-in Gemini
Nano APIs (Prompt, Summarizer, Rewriter) do not support Polish. Netflix's terms forbid "insert any code … or
manipulate the content", so a Netflix mode is a private, personal tool with no Web Store listing.

---

## 1. Getting subtitle text and timing, per site

### 1.0 Manifest V3 building blocks (apply to every site)

- **Content scripts run in an isolated world** that the page can't see. Code that has to touch the page's JS objects
  (`window.fetch`, `JSON.parse`, player objects) must run in the **MAIN world**. The docs describe it as "the
  execution environment shared with the host page's JavaScript". `world` is available for
  `scripting.executeScript` since Chrome 95 and for registered content scripts since Chrome 102.
  <https://developer.chrome.com/docs/extensions/reference/api/scripting>
  <https://developer.chrome.com/docs/extensions/develop/concepts/content-scripts>
- With `run_at: "document_start"`, a script is injected "before any other DOM is constructed or any other script is
  run". The extension can therefore wrap `fetch`/`XMLHttpRequest`/`JSON.parse` before the player script loads.
  In the main world the page's CSP applies. <https://developer.chrome.com/docs/extensions/develop/concepts/content-scripts>
- **`webRequest` can't read response bodies.** It exposes headers and status only. Blocking `webRequest` is "no
  longer available for most extensions" in MV3, only "to policy installed extensions".
  <https://developer.chrome.com/docs/extensions/reference/api/webRequest>
  Consequence: the only practical way to get subtitle payloads is to **patch `fetch`/XHR in the MAIN world** and read
  the player's own responses, or to re-fetch a URL found in them. This is the standard technique of existing
  userscripts (below).
- MAIN-world code has no extension APIs. It passes data to an ISOLATED-world content script with
  `window.postMessage`/`CustomEvent`, and from there it goes to the service worker. (Standard pattern; same
  scripting docs.)

### 1.1 YouTube

- **Track list.** `window.ytInitialPlayerResponse` (the same shape as the InnerTube player response) holds
  `captions.playerCaptionsTracklistRenderer.captionTracks`. Each track has a `baseUrl` that points at the `timedtext`
  endpoint. An empty list means captions are off.
  <https://unpkg.com/@browserless.io/mcp@1.11.0/build/src/skills/sites/youtube.com/extract-transcript-loeude/SKILL.md>
  YouTube changes these structures often, so plan fallbacks:
  <https://dev.to/hammer_nexon_0e3907d1ade2/building-a-chrome-extension-for-youtube-transcript-extraction-pn>
- **Auto-generated captions** appear in the same list, as ASR tracks. **Auto-translate**: adding `&tlang=pl` (and
  `fmt=json3`) to a track URL returns a machine-translated track. This is a community observation, not documented:
  <https://www.github.com/Tyrrrz/YoutubeExplode/discussions/721>. Invidious builds URLs the same way:
  <https://git.linux.ucla.edu/lug/invidious/commit/842e9fade58414c606b8d97b5050c5f9c9ab77dd>. The official Data API's
  `captions.download` documents `tlang` (machine translation), but it needs OAuth and channel-owner rights:
  <https://developers.google.com/youtube/v3/docs/captions/download>.
- **PO token (important, 2025–2026).** `timedtext` now wants a Proof-of-Origin token (`pot`, plus `c=WEB`). Without
  one it returns **HTTP 200 with an empty body**.
  <https://dev.to/jamhimself/why-your-youtube-transcript-scraper-started-returning-empty-strings-and-how-to-fix-it-in-2026-20ed>
  yt-dlp's guide lists the `web` client as needing a PO token for "Subs". Tokens are bound to the video ID.
  <https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide> (page last edited 2026-07-12).
  Auto-generated captions were reported broken without the workaround:
  <https://www.github.com/iv-org/invidious/issues/4660>.
  **Implication for an extension (my inference, not verified):** don't construct `timedtext` requests yourself. Let
  the YouTube player request captions with its own `pot` (turn CC on programmatically or ask the user to), and
  **read the response from the patched `fetch`/XHR** in the MAIN world. Fallback: the InnerTube transcript endpoint,
  which Invidious calls "not ratelimited" (commit above).
- **Built-in competitor:** YouTube's own **auto dubbing** lists **Polish** as a dub target for English-original
  videos, with no expressive speech for Polish. Polish-original videos can only be dubbed into English.
  <https://support.google.com/youtube/answer/15569972?hl=en>. Where an auto-dubbed Polish track exists, a lektor
  extension has little to add.

### 1.2 Netflix

- **How existing tools do it.** The open-source "Netflix – subtitle downloader" userscript (MIT, about 41.8k installs,
  v4.2.8 of 2024-12-13: "intercept fetch function") <https://greasyfork.org/scripts/26654>:
  - injects code into the page and **wraps `JSON.parse`**. When it sees
    `data.result.timedtexttracks || data.result.textTracks` together with `movieId`, it reads each track's
    `ttDownloadables[format].downloadUrls`;
  - **wraps `JSON.stringify`** on manifest requests (`manifest|licensedManifest`) to add subtitle profiles
    (`webvtt-lssdh-ios8`, `dfxp-ls-sdh`, `simplesdh`, `imsc1.1`), plus optional `showAllSubDubTracks = true` and
    `preferredTextLocale`;
  - then fetches the WebVTT/TTML files directly (`fetch(url, {mode: "cors"})`).
  Source read on <https://greasyfork.org/en/scripts/26654-netflix-subtitle-downloader/code>.
- **Language Reactor** (formerly "Language Learning with Netflix", Netflix + YouTube, Chrome/Edge)
  <https://en.wikipedia.org/wiki/Language_Reactor> doesn't publish its mechanism. **Not verified** how it reads
  subtitles; most likely the same manifest/JSON interception, which is an inference. A general explainer confirms
  that such tools need structured cue data and that Netflix has no API for it:
  <https://dev.to/_funlingo_/how-chrome-extensions-inject-dual-subtitles-into-netflix-and-why-its-harder-than-it-looks-2216>.
- **Seeking/controlling the Netflix player:** *setting* `video.currentTime` triggers Netflix's error screen. Reading
  `currentTime`/`paused` is safe. The community workaround is the internal
  `netflix.appContext…videoPlayer.getVideoPlayerBySessionId(...).seek(ms)`:
  <https://kiwix.lema.org/stackoverflow.com_en_all_2023-11/questions/42105028/netflix-video-player-in-chrome-how-to-seek>.
  A lektor only needs to *read* the time, so this is fine.
- Image-based subtitles (some CJK languages) exist, so text is not always available:
  <https://chrome.google.com/webstore/detail/nflxmultisubs-netflix-mul/pjhnilfooknlkdonmjnleaomamfehkli>.

### 1.3 Prime Video, Disney+, Max

All three serve subtitle files to the browser alongside DRM video. Text subtitles aren't encrypted by Widevine.
Getting them means the same interception game, and it breaks often.

- **Prime Video:** the "Amazon Video – subtitle downloader" userscript has shipped a TTML2→SRT converter since 2022,
  with v2.0.0 "full rewrite" in 2025, which suggests the player receives **TTML2**.
  <https://greasyfork.org/scripts/34885-amazon-video-subtitle-downloader/versions>. I couldn't verify the exact
  endpoint/field names (`GetPlaybackResources`/`timedTextUrls` is folklore, unconfirmed).
- **Disney+:** the "Disney+ Subtitles Downloader" userscript (MIT, last updated 2022-06, may be stale) reads the
  tracks from the player's track picker. <https://greasyfork.org/en/scripts/404223-disney-subtitles-downloader>.
  Segmented WebVTT in HLS is the usual pattern for HLS services:
  <https://forum.videohelp.com/showthread.php?p=2623176>. Not verified for Disney+ today.
- **Max (HBO Max):** the formats changed several times (XML `sdh.xml` → single or segmented `.vtt`), and scripts
  broke as a result. <https://greasyfork.org/discussions/requests/75196-peacock-and-hbo-max-subtitle-downloaders>.
  Dual-subtitle extensions for Max exist:
  <https://chromewebstore.google.com/detail/hgonbljnbdgjdmflachhbplipifagfei>.
- Takeaway: each streaming service is a separate adapter needing ongoing maintenance. Commercial "subtitle
  downloader" extensions list YouTube/Netflix/Disney+/Prime/Max
  (<https://chromewebstore.google.com/detail/flnhbocnpgofdjnmhogoanlilfmeneph>), so it is doable. It is also exactly
  what the terms of service forbid (section 7).

### 1.4 Generic HTML5 `<video>` with `<track>` / TextTrack API

- `video.textTracks` lists tracks (from `<track>` or added by players with `addTextTrack`). Mode `hidden` keeps cues
  active and firing `cuechange` without rendering them. `track.cues` gives the **whole cue list ahead of time**, and
  `activeCues` gives the current line. <https://developer.mozilla.org/docs/Web/API/TextTrack/mode>
  <https://developer.mozilla.org/docs/Web/API/TextTrack/cuechange_event>
  <https://developer.mozilla.org/docs/Web/API/HTMLMediaElement/textTracks>
- This is the clean, ToS-light path for self-hosted players. It also covers **MagneticPlayer's own web client**, which
  plays the owner's files with sidecar subtitles: the best first target.

### 1.5 Sites that render captions as DOM text (fallback)

- A `MutationObserver` on the caption container gives the text **only at the moment it appears**. There is no
  lookahead and no exact end time. This is "live mode": translate and synthesise per line after it shows up, so
  latency is unavoidable (section 5). It works on any site that draws captions as text (also YouTube's own caption
  renderer). It does not work for image subtitles or burnt-in text. (Design inference; the DOM-observer technique is
  what dual-subtitle extensions describe in general terms in the dev.to explainer above.)

---

## 2. Ducking and sync

- **`video.volume` works everywhere, DRM included.** It is a plain media-element property and doesn't touch the
  decoded samples. It changes in steps, so ramp it in ~20–50 ms steps over ~150–300 ms (**estimate**, not measured).
  Caveat (inference): site players (YouTube, Netflix) keep their own volume state and may overwrite it or show a
  mismatched slider. Restore the user's level on pause/seek/unload.
- **Web Audio routing (`createMediaElementSource` → `GainNode`) is not universal.** The element's audio is "re-routed
  into the processing graph", and the element keeps playback control.
  <https://developer.mozilla.org/en-US/docs/Web/API/AudioContext/createMediaElementSource>. The spec says a
  `MediaElementAudioSourceNode` "MUST output silence" if the resource is **CORS-cross-origin** (Web Audio spec
  §1.22.4, checked in the spec text) <https://webaudio.github.io/web-audio-api/>. For **EME/DRM** media the spec text
  says nothing. A W3C thread noted that a CDM "may refuse to output sound any other way but directly to the audio
  hardware" <https://lists.w3.org/Archives/Public/public-audio/2014JanMar/0031.html>. Firefox blocked Web Audio
  readback of EME content in tests <https://bugzilla.mozilla.org/show_bug.cgi?id=1071482>. **Not verified for current
  Chrome + Widevine.** Assume Web Audio on Netflix/Prime/Disney+ may produce silence and don't rely on it.
  Use Web Audio only for the lektor's own voice (and optionally for non-DRM, same-origin/MSE video, where it allows
  smooth ramps or a sidechain-style ducker).
- **`tabCapture`** (Chrome 116+: stream ID in the service worker, consumed in an offscreen document) captures the
  whole tab's audio and **mutes the tab unless you play it back yourself**.
  <https://developer.chrome.com/docs/extensions/mv3/screen_capture>. It is an alternative ducking route (process the
  tab audio in Web Audio). Whether DRM tab audio is captured or silenced was **not verified**. It is overkill for
  ducking anyway.
- **Sync rules (design, estimate-level):**
  - Clock = `video.currentTime`, polled with `requestVideoFrameCallback`/`timeupdate`/rAF. Schedule each cue's audio
    when `currentTime` reaches `cue.start - lead` (lead ≈ the audio pipeline delay, a few tens of ms, **estimate**).
  - `pause` → pause the lektor's audio, keep the duck state. `seeking`/`seeked` → stop current audio, drop the queue,
    re-plan from the new time. `ratechange` → set the lektor's `playbackRate` to match (with
    `preservesPitch = true`) or re-fit. Above ~1.5× read only the essentials (estimate).
  - Ads on YouTube (a different media timeline) and Netflix "next episode" → listen for the source/duration changing
    and reset.

---

## 3. TTS options in the browser

### 3.1 Web Speech `speechSynthesis` and `chrome.tts`

- **`chrome.tts`** plays through the OS engine (SAPI 5 on Windows, macOS, ChromeOS). Voices carry `remote: true` for
  network engines ("higher latency and bandwidth costs"). Extensions can **provide** voices with `ttsEngine`.
  Playback only: the page describes no way to get the PCM back. <https://developer.chrome.com/docs/extensions/reference/api/tts>
- **Chrome desktop's "Google" voices** (19 voices, 15 languages, **published**) "require online access". They break on
  utterances "longer than 14 seconds" and give no boundary events.
  <https://raw.githubusercontent.com/readium/speech/HEAD/docs/WebSpeech.md>. Whether **"Google polski"** is among
  them is **not verified** by any source I found. Check with
  `speechSynthesis.getVoices().filter(v=>v.lang.startsWith('pl'))`. `localService=false` marks network voices:
  <https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService>.
- **Windows:** the Narrator natural voices for Polish are **Paulina (F) and Adam (M)**, Windows 11 22H2+, installed
  per voice. <https://support.microsoft.com/en-us/Accessibility/windows/narrator/appendix-a-supported-languages-and-voices>.
  Readium says Windows natural voices "aren't properly listed in Chrome or Firefox" and appear only in Edge (online)
  <https://raw.githubusercontent.com/readium/speech/HEAD/docs/WebSpeech.md>. Classic SAPI "Microsoft Paulina" (Polish)
  is listed by Microsoft <https://support.microsoft.com/en-us/help/22805>.
- **Edge:** "over 250" online natural voices across 75 languages (**published**, April 2024), all needing network
  (Readium above). Azure lists the Polish neural voices Zofia/Marek/Agnieszka
  (<https://learn.microsoft.com/sk-SK/azure/ai-services/speech-service/index-text-to-speech>). That Edge exposes them
  as "Microsoft Zofia Online (Natural)" is **not verified**. They are cloud voices either way.
- **Linux:** Chrome uses speech-dispatcher (often espeak-ng). The voice list is often empty until `voiceschanged` or
  a reload. Snap Chromium may show none. espeak voices lack `lang`.
  <https://groups.google.com/a/chromium.org/g/chromium-discuss/c/HsYS5oVmOFc>
  <https://bugs.launchpad.net/ubuntu/+source/chromium-browser/+bug/1792300/comments/9>. Practically: robotic Polish
  (espeak-ng), unless the user configures speech-dispatcher with Piper/RHVoice.
- **ChromeOS:** ChromeOS voices, Android voices (50+ languages), Natural and eSpeak voice sets. Packs sometimes vanish
  after updates. Android voices can take "up to a minute" for the first utterance (Readium above). Polish not
  specifically confirmed.
- **Verdict:** usable as a zero-install fallback. But there is no audio buffer (you can't measure duration before
  speaking, so you can't fit the text to the gap), and quality and availability depend on the OS. Network voices also
  send subtitle text to Google/Microsoft.

### 3.2 On-device neural TTS in WASM/WebGPU

| engine | Polish? | size | speed | notes |
|---|---|---|---|---|
| **Piper** (VITS) via `piper-tts-web` / onnxruntime-web | **yes**: `pl_PL` darkman, gosia, mc_speech (medium) <https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL> | `pl_PL-darkman-medium.onnx` **63.2 MB** (**published**, file listing) <https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL/darkman/medium>; ORT WASM ~10 MB (**published**, user report) <https://github.com/rhasspy/piper/issues/352> | darkman-medium ≈ **43× real time** on desktop CPU ONNX (**published** by a third-party model card; native, not browser; it says it isn't a product latency figure) <https://huggingface.co/shefowl/neutts-nano-polish>. Persian Piper voice RTF **0.153** on i7-1255U native (**published**, cited via search summary, primary paper not opened). Browser WASM: no published Polish number; **estimate** 3–10× slower than native, still faster than real time | `piper-tts-web` caches voices in OPFS, `predict({text, voiceId})` → WAV blob <https://github.com/Mintplex-Labs/piper-tts-web>; code licence not stated on README |
| **sherpa-onnx WASM** | yes (runs all Piper models, the team says) | wasm module **11.5 MB** (**published**) <https://github.com/rhasspy/piper/issues/352> | not published | official HF Spaces demos for English/German Piper <https://huggingface.co/spaces/k2-fsa/web-assembly-tts-sherpa-onnx-en/blob/main/index.html>; build docs <https://k2-fsa.github.io/sherpa/onnx/tts/wasm/index.html> |
| **MMS-TTS pol** (Meta VITS) via transformers.js | yes | 36 M params (**published**, same third-party card) | ~55× real time native CPU ONNX (**published**, same card) | **CC-BY-NC 4.0** <https://huggingface.co/facebook/mms-tts-pol/tree/da65875aa1a28503bc190f0ec9f2c3c08f1b4fa1>; an ONNX/Xenova conversion for `pol` not confirmed |
| **Kokoro-82M** via kokoro.js (transformers.js) | **no** (kokoro.js lists 20 US + 8 UK English voices) <https://github.com/hexgrad/kokoro/tree/main/kokoro.js> | ONNX files 86 MB (q8f16) to 326 MB (fp32) (**published**) <https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/main/onnx> | RTF 0.2–0.4 WebGPU on M2, ≈1.1 WASM q8 1-thread on x86 (**published** by an aggregator with unclear method; treat as unverified) <https://voicechanger.live/text-to-speech/benchmarks> | good English quality; irrelevant for Polish |

RTF = synthesis time ÷ audio duration, lower is better. "N× real time" = 1/RTF, higher is better. 1× is the
threshold for keeping up.

- Practical browser setup: run TTS in a **dedicated worker inside an offscreen document** or in an extension page.
  Offscreen reasons include `AUDIO_PLAYBACK` and `WORKERS`. Only one offscreen document per extension. An
  `AUDIO_PLAYBACK` document is closed after 30 s of silence (Chrome 109+).
  <https://developer.chrome.com/docs/extensions/reference/api/offscreen>. Alternative: play the audio from the content
  script, since an `<audio>`/AudioContext in the page tab follows the tab's audio routing. Heavy WASM in the page
  costs the page's CPU.
- MV3 forbids remotely hosted *code* ("external resources must not contain any logic").
  <https://developer.chrome.com/docs/webstore/program-policies/policies>. Model *weights* downloaded at runtime are
  data. The WASM runtime must ship inside the extension package.

### 3.3 Local companion server (best quality)

- **HTTP on localhost** (`lektor serve`, OpenAI-style `/v1/audio/speech`): simplest, and it reuses the CLI's TTS
  "codecs" (Piper native, Chatterbox Multilingual, XTTS, … on the PC/jmpc GPU). Chrome 142 introduced a **Local
  Network Access** prompt; loopback is a separate `loopback-network` permission.
  <https://developer.chrome.com/blog/local-network-access>. That extensions with host permissions are exempt is
  claimed only by a third-party blog (<https://blog.openreplay.com/chrome-local-network-access-lna-permission/>) and is
  **unverified**. Make the requests from the extension's own pages/service worker, not from the content script, and
  test.
- **Native messaging:** Chrome starts the host process and keeps it alive while the port is open. Messages host →
  Chrome are capped at **1 MB** each, Chrome → host at **64 MiB** (**published**).
  <https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging>. 1 MB ≈ 23 s of 22.05 kHz 16-bit
  mono PCM, or ≈17 s after base64 (**estimate**, arithmetic). Fine per cue, but a user-level install step (host
  manifest in `~/.config/google-chrome/NativeMessagingHosts/`) is needed anyway. HTTP is simpler. The real value of
  native messaging is that the extension can start the server on demand.
- The companion can also run on **jmpc over the LAN**, reusing MagneticPlayer's "LAN only" model. That hits the LNA
  prompt for private addresses (same blog post).

---

## 4. Translation in the browser (Chrome built-in AI, status as of late 2026)

| API | status (**published**) | Polish | model / hardware |
|---|---|---|---|
| **Translator** | stable on desktop since **Chrome 138**, Android since 161 (not WebView) | **yes, `pl` listed** | "expert model", language packs downloaded on demand; not in Web Workers; `translateStreaming()`; top-level + same-origin iframes by default <https://developer.chrome.com/docs/ai/translator-api> |
| **Language Detector** | stable since Chrome 138 (desktop), Android 157 | language list not published; accuracy "low" on very short phrases | small model, may already be present <https://developer.chrome.com/docs/ai/language-detection> |
| **Summarizer** | stable since Chrome 138 | **no**: en, ja, es, de, fr only | Gemini Nano <https://developer.chrome.com/docs/ai/summarizer-api> |
| **Prompt API** | extensions: Chrome 138; web: Chrome 148 | **no**: "en", "ja", "es", "de", "fr"; more "in development" | Gemini Nano <https://developer.chrome.com/docs/ai/prompt-api> |
| **Rewriter / Writer** | developer **origin trial**, Chrome 137–148 | not stated (examples en/ja/es) | `length: "shorter"` exists, which is exactly the lektor's need, if Polish arrives <https://developer.chrome.com/docs/ai/rewriter-api> |

Status summary table: <https://developer.chrome.com/docs/ai/built-in-apis> (it conflicts on Proofreader and on the
Prompt API date: table vs section text).

Gemini Nano hardware (**published**): Windows 10/11, macOS 13+, Linux, Chromebook Plus; **≥22 GB free** on the
profile volume; GPU with **strictly more than 4 GB VRAM**, *or* CPU with **≥16 GB RAM and ≥4 cores**; unmetered network
for the first download. <https://developer.chrome.com/docs/ai/get-started>. For comparison, jmpc's GTX 970 (4 GB)
fails the GPU rule by definition ("strictly more than 4 GB"). The CPU path depends on its RAM, not checked here.
Translator/Language Detector are "expert models" with no published hardware threshold (same page).

Consequences for lektor:
- EN→PL translation on-device in Chrome: **yes**, free, offline after the pack download. Per-line latency is **not
  published** (no source found). Measure with `performance.now()`; the warm/cold first call will differ.
- **Shortening Polish lines with built-in AI: not possible today** (Gemini Nano doesn't do Polish). Options: shorten
  the English source with Rewriter/Prompt *before* translating (English is supported), use a faster TTS rate, or run
  the shortening LLM in the companion server.
- The Translator API isn't available in workers. Call it from a document: the offscreen doc or an extension page.
  Whether it is exposed in offscreen documents is **not verified**; the docs only say "top-level windows" and
  same-origin iframes.

---

## 5. Real-time budget

- **Full track known ahead (YouTube manual/ASR tracks after load, Netflix/Prime/Disney+/Max files, `<track>`):** the
  whole cue list arrives before or at playback start. Pipeline per cue = translate → (shorten) → synthesise → measure
  duration → fit (rate/trim) → schedule. With Piper at even 5× real time in WASM (**estimate**), a 3 s line takes
  ~0.6 s. The extension can keep a **rolling lookahead window** (e.g. the next 60–120 s, **estimate**) and stay far
  ahead. After a seek, the first line at the new position is late by one pipeline pass (~0.5–1.5 s, **estimate**):
  drop it or start mid-gap. Translating the whole track up front is cheap (text). TTS of a 2 h film in advance is
  ~1,500 cues (**estimate**) and is better done lazily.
- **Live / DOM-only captions:** the text appears when it should already be spoken. Added delay = translate + TTS
  first-chunk latency (+ the caption's own ASR lag on live streams). Yandex says its live-stream translation lags "by
  a few seconds" <https://medium.com/yandex/yandex-browser-live-stream-translation-principles-and-differences-to-on-demand-video-dubbing-df9c131eb5b0>
  (**published**, qualitative). Expect the lektor to run ~1–3 s behind (**estimate**). That is acceptable for a
  lektor style (the original voice stays audible), poor for dubbing.
- **Fit loop in the browser:** with a WASM or companion TTS you get an AudioBuffer, so you know the real duration and
  can re-fit before the cue starts (rate up to ~1.2–1.3×, or ask for shorter text). With `speechSynthesis` you can't.
  That is the main reason to prefer buffer-producing TTS.

---

## 6. Existing products doing voice-over of video

| product | what | how | local/cloud |
|---|---|---|---|
| **Yandex Browser video translation** | voice-over of YouTube and others into Russian (also EN/KK). Since 2026-07 voice-preserving from 7 more source languages | ASR → text clean-up (drops sound descriptions, regroups phrases) → MT → TTS synced to the video; recorded video takes "a few minutes", live streams lag a few seconds <https://medium.com/yandex/bridging-the-language-gap-with-neural-translation-of-videos-images-and-text-85ad5a02111c> <https://www1.ru/en/news/2026/07/01/iandeks-brauzer-teper-perevodit-video-s-7-iazykov-i-soxraniaet-zivye-golosa.html>; ~1.7 M monthly users (**published** by the same news page) | cloud |
| **Voice-over Translation (VOT)**, ilyhalight (MIT, based on sodapng's) | brings the Yandex voice-over to any browser as a userscript or extension; separate volume sliders, **adaptive ducking** of the original, subtitles export (srt/vtt/ass/json); targets **ru/en/kk only**; videos under 4 h | calls Yandex servers through the `vot-worker` proxy and a media proxy <https://raw.githubusercontent.com/ilyhalight/voice-over-translation/master/README.md> | cloud (Yandex) |
| **Language Reactor** | dual subtitles, dictionary, playback control on Netflix/YouTube; not a voice-over | undocumented <https://en.wikipedia.org/wiki/Language_Reactor> | mixed |
| **YouTube auto dubbing** | platform-side AI dubs; Polish as a target for English videos | <https://support.google.com/youtube/answer/15569972?hl=en> | cloud (Google) |
| **ALLPlayer "Lektor AI"** (Polish desktop player) | turns SRT into a narration track, **pre-generated** per film ("generation time depends on the length of the movie"), 30 languages incl. Polish (10.0.2+), 200,000-character limit, micro-payments; 9.6 exports MKV with an AI track and clones your own voice | started on ElevenLabs, now "various TTS systems based on the MIT license", e.g. Chatterbox <https://allplayer.org/features/ai-powered-voice-over>; price from 3.11 zł/title per <https://www.instalki.pl/news/software/allplayer-9-5-lektor-ai-nowosci-pobierz/>, 6.90 zł per <https://android.com.pl/tech/679529-lektor-ai-storytel-allplayer/> (**published**, they disagree); old IVONA subtitle reader since 2006 <https://www.allplayer.org/features/speech-synthesizer> | cloud ("Offline mode: No") |
| **Chrome Web Store subtitle dubbers** (DubSound, AI Video Dub, OmniDub, Netflix Subtitle Reader, CaptionSpeaker…) | read or translate captions aloud on YouTube (some on Netflix). AI Video Dub claims Microsoft Neural TTS, 70+ languages, Google sign-in | store listings only, not inspected <https://chromewebstore.google.com/detail/diplpdjiafnbgbgajlkapnikpmenhanh> <https://chromewebstore.google.com/detail/fmedgpejjgkaeobnibnmfffihondbima> <https://chromewebstore.google.com/detail/ggemhdpamclclgfenglmbejnohlngilo> <https://chromewebstore.google.com/detail/netflix-subtitle-reader/nojfahlnglkmiiabjepnejgcgaonolcc> | mostly cloud (unverified per item) |
| **Rask, ElevenLabs Dubbing** | offline (non-real-time) dubbing of uploaded videos for creators | not researched in detail here; covered in `notes/prior-art.md` scope | cloud |

No product found that does **on-device Polish lektor in the browser**. The niche is open, but the listings above were
not inspected deeply.

---

## 7. ToS, legal, DRM limits

- **Netflix Terms of Use** <https://help.netflix.com/legal/termsofuse>: §1.8 forbids, among other things:
  (ii) "archive, reproduce, distribute, modify…"; (iii) circumvent content protections; (iv) "use any robot, spider,
  scraper or other automated means"; (vi) "**insert any code or product or manipulate the content of the Netflix
  service in any way**"; (vii) "use any data mining, data gathering or extraction method". §1.4: personal,
  non-commercial use only. Extensions aren't named, but MAIN-world fetch/JSON hooks are plainly "inserting code".
  Dual-subtitle extensions exist and are tolerated in practice; that tolerance is not a right.
- **YouTube Terms** (effective 2022-01-05; read in the Polish version)
  <https://www.youtube.com/static?template=terms>: no accessing/reproducing/downloading content beyond what the
  Service allows; no circumventing or interfering with the Service; no "automated means"; private, non-commercial
  viewing allowed.
- **Chrome Web Store policies** <https://developer.chrome.com/docs/webstore/program-policies/policies>: "Do not
  encourage, facilitate, or enable the unauthorized access, download, or streaming of copyrighted content"; "Do not
  facilitate unauthorized access to content … circumventing paywalls"; **single purpose**; MV3 **no remote logic**;
  **Limited Use**: transmit user data only as needed for the disclosed purpose, with disclosure. Sending subtitle text
  to a cloud TTS/MT is "web browsing activity" that needs prominent disclosure.
- **DRM:** a lektor never touches the protected audio/video samples. It reads the text subtitles the player already
  received, lowers `video.volume` and plays its own audio, so no Widevine circumvention is involved. Web Audio on DRM
  media may be silent by design (section 2), which is one more reason not to go that way. Legal note: whether reading
  Netflix's subtitle JSON counts as "extraction" under §1.8(vii) is a contract question, not a DRM one. **I'm not a
  lawyer**, and no court/regulator source was checked.
- **Practical stance (recommendation):** a private unpacked extension for the household. Its public/Web-Store version
  is limited to `<track>`/TextTrack sites, MagneticPlayer's web client and DOM-caption mode. The Netflix/Prime/Disney+
  adapters stay optional and unpublished.

---

## 8. Recommended architecture and minimal prototype

### Architecture

```
page (MAIN world)            content script (ISOLATED)        offscreen doc / extension page        optional
 ├ fetch/XHR/JSON hooks  ──▶  ├ site adapter → Cue[]      ──▶  ├ Translator API (EN→PL)            lektor serve
 │  (YT, Netflix, …)          ├ clock: video.currentTime       ├ TTS backend:                      (localhost / jmpc)
 └ player API reads           ├ scheduler + duck (volume)      │   piper-wasm | sherpa-wasm |      ├ /v1/audio/speech
                              └ plays PCM (AudioContext)   ◀── │   speechSynthesis | HTTP → serve  ├ shorten (LLM)
                                                               └ fit: measure → rate/shorten       └ cache
```

- **Adapters** return one shape: `{start, end, text, lang, final:boolean}[]` plus `lookahead: "full" | "live"`.
  Priority: TextTrack (generic) → site adapter (YouTube interception; Netflix optional) → DOM observer.
- **Text pipeline** (same as the CLI): normalise (drop `[music]`, speaker dashes, line breaks) → translate →
  lektor rules (numbers, abbreviations) → fit loop. Share the logic with the CLI by writing it once in TypeScript, or
  keep it in `lektor serve` and make the extension thin.
- **TTS tiers:** (1) `lektor serve` (best voices, real fit loop with LLM shortening); (2) Piper WASM in the offscreen
  document (offline, Polish, ~63 MB per voice); (3) `speechSynthesis` (zero install, no fit).
- **Ducking:** `video.volume` ramp to ~25–35 % of the user level during speech (**estimate**, tune by ear;
  configurable), restored after a short tail. Never Web Audio on the site's element by default.
- **Cache:** keyed by (site, video id, track lang, cue hash, voice) in IndexedDB, so rewatching costs nothing.

### Minimal prototype plan (fits plan item H)

1. **Local test page** (no ToS issue): `proto/ext-test/index.html` with a public-domain clip + `<track>` VTT. Unpacked
   MV3 extension: content script reads `textTracks` (mode `hidden`), schedules cues against `currentTime`, ducks
   `video.volume`, speaks with `speechSynthesis`. Goal: sync, pause/seek/rate handling.
2. Swap TTS for **Piper WASM** (`piper-tts-web` or sherpa-onnx) in an offscreen document with `pl_PL-darkman-medium`.
   Measure cold load, per-cue synthesis time and RTF on the laptop (i7-1265U). Record **measured** numbers in
   `notes/bench.md`.
3. Add the **Translator API** (EN track → PL), measure per-line latency warm and cold, plus availability on the laptop
   and jmpc.
4. Add the **`lektor serve` backend** (HTTP) and the fit loop with real durations. Check the LNA prompt behaviour.
5. **YouTube adapter** via player-response interception (captions toggled on by the player itself). Test with a
   Creative-Commons video only.
6. Netflix adapter only if the owner wants it, kept private.

Open questions for the owner: is a private-only Netflix mode acceptable given §1.8(vi)? Is MagneticPlayer's web client
the primary target (cleanest), with YouTube second?
