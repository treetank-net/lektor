# lektor: research week status (source of truth for every wake-up)

Started 2026-12-21 20:00 CET. Owner away until ~2026-12-28. **Final report due 2026-12-28 ~18:00 CET**:
`REPORT.md` (+ `report.html` with audio samples), then a summary message in the chat.

Owner's ask (2026-12-21, Polish, paraphrased): name "lektor" (working). Look at how FastDub does it. Consider both
real dubbing and lektor (single voice-over). Check how much we can run on our own machines, how much in real time.
What could a Chrome extension do for synthesis on YouTube / Netflix / other sites. Show the result after a week.
Design direction agreed earlier: small CLI like ffmpeg, orchestrating external "codecs" (TTS and LLM backends via
OpenAI-style HTTP or a command template), own logic = lektor text, duration-fit loop (measure real audio, LLM
shortens by X%), placement in actors' pauses, ffmpeg ducking mix, cache, `--progress json`. MagneticPlayer calls it
as an optional external tool.

## Where the owner wants to get (from the MagneticPlayer session, 2026-12-21 18:19–19:15)

- Starting question: narration audio instead of subtitles, and which AI runs on **his machines and on typical
  people's PCs** (no GPU, Windows, old laptops). The report must answer this first, with measured numbers.
- Reuse the subtitle-translation thinking from MagneticPlayer (`docs/plan-subtitle-generation.md` there: batches with
  context, validators, the "check and shorten to N chars" step); lektor text = same mechanism with a time limit.
- Separate project; **the CLI is the integration** (agent stays light: it installs on family PCs/Windows). Agent
  passes aligned subs, Whisper word timings (`--timings`) and its chosen LLM backend; reads `--progress json`.
- ffmpeg-like: no bundled models, external "codecs" (OpenAI-style HTTP or a command template). Owner's hunch:
  FastDub would gain from being a thin wrapper like that; maybe show lektor to its author later.
- Value we add (gap found in prior art): measure real audio → LLM shortens by X% → re-synthesise; Polish lektor
  style (one voice, skip interjections, read in actors' pauses using Whisper word timings); cache; progress.
- Market signal: ALLPlayer sells a paid "AI lektor" from .srt in Poland.
- Open decisions for the owner (ask in the report, don't decide): public repo location (gitlab.com/treetank?) and
  final name (lektor vs narrate).

## Rules for this week (re-read every wake-up)

- Write only in `~/projects/personal/lektor/`, the scratchpad, `jmpc:~/.cache/lektor-bench/`,
  `~/.cache/lektor-bench/` (laptop). No `rm` (move to `_trash/`), no push, no remote, no git checkout/reset.
- Don't touch MagneticPlayer repo or the jmpc agent (no restart). No tokens printed.
- **jmpc CPU/GPU**: the archive Encode task has priority. Benchmarks on jmpc only 01:00–07:00, only if nothing is
  playing (`/api/player/status`, casts), pause the Encode task first (`POST /api/tasks/<id>/pause`) and ALWAYS resume
  it after (log both in `notes/jmpc-log.md`). Owner 2026-12-25: GPU runs need not care about the Encode task. Keep jmpc disk use < 15 GB (58 GB free at start).
- Laptop: heavy work with `nice -n 19`, one heavy job at a time, bounded with `timeout`. At most 4 threads, on the slow cores: `taskset -c 8-11` and OMP_NUM_THREADS=4 (owner, 2026-12-29: do not choke the CPU).
- Downloads (pip sdists, repos) go into fresh dirs under `~/.cache/lektor-bench/src/`, read as data.
- Public repo hygiene from day one: no titles from the owner's disk, examples from public-domain films only.
- Every number in notes: what it measures, compared to what, higher better/worse (owner's rule).
- Separate **measured** / **published** / **estimate** everywhere.

## Plan (tick when done, add findings to notes/)

- [x] A. FastDub: download source, read how it handles timing, ducking, engines → `notes/fastdub.md`
- [x] B. Other tools (VideoLingo clone at ~/projects/personal/VideoLingo, pyvideotrans, open-dubbing, TTS Audio
      Suite, subtoaudio): how each fits speech into slots, how they plug engines → `notes/prior-art.md`
- [x] C. Dubbing vs lektor: what real dubbing needs (vocal separation, diarization, per-speaker voice cloning,
      emotion, timing) and cost of each piece → `notes/dubbing-vs-lektor.md`
- [x] D. Polish-capable TTS landscape 2026 (Piper, Chatterbox Multilingual, XTTS-v2, F5 pl, Fish/OpenAudio,
      CosyVoice, VibeVoice, sherpa-onnx, MMS…): license, size, languages, streaming, Maxwell/CPU fit,
      OpenAI-compatible servers → `notes/tts-landscape.md`
- [~] E. Benchmarks laptop CPU (Piper ×3 + Pocket pl done, notes/bench.md; Pocket 4-thread re-run pending) (i7-1265U): Piper, Chatterbox CPU, XTTS CPU, Kokoro(en), Demucs → `bench/` +
      `notes/bench.md` (RTF, time to first audio, RAM, samples)
- [~] F. Benchmarks jmpc (GTX 970 4 GB, i7-6700) at night: Chatterbox/XTTS/F5 GPU, Demucs GPU.
      Night 1 scheduled (timer 01:05, jobs: Chatterbox GPU default + cloned, Pocket CPU fp32/int8, Demucs GPU/CPU
      5 min); see notes/jmpc-log.md. Next morning: fetch out/, ASR-check wavs on the laptop, write notes/bench.md
- [ ] G. Real-time feasibility: per-cue latency vs subtitle lookahead, streaming TTS → `notes/realtime.md`
- [~] H. Chrome extension (research note done 20:12; prototype pending): subtitle access (YT, Netflix, Prime, Disney+, generic <track>), in-browser TTS (Web
      Speech/chrome.tts, Piper/sherpa WASM, Kokoro.js WebGPU), local `lektor serve`, ducking, built-in Translator
      API, existing extensions, ToS/DRM limits → `notes/chrome-extension.md`; prototype on a local test page
- [~] I. Design doc (draft written) `docs/design.md` (CLI, codecs, fit loop, mix, cache, MP integration, extension mode)
- [~] J. Prototype `proto/lektor.py` works end-to-end on a 15 s smoke test (rules and `claude -p --model haiku`);
      next: Polish test subs for the clip (`bench/make_test_subs.py`: Whisper medium en → LLM pl), full 15-min run
- [ ] L. Owner's ask 20:42: voices "so-so" → (1) voice library / picker: any reference WAV as a voice (cloning TTS:
      Pocket pl CPU, Chatterbox GPU; tts_server.py `voices/<name>.wav`); (2) take a voice from the film itself:
      Demucs vocals + Whisper segments → clean 6–12 s refs per actor (refs in jmpc:src/refs/ before 01:05);
      (3) voice conversion: fast Piper (keeps timing) → ChatterboxVC to the target timbre; compare with direct
      cloning. Research note `notes/voice-cloning.md` (Seed-VC, OpenVoice v2, RVC, kNN-VC, Chatterbox VC: licence,
      CPU/GPU, Polish, real time) + listening page section. Ethics/licence: actors' voices only for personal use.
- [ ] M. Owner's ask 20:45: follow the actor's delivery (shout ≠ whisper); flat lektor stays the low-end default.
      Routes: (1) measure each original line (Demucs vocals: loudness, pitch, range) → drive gain/tempo/ducking and
      Chatterbox `exaggeration`, plus LLM emotion tags; (2) the actor's own line as the cloning reference (per-line);
      (3) expressive speech-to-speech (SeamlessExpressive: check Polish/licence, note only). Metric: `bench/prosody.py
      score` = correlation original↔Polish of loudness / median pitch / pitch range (1 follows, 0 monotone).
      Night 1: `jmpc-perline` (flat / mapped / perline, 24 cues of the first 5 min) if prep_film_refs.sh finishes.
- [~] N. Owner's ask 21:17: voices by gender / per actor. Done: voiceover mode (`--voice-f/--voice-m`), gender
      from the original line's pitch with a per-film 2-cluster split (NOTLD scene 2:10-5:30: split 174/195 Hz,
      36/40 lines decided by pitch, LLM guess almost always "u"). Owner 21:29: ducking −14 dB OK; one narrator voice is fine for lektor mode; for cloning he prefers voices taken
      from the recording with speakers identified. Built: proto/diarize.py (ECAPA + agglomerative) + lektor
      --speakers/--speaker-voice; demo bench/run_speakers_demo.sh. Next: diarization (speaker clusters by voice
      embedding, not pitch) → one voice per speaker, cloned from that speaker's lines in dub mode; radio/phone lines.
- [ ] O. Owner 21:33: lektor = standalone speech processor for films, lektor AND dub, user's choice (design updated).
      Context: lines lost meaning ("situation gets lost"); Haiku had no film context. Done: context pass, translate+adapt
      in one pass from en, speakers/SDH sounds/previous lines in the prompt, SDH-aware parsing. Next: SDH subtitle
      version for NOTLD (OpenSubtitles HI), audio-event tagging (PANNs/CLAP on no_vocals), ask owner which lines were
      unclear and why; owner offered lektor-craft notes (collect them in notes/lektor-craft.md).
      Owner 21:41: the opening (time change) was out of context, "What?" was not read as "Co?", the radio lacked
      context; he prefers context reaching the translator over line-by-line notes. Done: drop only wordless sounds,
      shorten only to complete sentences, looser char budget (1.05 × slot × cps, max speed 1.2), "Radio:" labels
      kept as speaker. Old run had "Co?" dropped, "Zmianę czasu przenieść na początek lata.", radio "Eee… Wracamy".
- [ ] L. Prosody "score" from a corpus (owner 2026-12-22/23). Target design: classify the English line's tone ->
      search a Polish sample of matching tone -> fit melody + tempo curves to the original under an audio-quality cost
      (stretch 0.67-1.5x, +-8 st, VC flattening x0.61-0.72). LLM may drive the search / pick from readable comparison
      plots, or stay out of the loop if rules do as well (test running: bench/llm_pick.py, notes/learning/pick.md).
      Owner 00:09: the target device will NOT hold the corpus, only a compact digest that works best for our method:
      measure accuracy vs. size (full bank -> per-utterance descriptors -> clustered templates per syllable count /
      accent position / end type / emotion), no audio needed; check what the CC BY-NC-SA licence allows for a digest.
      State 2026-12-23 00:50 (owner's blind ratings, notes/learning/naturalness.md): voice sample fine, film score is the weak
      part (~-0.8 of 5), rating follows pitch range (n=6: 3.6 st -> 2.0 ... 5.8 st -> 4.0). NEXT: (1) same 6 film lines,
      film voice, 4 melodies: Edge's own / one corpus sentence, no averaging / blend widened to normal range / actor's melody;
      (2) automatic measures, each checked first against the owner's 30 ratings + 14 pairs: actor match (accent place, range,
      end direction, pauses), melody critic (real vs mismatched melody, pitch + lengths only), emotion match original vs dub;
      (3) cut endings are in the source before VC (Edge "tak" cut); "ibis" needs phonetic spelling for Edge.
- [ ] K. Final `REPORT.md` + `report.html` (samples), message to owner

## Log (newest last, one line per wake-up that did something)

- 2026-12-21 20:05 repo created, plan written.
- 2026-12-21 20:40 A+B done (notes/fastdub.md, notes/prior-art.md); D and H running as background subagents.
- 2026-12-21 20:14 C done; H research done (subagent); design draft; Piper laptop bench done (RTF 0.05-0.12); ASR intelligibility check running; PD clip ~/.cache/lektor-bench/clips/notld-15min.mp4 (Night of the Living Dead 1968, archive.org).
- 2026-12-21 20:16 D done (subagent, notes/tts-landscape.md). Candidates to bench next: Piper (done), Pocket TTS Polish (shefowl/pocket-tts-polish-6l, CPU cloning), Chatterbox via devnen/Chatterbox-TTS-Server on jmpc (torch 2.14.1+cu126 = last with Maxwell), XTTS-v2 reference only. Piper voices downloaded today (should be the retrained clean ones; verify date on HF). Moved to its own session (CLAUDE.md); old-session cron deleted. The ASR check of Piper outputs (bench/asr_check.py, medium, laptop) was still running in the old session: re-run it if out/laptop-piper-*/asr.json is missing.
- 2026-12-21 20:35 new session: ASR check of Piper outputs re-run (background, laptop, Whisper medium); proto/lektor.py written and smoke-tested; bench/make_test_subs.py written (runs after ASR).
- 2026-12-21 20:31 read the MagneticPlayer session (owner's intent → STATUS); jmpc venvs + weights installed; night-1 timers set on jmpc (self-running, no wake-up needed at 01:00); laptop queue running: ASR Piper → Whisper subs for clip → Pocket fp32/int8 → ASR Pocket.
- 2026-12-21 20:50 owner online: listening page (~/.cache/lektor-bench/listen), interchangeable TTS codecs + tts_server.py; Pocket pl laptop 1 thread: RTF 0.68 fp32 / 0.44 int8 (re-run with 4 threads pending); items L (cloning/VC) and M (expressiveness) added; prep_film_refs.sh running (transcribe → translate → demucs → cues → jmpc).
- 2026-12-21 21:25 test subs switched to the fitted OpenSubtitles track from MP research (DVD clip, 68 cues, LLM pl); film demo (Pocket vs Piper, 15 min) running; voiceover mode with gender detection tested on the first scene; prep for jmpc queued after the demo.
- 2026-12-21 21:55 script rules fixed after owner feedback; diarization 0.45 gave 28 clusters for 2 people + radio →
  --min-seconds (dissolve small clusters) + SDH labels as speakers; at 0.3/15 s Johnny and Barbra separate, errors on
  short shouted lines. Re-running the speakers demo and the 15-min demo from en.srt with context.
- 2026-12-21 22:05 owner 21:53: no micro-optimising of lines, natural text and the old film's pace; two narrators per
  scene help with back-and-forth; narrator gender per speaker, two men → two different timbres, also in lektor mode;
  1:1 timbre matching is a separate topic. Done: cast mode (--speakers + --voice-m/--voice-f pools; Piper darkman and
  mc_speech are both male ~110 Hz, gosia ~203 Hz and the Pocket card voice ~239 Hz female), units = sentences (run-on
  cues merged), prompt asks for natural pace. Speakers demo 0.3/15 s: 3 voices (Johnny, Barbra, radio), "Co?" read.
- 2026-12-21 22:10 owner 22:05: the goal is to integrate existing tools and write as little as possible ourselves
  (write only where others do it badly); 22:07: Whisper input is fine (cheap, no subtitle copyright issues).
  Direction: lektor = add-on to open-dubbing (Softcatalà): its ASR/pyannote/gender/casting/TTS/utterance JSON +
  --update; ours: LLM translation with context (VideoLingo prompts), lektor mix (duck), text-side fitting.
  Installing venv/od; pyannote 3.1 needs the owner's HF token (gated model), asked.
- 2026-12-21 22:50 owner: Edge TTS sounds good but intonation is "school theatre"; wants acted intonation that is not
  an English calque. Experiments on the listening page (12 lines, Edge + Praat PSOLA): "krzywa" (actor's F0 curve)
  = wobbly (owner), "energia" (level/range/loudness from the actor, Polish shape kept) = "quite good"; "nacisk"
  (actor's prominent words via Whisper+pitch/loudness -> LLM picks Polish words -> accent) added. Paid instruction
  TTS (OpenAI/ElevenLabs/Azure) ruled out by owner. Next (12-22): stress words + focus word order in the script
  pass, energy+accent post-processing as a pipeline option (word timings from Edge or Whisper), compare with
  Chatterbox per-line reference from night 1. Also next: open-dubbing + sherpa run (integrations/od_sherpa.py,
  clips/notld-dvd/scene-2m-8m.mp4, src/od-piper-pl.json), Supertonic/Edge in cast mode.

### 2026-12-22 00:10
- Laptop Chatterbox: PyTorch CPU RTF ~36, ONNX CPU ~24; OpenVINO iGPU unavailable (no Gen12 OpenCL driver installed);
  the onnx-community export lacks Polish diacritic embeddings (notes/bench.md). Owner: run on jmpc, keep CPU as the
  compatibility path (`tts_server --device auto`, design.md).
- Per-line-reference dub of 2:00–8:00 done on jmpc (9 min). The 500 was Chatterbox crashing on very short text; fixed
  with a retry. Dialogue-dash split works (candy / "Nie." from two references). Names respelled deterministically from
  the context pass (one line still had "Johnny" in this render).

### 2026-12-22 02:15
Night summary in `notes/morning-2026-12-22.md`: VC moves only timbre (pitch/melody stay the source's) -> per-character
voice profile + register shift + prosody layer + VC; Whisper Polish language-ID works as an accent detector, CER and
speaker similarity do not match the ear; Canora (Kokoro PL) is a viable local source; Edge Multilingual voices are
accented; context padding implemented (bench/context_pad.py), effect for the owner's ear. No jmpc runs until the owner says.
- 2026-12-22 08:35 Owner: "śmigaj" (do something concrete). Built bench/dub_profile.py: sherpa diarization (2 spk) ->
  fixed ~10 s profile per character -> Edge + PSOLA to the character's pitch/range/loudness -> Chatterbox VC (jmpc,
  122 s, Encode paused/resumed) -> mix. Finding: VC pulls pitch toward the profile; choose typical-pitch lines.
  Newest mix on the listening page; details in notes/morning-2026-12-22.md section 6.
- 2026-12-22 22:20 Owner (22:01-22:18): corpus training loop, generalised to "for any corpus in a language and any
  TTS engine, find the synth->target transform with the smallest difference, given the target sentence"; a
  VMAF-like naturalness benchmark. nEMO extracted (4481 utt, 184 min; NO questions/exclamations). Five agents
  (bank, mos, patterns, abs, teach) coordinate via notes/learning/board.md, shared focus set learn/focus.json;
  coordinator alone runs jmpc VC. Meanwhile: rebuild W/F with neighbour FA + new translation, then VC.
- 2026-12-23 10:30 Build v2 (Edge's melody, slowed before VC, 6 takes + Whisper, actor's pauses) is on the main page as
  "nowa wersja", waiting for the owner's ear. Research note `notes/dubbing-weaknesses.md`: next candidates X-Voice (Polish
  text straight to the actor's voice), Seed-VC V1, and the Whisper P(Polish) logit as an accent judge.
- 2026-12-23 13:10 X-Voice (Polish text straight to the actor's voice) beats Edge + VC on Polish sounds in two blind pages. All 14
  lines built (`bench/build_xv.py`), page `listen/czternascie` (best in Polish / closest to the original) waits for the owner.
  Long GPU jobs on jmpc: temperature guard, the card reached 92 C.
- 2026-12-23 14:35 Round 2 chosen by the owner (new takes 7 of 10), scene with all 14 Polish lines at `listen/scena` (`bench/scene_mix.py`),
  waits for his ear. X-Voice round 3 (`build_xv.py ... r3`, data in `learn/xvd`) on jmpc: 52, 7, 27, 42, 20, 6, 59.
- 2026-12-23 15:00 Round 3 chosen, scene rebuilt with it. Owner wants no more rounds of line pages: line 20 gets a new text and I put the
  best take in myself. An agent is working on a measure that needs no ratings (`notes/dub-measure.md`); his choices are its test set.
- 2026-12-23 15:40 Owner: a scene half in English cannot be judged, and the actors' voices change. Whole scene in Polish is being voiced on jmpc
  (`bench/scene_full.py`, data `learn/full`), then a voice-evening test on the 14 chosen clips (`bench/even_voice.py`, `learn/even`).
  New measure: `bench/spk_sim.py`. Next: pick takes with it, mix, page `listen/cala`.
- 2026-12-23 16:18 Owner's idea: turn the original down instead of muting it (lektor style, but with the characters' own voices). He expects
  that to be clearly acceptable and a fit as an extra audio track in MagneticPlayer. The whole scene gets mixed both ways: full dub and
  "original underneath". No change in the MagneticPlayer repo without his word.
- 2026-12-23 17:50 Third build of the scene: whole speeches, one fixed sample per character, pauses set to the actor's (`bench/scene_one.py`,
  data `learn/one`), being voiced on jmpc. The owner's clips 6, 52, 54, 57 stay. Then: `scene_one.py fit`, `scene_full.py mix ... one`, `seams.py`, Whisper check.
  The measure agent ended with a partial result; its computations go on (`~/.cache/lektor-bench/measure/run{2,3}.log`), I finish the note.
- 2026-12-23 18:10 Owner asked for a hand editor of melody and lengths: `bench/curve_editor.py BENCH PORT` (14 lines, drag points and syllable ends,
  instant PSOLA, every version kept in `learn/owner/curves/NNNN.jsonl`, approved ones as `NNNN-good.wav`). His edits show what he changes, so
  they are the best material so far for finding rules; read them after he has done a few lines.
- 2026-12-23 19:50 Third build of the scene ready (`listen/cala`), waits for the owner's fresh ear (24th). Editor: choice of takes, pauses between any words,
  vowel-only stretching, voice refresh. His edits of all 14 lines backed up in `learn/owner/curves-20261223`. Next: livelier takes instead of
  bending, new text for 42, the measure agent's last test (`measure/run3.log`).
- 2026-12-23 20:00 Measure agent finished (`notes/dub-measure.md`): no measure picks the better of two takes (learned from human dubs: 4 of 15 in rounds 2-3,
  guessing 6.2). Measures only reject bad takes; the choice stays with a listener. Its proposed follow-up (human vs neutral synthetic reading) is not started.
- 2026-12-24 00:05 **Same-words test passed** (`notes/dub-measure.md` section 8; rules fixed at 22:11, scored 23:43): the measure prefers the human re-enactment over a flat
  synthetic reading of the same words in 34 of 52 Spanish (0.65, 95 % 0.52-0.77) and 28 of 37 Japanese lines (0.76, 0.60-0.87). It flags flat readings; it is not shown to choose
  between similar takes. Muffling at 500 Hz loses almost nothing (exploratory, 8.5).
- 2026-12-24 00:05 New scene, state: height pilot READY, NOT RUN. After 08:00: `xvcrun.sh liveh` (28 clips, about 19 min; the scratchpad may be gone after a reboot), then
  `scene_live.py pilot2report B`. PASS: `scene_live.py prep B up` -> `learn/liveup`; FAIL: `learn/live/vc-in` is ready (made before 58 was fixed, so run `prep B wide` again).
  Then about 160 clips at 40 s = 1.8 h of jmpc in parts of at most 1650 s, `pick`, `mixes B one`, `seams`, `verdict B trusted`, `page B` -> `listen/porownanie`.
  6 clips exist in `learn/live/vc-out` as a fallback. The owner's clips and 58 are the same in both scenes. `pick`, `mixes`, `verdict` and `page` have never been run.
- 2026-12-24 00:33 Owner likes hand-made hills (55, 10, 60; `bench/hills.py`, page `listen/fale/gorki.html`, notes in `notes/learning/naturalness.md`). 56 needs a better base take: three candidates on the page; if none is good, add line 56 with several takes to the morning run on jmpc.
- 2026-12-24 00:40 Owner's picks with hills: 55, 60, 56 (c or b), 10, clips in `learn/owner/hills-20261224/`. NEXT (morning): a version of the scene with them next to the current one, not overwriting `listen/cala`; then automatic hills on lines he has not heard.
- 2026-12-24 00:45 Owner: his edits of 52 and 54 are melody sketches (stretched and distorted on purpose), not final clips. Morning: put their line + hills on clean takes at the actor's tempo and let him compare; do not replace his clips without asking.
- 2026-12-24 01:00 **Owner is away on the 24th (computer off); nothing is scheduled.** Conclusions: `notes/recipe.md`, section "Melody". Scratchpad scripts (`xvcrun.sh` etc.) copied to
  `~/.cache/lektor-bench/tools-20261224/` (paths inside may still point at the old scratchpad). WHEN HE IS BACK, in this order: (1) scene with his hill clips next to the current one;
  (2) 52 and 54: his sketch's melody on clean takes at the actor's tempo; (3) automatic hills on new lines at three strengths, blind; (4) tempo on the charts: syllables per second and
  lengthened syllables; (5) the height pilot and livelier scene on jmpc, only if still worth it after 1-3. Report due 2026-12-28 ~18:00: start it on the 27th at the latest.
- 2026-12-25 20:00 Owner is back; asked for scores by hand from text and situation. Done: score, check, scene in three versions `listen/scena-akcenty` (`bench/scene_hand.py`, mixes in
  `learn/hand/mix`), emotion test by feature groups. Results: end of `notes/learning/naturalness.md`. WAITING for his ear on A/B/C (key on the page: A control, B now, C mine). His four hill
  clips are in A and C. Slip: the page first overwrote `listen/scena/index.html` (23.12); that page was made again from `scene_mix.py`, audio and video untouched. NEXT: if C wins, use the score
  in the scene; if A = C, place does not matter and strength is enough; then 52/54 at the actor's tempo, tempo on charts, report from the 27th.
- 2026-12-25 19:56 Owner: nEMO emotions are played on demand, not our way. No rules from nEMO; only film speech in context decides (rule in `notes/learning/naturalness.md`).
- 2026-12-25 20:15 Owner heard A/B/C: mostly no difference, no more 4-minute blind tests. "Słucham?" fixed as a question (`bench/scene_ask.py`), page `listen/fragmenty` with 5 short named pieces. WAITING for his ear on it.
- 2026-12-25 20:45 Lines directed after his notes (0, 1, 2, 3, 12, 14-18, 44, 45), `bench/scene_directed.py`, page `listen/fragmenty`. Keep 50 and 51 from "mine". WAITING for his ear.
- 2026-12-25 21:20 Lines written syllable by syllable (`bench/scene_notes.py`): 0, 2, 12, 14-17, 44, 45, page `listen/fragmenty` (now / previous try / new). WAITING for his ear.
- 2026-12-25 21:20 Owner: the fall at the end of a word may be what signals stress, plus the pause after it. Test: "powinna" stressed by 7 single means (`bench/stress_means.py`), top of `listen/fragmenty`. WAITING.
- 2026-12-25 21:45 Third round on `listen/fragmenty` (44, 45, 2, 15, 17 + stress by slowing). WAITING. Idea next: new takes on jmpc for 2 (no comma) and 44, and the voice refresher against the metallic sound.
- 2026-12-25 23:05 Line 0 golden (18 rounds with the owner). Its way of stressing tried on 44, 45, 12 (`bench/scene_accent.py`); line 2 from new takes with "Nojuż" as one
  word (owner's idea). Page `listen/fragmenty`, waiting for the owner's ear.
- 2026-12-25 23:30 Round 3 on `listen/fragmenty`: 45 and 15 accepted (gold), 0/2/12 re-made, 44 waiting for a separate verdict. WAITING.
- 2026-12-25 23:45 Golden: 0 (new), 2, 12, 15, 45. Line 44 in two stronger versions on `listen/fragmenty`. WAITING.
- 2026-12-25 23:50 Line 44 with the melody the owner dictated and a 1 s pause after it. WAITING.
- 2026-12-25 23:55 Line 44: "wściekł" now rises and falls at the end. WAITING.
- 2026-12-25 23:58 Line 44: "wyskoczyłem" accepted; "wściEkł" re-made (peak at the start of "e", "kł" dies away). WAITING.
- 2026-12-25 23:58 Golden: 0, 2, 12, 15, 44, 45, all in the scene `learn/hand/mix/acc`. Rules in `notes/recipe.md`. Next: an automat trial on lines nobody touched, with these rules.
- 2026-12-26 00:05 The owner: the report was a metaphor, NO report needed; what matters is what they hear. First automat trial on 28, 31, 37, 41 (`bench/auto_stress.py`), on `listen/fragmenty`. WAITING.
- 2026-12-26 00:25 Automat round 2 on the same four lines, rules changed after the verdicts. WAITING.
- 2026-12-26 00:35 Automat round 3 on `listen/fragmenty`; the owner stopped for the night. NEXT: their verdict on round 3 (are the short breaks after the stressed word gone, were they unwanted?), then octave slips in other lines, then the automat on more lines. Nothing running.
- 2026-12-26 00:45 Automat round 4: the melody before the stress is kept. Owner: "beautiful, a very good round". NEXT: the same rules on more untouched lines, then octave slips in the other lines. Nothing running.
- 2026-12-28 21:30 The owner is back, asked for the plan and for related work: `notes/prosody-control-2026-12-28.md`. Proposed: automat on ~10 untouched lines; which word to stress from the actor + text; then a trial of a neural PSOLA replacement.
- 2026-12-28 21:45 Automat on ten new lines, "okropny" and "modlić" corrected after the owner's remarks; ProMoNet without adaptation breaks Polish consonants (one line). WAITING for the verdict on `listen/fragmenty`. NEXT: choosing the word (actor + meaning); ProMoNet adaptation on jmpc if the owner wants it. Nothing running.
- 2026-12-28 21:55 Second pass on 53, 39, 23, 35 after remarks; ProMoNet dropped. WAITING for the verdict on `listen/fragmenty` (which "okropny" of three). NEXT: choosing the word from the actor + meaning. Nothing running.
- 2026-12-28 22:20 Third pass (53, 39, 33, 35, 26, 50) on `listen/fragmenty`. WAITING. NEXT: let an LLM fill in what I decide by hand (stressed words, kind of "no", pauses, short sentences) from the whole scene, compare with the owner's remarks as the answer key, then the rest of the lines. Nothing running.
- 2026-12-28 22:35 CHANGE OF DIRECTION by the owner: no more rounds of hand rules; find rules in a corpus, see `notes/learning/corpus-plan.md`. Answer key: `verdicts.jsonl`. WAITING: which source on `listen/korpusy` has real acting. NEXT: align that source, question 4 (short sentences and opening words) first. Nothing running.
- 2026-12-28 22:50 Two plays aligned (Dulska, Rozmowy). First finding agrees with the owner ("no" which leads on is level), first sentence model does not beat the plain one. NEXT: word prominence from a Polish language model with context (`corpus-plan.md`), then pauses. Nothing running.
- 2026-12-28 22:58 Norm of sentences measured, first scene gone through; eight guesses with sound on `listen/dulska`. WAITING: which guesses the owner hears the same way, what was missed. NEXT: the following scenes in the same way; try the height of whole lines from the actor in our scene (his lines spread 2.4 st, in the film 3.8). Nothing running.
- 2026-12-29 00:20 The owner judged the eight pieces (`notes/learning/heard-dulska.jsonl`) and found two pitch errors; the reading is repaired and tested (`bench/play_check.py`), norm recomputed. NEXT: measure word by word (speed, breath, steps) to find anger, then the next scene; line heights from the actor in our scene. Nothing running.
- 2026-12-29 00:16 Lone false readings dropped after the owner's remark on "trzeba"; the norm and the scene numbers hold. NEXT unchanged: anger word by word. Nothing running.
- 2026-12-29 00:18 Anger word by word: no common profile; eight pieces on `listen/gniew`. WAITING: anger or not, for each. NEXT: kinds of anger from these answers, then the next scene. Nothing running.
- 2026-12-29 00:33 Eight pieces judged, sources on acting emotions read (`notes/learning/emotion-sources.md`), meter for air and jaw tried on nEMO. WAITING: `listen/zeby` (through the teeth or not). NEXT: sentence + strongest word, separate kinds of anger. Nothing running.
- 2026-12-29 00:41 The owner hears no speaking through the teeth in the six clips: jaw measure dropped. Their own cues (rushed word, words run together, hard consonant, staircase melody, vibrato) are visible in the numbers (`emotion-sources.md`). NEXT: search the play for the cues one by one, staircase first. Nothing running.
- 2026-12-29 00:43 Staircase melody searched in the whole play. WAITING: what the owner hears in the eight on `listen/schodki`. NEXT: the other cues in the same way (words run together, hard consonant, trembling, rushed word, air). Nothing running.
- 2026-12-29 00:52 Staircase judged: no single meaning. The owner's rule "lecturing adds melody" holds weakly on 64 sentences marked from the text. WAITING: `listen/pouczenia`. NEXT: words run together and the other cues. Nothing running.
- 2026-12-29 11:18 Lecturing against held back: a sign made of five measures, six strongest on `listen/zduszone`. WAITING for the owner. NEXT: test the sign on sentences marked from the text, then the same profile in our scene. Nothing running.
- 2026-12-29 12:13 Six held-back sentences judged: 4 anger, 2 pretended whisper. Clarity and tremble measured, neither tells anger apart (the tremble result was circular). Hiss may part whisper from anger. WAITING: `listen/szept`. NEXT: a measure of pronunciation that does not go through single hand-made numbers (same word said in anger and calmly). Nothing running.
- 2026-12-29 12:24 Hiss = "on the out-breath" (3 of 3), not whisper. Held-back profile also catches a put-on low voice: Dulska is probably read by one woman in all roles. WAITING: `listen/pary` (same word, angry and elsewhere). Nothing running.
- 2026-12-29 12:41 Detectors of seven kinds of unclear speech learned on speech spoiled on purpose: 83 % right on another play. On real places only swallowed vowels fit the owner ("publika", "chcesz"); tremble, air, teeth do not. WAITING: `listen/polkniete`. Nothing running.
- 2026-12-29 12:50 `listen/polkniete`: complete miss, detector withdrawn. New one knows the text (`bench/vowels.py`): fits both pairs, no false alarms on the missed pieces, but no link to anger. NEXT: a ready speech model + the owner's judged places, tested on places left out; no new page before it passes. Nothing running.
- 2026-12-29 13:03 Owner: learn a small model from GENERATED speech with emotions, they check 1 %. VoxCPM2 fetched (venv/vox, laptop, sample only). Running on cores 8-11: `play_embed.py` (big speech model at every letter of Dulska), then `play_deep.py` (does it tell the judged angry places apart, each left out in turn). NEXT: a few sentences in several styles for the owner, then where to make the big batch (rented GPU or Gemini, their decision). jmpc GPU: driver mismatch, needs a restart by the owner.
- 2026-12-29 13:58 jmpc card works again (owner rebooted). Letter-level model learned on the owner's places: AUC .67 to .75, first above chance. Edge dropped: says the sentence the same after an angry lead-in. Running on jmpc: CREMA-D, nEMO, Dulska through the emotion model (`voices_hear.py`), then `anger_far.py` on the laptop.
- 2026-12-29 14:24 Anger learned from English-speaking actors works on Polish actors (nEMO .87) but is not shown on the judged places of Dulska (.62 [.44 .80]). WAITING: `listen/gniew_model`. NEXT: learn held-back anger too (the owner's places on top of CREMA). Nothing running.
- 2026-12-29 16:00 Owner judged `gniew_model`: the top four hit (two anger, one firm, one indignant start), but two of Zbyszko's "ordinary" pieces are angry / firm: missed. Not caused by the per-character comparison (`anger_default.py`). WAITING: `listen/zbyszko` (`firm_find.py`). Nothing running.
- 2026-12-29 16:05 `listen/zbyszko`: 4 of 4 firm. The pattern does not carry over to other characters (.41), but Dulska's own works (.85, 1.4 % of shuffles as good; 8 / 11 places). WAITING: `listen/dulska_gniew`. NEXT: a few judged examples for each character. Nothing running.
- 2026-12-29 16:10 Owner confirmed `listen/dulska_gniew`, 8 of 8. WAITING: `listen/gniew_trzy` (Juliasiewiczowa, Hesia, Mela). Nothing running.
- 2026-12-29 16:15 `listen/gniew_trzy`: Juliasiewiczowa 0 of 4, Hesia 2 of 4 plus one close, Mela 2 of 4 slight. WAITING: `listen/klotnia` (her quarrel with Dulska, cut by text). Nothing running.
- 2026-12-29 16:15 `listen/klotnia`: hidden anger in 6 of 7. No pattern of its own shown once length and scene are controlled (`hidden.py`). WAITING: `listen/ukryty`. Dulska corrected, still .85. Nothing running.
- 2026-12-29 16:20 Hidden anger not found in plain measures either (`hidden_how.py`). jmpc CPU cap back at 3 GHz (owner). WAITING: `listen/drabinka` (Dulska, most to least), `listen/ukryty` optional; asked the owner how they recognise that anger is hidden. Nothing running.
- 2026-12-29 16:25 `listen/drabinka`: order wrong. The patterns find extremes only; a feeling-against-neutral detector does not order the middle either (4 of 13 pairs). Use as finders, not a meter. WAITING: the owner's choice of direction (strong places as examples for the generated voice). Nothing running.
- 2026-12-29 16:40 X-Voice with an angry against a calm sample of Dulska (`anger_ref.py`, about 28 s per clip on jmpc). WAITING: `listen/gniew_wzor`. Nothing running.
- 2026-12-29 17:35 Angry sample works by ear; the owner's melody rule (calm = level beginning) holds on 974 English pairs and in the play, too weak as a detector. RUNNING on jmpc: second round with samples of equal height (`anger_ref.py ... even` -> listen/gniew_wzor2). LATER: sound quality of the clone (few high tones).
- 2026-12-29 17:30 Second round ready. WAITING: `listen/gniew_wzor2`. The clone loses 7 to 13 dB above 5 kHz against its sample: next thing to repair. Nothing running.
- 2026-12-29 17:55 Clone against actress on five same lines: 17 dB missing at 8-11 kHz, voice cleaner than hers. WAITING: `listen/robot_aktorka` (actress / clone / clone with her melody), the owner names the defect. NEXT: give the highs back. Nothing running.
- 2026-12-29 18:26 Found: our runner cut the peaks of X-Voice clips (clicks), fixed (`xvoice_run.py`, float). Missing highs are a constant of the generator, first correction made. WAITING: `listen/robot_aktorka2`. Nothing running.
- 2026-12-29 18:58 The melody tool (PSOLA, letter by letter) spoils even the actress; highs given back help. WAITING: `listen/generator` (her / generator untouched / highs given back). In pages say "generator", not "robot". Nothing running.
- 2026-12-29 19:20 X-Voice was trained mostly on 16 kHz sound, hence no top. Three repairs compared, ours learned from the actress. WAITING: `listen/naprawa`. RUNNING on jmpc: 40 paired lines (`out/repair_pairs`), then `repair_profile.py x BENCH` makes the voice profile.
- 2026-12-29 19:40 The owner on `listen/naprawa`: Sidon best overall, except at defects (paniCZa, pokaŻe, kamieNICa); AP-BWE very close; ours has a metallic clank. The defects are already in the generator: two of the three are vowels where the voice breaks up, and `repair_breaks.py` ranks exactly them worst. RUNNING on jmpc: `out/repair_takes` (8 takes of 4 lines) → `repair_takes.py rank 1..4`, `pick`, `repair_sidon.py` on out/repair/best and worst (to best_sidon, worst_sidon), `page` → listen/ujecia. Then the profile on the pairs (`repair_profile.py`), for AP-BWE/Sidon input rather than for our own top.
- 2026-12-29 20:04 WAITING: `listen/ujecia` (chosen take / rejected take, both through Sidon). Still finishing on jmpc: the last takes of `out/repair_takes`. NEXT: an extra word after the line, cut off, against breaks on the last vowel.
- 2026-12-29 20:20 WAITING: `listen/melodia_sidon` (her melody put on before Sidon; with and without her timing). An extra phrase after the line does not help (`repair_tail.py`). Nothing running.
- 2026-12-29 20:32 WAITING: `listen/kolejnosc` (Sidon before or after her melody, whole or gentle). Nothing running.
- 2026-12-29 20:48 WAITING: `listen/ciecia` (melody by the old tool / cut at the same point of every vibration / said anew from a sketch, two doses). Nothing running.
- 2026-12-29 20:55 WAITING: `listen/nuty` (own melody / exact copy / the film's way: one height per syllable). Nothing running.
- 2026-12-29 21:16 WAITING: `listen/film` (her melody inside the vowels + lengths, and the same 1.4 times stronger). Nothing running.
- 2026-12-29 21:30 Copying the actress's melody stopped: wrong word borders in `robot_look.letters()` spoiled all melody pages of the evening, and the aim is a natural melody, not a copy. PROPOSED: generator's own melody, take chosen by naturalness and by a few traits of the actor (stressed word, end up or down, tempo), small corrections only. WAITING for the owner. Nothing running.
- 2026-12-29 21:50 The owner agreed to a new course: version 1 of the acting synthesizer = detect, choose the take, correct only what is weak (`detect.py`, `director.py`). WAITING: `listen/wersja1`. `robot_look.letters()` still has the wrong word borders: do not use for melody. Nothing running.
- 2026-12-29 22:20 The owner on `listen/wersja1`: very good, close to natural; line 3 best when corrected; wants natural pauses. Lines 1 and 2 were cut off (too little time), line 4 had lost its last word: all redone. New: `play_pauses.py`, `pauses.py`, director rejects cut takes and takes with an unspoken word. WAITING: `listen/pauzy`. Nothing running.
- 2026-12-29 22:55 `listen/pauzy` rejected (last vowel stretched, clips bent twice). Redone: pauses said by the generator, only silence set. WAITING: `listen/pauzy2`. director.py `full` correction still slides up inside a long vowel ('paAnicza'): do not use it without a listen. Nothing running.
- 2026-12-29 23:00 The owner on `listen/pauzy2`: untouched takes win everywhere (1 great, 3 perfect, 4 very good), the one bent clip lost. RULE: version 1 chooses, it does not bend. Line 2: pause cut to the actress's. Open: shouting. PROPOSED next: the process alone on a whole scene; shouting through a shouted sample. WAITING for the owner. Nothing running.
- 2026-12-29 23:15 The owner: tools from his remarks run on every clip, clips come with a card. New: `damage.py` (against the raw take, works), `defects.py` (absolute, does not separate), `card.py`. RUNNING: shouted sample, 8 takes (out/repair_shout). Next: calm / calm with hills raised / shouted sample -> listen/krzyk.
- 2026-12-29 23:25 Shouted sample (four loudest, highest pieces of Dulska): middle pitch of the takes 264-382 Hz against 188 from the calm sample (the actress in this very line: 195), more strained; 2 of 8 takes lost "Hanka". WAITING: `listen/krzyk` (calm / hills x1.4 / shouted sample, two takes; a card under each). Nothing running.
- 2026-12-29 23:55 The owner on `listen/krzyk`: hills x1.4 are liked but are not shouting; the shouted sample (0-65) is closest to the actress; small breaks of the voice remain. Raw against Sidon: the breaks of clips 2, 3 (one take) and 4 are already in the raw takes (pitch jumps of 7-12 semitones); clip 5 undecided. Our script gives Sidon the whole clip, no chunks. Sidon v0.1 is the authors' newest plain version; MT-Sidon (2026-12-10) separates overlapping speakers, 24 kHz, CC BY-NC: not for us. Card: roughness no longer shown. WAITING: `listen/krzyk2` (take 0-61 without measured breaks; 0-65 raw / AP-BWE / Sidon). PROPOSED: whole scene by the program alone. Nothing running.
- 2026-12-30 00:15 Robotic 'posprzątaj' explained: Sidon writes the voice anew from features every 20 ms and blurred the harmonics of 'taj' for ~50 ms. New `bench/sidon_check.py` (blur against the raw take, on the card). The heard place .42 (limit .35, set on the same clips); the same take shifted by 10 ms: .19 at worst; 5 and 15 ms: .33 and .30 in other words. PLAN: 3-4 shifts, keep the least blurred. Open: a measure for a level, unstressed call ('Hanka' in 0-61); one more round of shouted takes. WAITING: `listen/krzyk3`. Nothing running.
- 2026-12-30 00:30 The owner on `listen/krzyk3`: the shifted version is clean, and the defects the card named in a clip not heard before are there. Idea of the owner: average several cleanings. New `bench/sidon_many.py`: mean of waves / of spectrograms / best pieces joined. WAITING: `listen/krzyk4`. Nothing running.
- 2026-12-30 00:40 The owner on `listen/krzyk4`: mean of waves disgusting, joins inside sounds audible, spectrogram mean good on one take and bad on the other. RULE: do not mix inside a sound. `sidon_many.py` now: 4 shifts, the cleanest version, flawed pieces replaced from silence to silence only. WAITING: `listen/krzyk5`. NEXT: new shouted takes on jmpc, chosen also by movement on 'Hanka'. Nothing running.
- 2026-12-30 00:45 `listen/krzyk5`: 'idź' was a false alarm (patch limit now .35, so that take is left whole). The delicate wobble in 'ątaj' is in the raw take 0-42 (pitch falls to 84-95 Hz in 'j' and returns to 160), the card's jump hint named it. NEXT: takes with such a jump rejected before cleaning (not built yet); new shouted takes. WAITING: when jmpc may run. Nothing running.
- 2026-12-30 00:50 The owner on shouted take 0-65: sound nearly clean, but the stress is off: not firm, not commanding. The original line was judged "not angry" on 28-29 December: the target is a command, not a shout; the sample was picked by loudness and height only. PROPOSED: a sample made of Dulska's commands (found by imperatives in the text, checked by the owner first), against the shouted one, the same line. WAITING for the owner. Nothing running.
- 2026-12-30 00:58 The owner asked for the existing stress tools instead of a new sample. New `bench/command.py`: the rule of a command (verbs high, fall inside the stressed syllable, steps down; the called name untouched) on a raw take, then `sidon_many.py`. The verbs are still given by hand. WAITING: `listen/rozkaz` (shouted; shouted 4 st lower; calm). Nothing running.
- 2026-12-30 01:12 The owner on `listen/rozkaz`: no fall on 'panicza'. Cause: heights were tied to a detected vowel shorter than the sounding syllable, the generator's own rise in 'cza' stayed; reported wrongly as a fall from an average. `command.py` rewritten: whole sounding syllable, one pass, accent and fall on the last word, loudness/length of the first verb, noise of 'sz' kept out of the melody. Lengthening 'idź' gave almost nothing (.16 -> .18 s). whisper hears 'po sprzątej' in the unshifted shouted version. WAITING: `listen/rozkaz2`. Nothing running.
- 2026-12-30 01:35 The owner on `listen/rozkaz2`: clip 3 quite good, stress of the calm one correct; whoever picks clips must see the run of the melody. New `bench/melody_report.py` (every syllable start > middle > end, fuzzy marks), now part of `card.py`. The line 'Hanka' is closed. PROPOSED: the whole NotLD scene by the program alone, by day. Before it: kind of line and verbs from the text by an LLM, take chosen by the marks. WAITING for the owner. Nothing running.
- 2026-12-30 09:25 **Whole NotLD scene by the program alone, overnight on jmpc** (`bench/night_guard.py`, `night_scene.py`, `scene_plan.py`, `scene_night.py`; page `listen/noc`, beside the hand-corrected version). 129 raw takes by 05:00 (3 rounds of the planned 8: the GTX 970 had to pause about 800 times to stay near 80 C; highest 84 C, CPU 77 C with the owner's own encoding running, which was not paused). Chosen and cleaned by 06:31. Program's own mark 0..1, higher = better, limits set by hand and not checked against the ear: 14 of 45 clips at .6 or more, 13 below .3; for 17, 18, 53, 56 every take had a cut end. Not from this night: line 6 (left out of the list by mistake) and line 13 "Nie." (all three takes silent, 0.0 peak), both from learn/hand/auto. Bugs found: one-syllable last word crashed melody_report; a cleaned version shorter than the others crashed sidon_many. No melody correction was applied to any clip. Waiting for the owner's ear.
- 2026-12-30 09:32 **Why "Nie." was silent**: the generator wrote silence (peak below 1e-6), the pronunciation given to it is right. Constant sample S0, "Nie.": time 1.2-1.45 s = silence in 9 of 9 takes (this night 3, `learn/one` + `one2` 6, two of them the same seed in both folders), 1.7 s = speech in 2 of 2; with the line's own sample .85-.95 s was enough (3 of 3). Other lines of one or two words were silent once each this night (0001, 0029, 0049). The 1.7 s was already known from `learn/one2` and I did not carry it into the night's list. Rule from now on: at least 1.7 s for clips of one or two words, silence cut off afterwards; a silent take is made again at once with more time.
- 2026-12-30 10:20 The owner set goals and asked for the uncertainty to be written down: `notes/goals-and-unknowns.md`. New: `bench/direction.py` (what every sentence should do: LLM director / punctuation only), `bench/direct.py` (correction of every raw take, marks clean and fit apart), `bench/scene_direct.py` (choice after correction, page). Cleaned on jmpc's GPU: 73 clips in 68 s, 69 C. WAITING: `listen/scena-rezyser` (director / no LLM / night / by hand). My mistake: the page was first written into `listen/rezyser` and overwrote the index.html of 22-23 December there; its sounds and data are intact.
- 2026-12-30 11:00 The owner on `listen/scena-rezyser`: melody much more natural than uncorrected, pauses fit the lips better, small audio defects, no audible stress on "światła". Found: the correction had no voice marks under 100 Hz (made for the actress), so Johnny's low places were not corrected or came out at half the tone. Fixed in `direct.py` (own `pulses`, marks `obey` and .3 for an unmeasurable stress), all 127 takes redone (old results: `learn/direct-v1`). `command.py` still uses the old marks: do not run it on low voices. Untouched now: 23 of 47 (director), 21 (no LLM). New places where the tone jumps after the correction: 0 of 24 edited clips (director), 3 of 26 (no LLM: 21, 26, 27); before the fix 2 of 23 in each. WAITING: `listen/scena-rezyser2` (buttons per line for every version). Nothing running.
- 2026-12-30 11:25 The owner: versions 1-3 of `scena-rezyser2` sound the same; why does the program not repair what it complains about? Measured in the films, 56 lines: director / no LLM 24 identical + 14 nearly, before / after the 100 Hz fix 26 + 21. The complaint was only written down. Built: a complaint about the stress triggers a stronger correction from the raw take (other words pressed down, longer vowel, a little louder), measured again, at most two steps (`direct.py`, g = 2, 3). Same takes, stress marks under .5 (own limit, 58 stresses): raw 18 -> 6; all marks under .5: 37 -> 10. By measurement only, not heard yet. WAITING: `listen/przed-po` (same take before / after / by hand; 25 lines identical, 6 nearly, 25 differ). Still open: 13 takes with faults from the generator need new takes at night; a new pitch jump in line 28. Nothing running.
- 2026-12-30 12:20 The owner: the original clip was meant to be the director (it was not used at all), the picture too; the program should do the whole job alone, an LLM may give better hints or override; an LLM needs a pack of melodies for different situations. New: `bench/actor_read.py` (word heights, loudness, lengths, pauses, endings of the original; running), one frame per line looked at, `bench/melodies.py` (9 named melodies, written from general knowledge, not checked by ear or corpus), used by `direct.py` through `melody=`. A subagent builds `bench/fit_scene.py` (voices fitted into the film: noise, room, radio, background; page `listen/dopasowanie`, notes/scene-fit.md). Still by hand in the scene: translation, who speaks when, the director's goals, windows for loudness, a list of leftover English scraps. A "cut end" is all-or-nothing and often slight (owner): it blocks the correction, to be graded. WAITING: `listen/melodie` ("W którym to rzędzie?", five melodies on one take), `listen/przed-po`.
- 2026-12-30 13:00 The owner: this is a translator-screenwriter, full context (film frames, transcript, detected emotions which it may correct), ideally nobody directs after it; do not ask the owner about the emotion of single sentences. Built: `actor_read.py hear/feel` (emotion hints, low certainty for 30 of 56 lines), full-context brief, `screenwriter.py review` (a second LLM reads the script as a Polish dialogue editor; changed 21 of 56 lines), checks (stressed word exists, not an unstressable word, "nie" before a longer verb). By hand only: wording of line 41. `script_goals.py` = script -> recording list and goals of the correction; `scene_script.py` + `from_script.sh` = choice, film, page `listen/scenariusz`. `xvoice_run.py` redoes silent takes at once. Trial of 10 takes on jmpc running; TONIGHT 01:00: `out/script_in` (400 takes in 5 rounds, as many as fit until 07:00), then `from_script.sh script all`.
- 2026-12-30 13:15 The owner on `listen/aktor`: quite good for dubbing untouched by a human; good: 24, 33, 47; wanted later: better clips and a closer melody for "Idą po ciebie" (52, 54). PRIORITY NOW: a finished product, one command, not parts conducted by an LLM -> plan and test in docs/design.md, last section. Trial of 10 short takes: no silent one. Night list 450 takes (played lines also with the actor's own line as the sample, takes 20-24), systemd timer `lektor-night` on jmpc 01:00-07:00 (Linger=no: dies if everybody logs out there). Morning: `from_script.sh script all`.
- 2026-12-30 13:15 The owner: PRIORITY is a working program / toolbox for an LLM. New `./lektor` (dub, run, status, show, set, pick, voice, melodies): a film passage = a project folder with the layout of the bench folder (`bench/project.py`), 8 stages, each can be run again alone, a change by an LLM redoes only its line. New stage `read_film.py`: who speaks, when, and voice samples, without a hand. The first scene gives byte for byte the same recording list as before. FIRST TEST on a passage never tuned: `~/.cache/lektor-bench/projects/cellar` (the argument about the cellar, 116 s, 47 cues, three men). `damage.path` counted by diagonals (same result, 12x sooner); takes trimmed before judging (a hiss or click after a pause looked like a cut end).
- 2026-12-30 13:10 The owner's idea: two passes (pass 1 copies the actor, its clip is the sample of pass 2), and a bank of generated samples per emotion. Running: `bench/two_pass.py`, lines 52, 54, 56, four ways, page `listen/dwa-przebiegi` to be made.
- 2026-12-30 13:22 The owner: the LLM director must get ALL information, not what we think is useful (that is our guess). `screenwriter.py`: film every .5 s, a picture of the sound of every line (spectrogram, height), curves as numbers, background loudness, raw emotion numbers, likeness of the voice to every speaker, what a recognizer heard, subtitles of the whole film (`--all-subs`, `--at`). New stage `second`: after the recordings the LLM sees all lines, all takes and versions, all marks, and decides (keep / pick / set). Neither has been run on a scene yet.
- 2026-12-30 13:50 First run of `lektor` from the start on a scene never tuned (`projects/cellar`, 116 s, three men). Separation, transcript, script done without an edit by hand; two crashes on the way (argument order, line numbers of the first scene), fixed. The program found 5 voices, the LLM joined them into the right 3. `listen` 194 s, `act` 192 s, `write` + review 263 s. Known slip left in on purpose (test without edits): line 42 "jakieś sześciu albo siedmiu". Recording runs, 2 rounds; slow, about 100 s a take at times, because the owner's encoding keeps the CPU of jmpc near the guard's limit.
- 2026-12-30 13:50 The owner: emotion belongs to a sentence, not a line; also whisper, tone, tempo, breath, roughness, as one would tell an LLM voice generator. Found: `emotion` reached only the reviewer, `loud` and `pause` of the script are not used by anything, tempo is averaged over a recording. Done: `bench/voice_style.py` (six measures per phrase of the actor, per take of ours, against the same speaker's usual; not checked by ear); script sentences carry emotion, voice, breath, rough, say. The measures reach the LLM in `write` and `second`. NOT done: the program's own choice does not weigh them yet, X-Voice takes no instructions (style only through the sample and the choice of a take).
- 2026-12-30 13:55 The owner heard line 59 as said on the breath out; my measures had missed it. New `breath` (open throat, hiss, unclear tone) puts it first of 78 phrases of both speakers; one example only. The richer script format tried on `projects/cellar`: 64 sentences in 43 lines, voice raised 21, soft 19, half-whisper 1, in 11 lines the emotion or voice changes inside. It replaced the older script before any recording. Two jobs do not fit on the card (out of memory): `night_guard.py` now queues them.
- 2026-12-30 14:10 The owner: everything detected and corrected must be in the JSON, so that a better generator could be given it, plus a report "found X, did Y"; an automatic correction may be handed over as an order. New `bench/dossier.py` + `lektor report`: `dossier.json` (per line: source, order, made, report with done / ordered / left / cannot and how to change it) and `requests.jsonl` (one order per sentence for a generator which takes instructions; no such generator is connected). New switches per line: `clean=false`, `pauses=false`. Pauses and loudness of the script are now carried out (tested on made-up sound only); likeness of style weighs 15 % in the choice (weight set by hand).
- 2026-12-30 14:10 Upper limit of the sound (where it is 35 dB under its 300-3000 Hz level; a few clips each, first scene): film 5.6 kHz, raw takes 4.3-5.0, after Sidon 5.0-11.7 (4 clips), in the finished scene 4.5-5.5. So the fitting does take Sidon's new highs off again to suit the old film.
- 2026-12-30 14:10 Two passes ("Idą po ciebie", 39 takes): no measurable gain. Voice likeness (higher = closer) one pass .23, actor's own line .31, second pass .22, bank .28; melody distance (lower = closer) 2.84, 3.95, 2.88, 3.20. Page `listen/dwa-przebiegi`. WAITING for the owner's ear.
- 2026-12-30 14:08 `fit_scene.py` finished by the subagent (`notes/scene-fit.md`, page `listen/dopasowanie`: present / fitted / original). Its test with a known answer repeated: background error in music -8.0 -> +0.2 dB, quiet place -10.2 -> -1.4; the size of a room is found right in 3 of 5. The scenes heard so far had the voice about 10 dB too loud against the film. WAITING for the owner: does it sit better in the film.
- 2026-12-30 14:10 The owner on `listen/dopasowanie`: likes it, "a great starting point for the finishing"; noise and distortion sometimes too strong. Gentler limits are now the default (`dirt` 1, `hiss` -3, highs raised by at most 5 dB). Page `listen/dopasowanie2`: without / strong / gentle / original, on the clips of `listen/aktor`.
- 2026-12-30 14:25 The owner on `listen/dwa-przebiegi`: no real improvement, more emotion but odd, tempo badly wrong. FOUND: the melody distance aligns time first, so it is blind to tempo; the generator says a slow line fast and fills the ordered length with silence. "Idą po ciebie, Barbaro" (52): actor 2.75 s, chosen clip .99 s, the worst of 56 lines (scene median .96 of the actor's time, 13 lines over 1.2x too fast). The takes with the actor's own line in the sample kept his tempo (2.57-2.98 s). Done: tempo mark in the choice (up to 60 % of the score), given to the LLM and the report; `script_goals.py` makes own-line samples for any project, for played, slow, whispered, shouted, breathy or rough lines.

- 2026-12-30 14:27 **What a clip sounds like, in words** (`bench/clip_report.py`; the owner: tempo and stress must come out of the analysis, for any LLM and for me). Per clip, ours beside the actor's: seconds of speech without pauses, syllables a second, which words stand out and which were ordered, height per syllable, ending, silences; then suspicions, worst first. Runs on every raw take (`direct`), goes to the director (`second`), runs on the chosen clips (`fit`) into `dossier.json`, and `fit_page.py` prints it. Rule added to CLAUDE.md. First reading, the 56 clips of the praised scene: words said too fast or slow in 8, stress not on the ordered word in 12 (several by a hair), nothing suspect in 22. "Ida po ciebie, Barbaro" (first one) is the worst of all: .99 s against 2.75 s, stress on "Barbaro" instead of "ciebie"; the owner had said the same by ear. FLAT is weak (marks two clips the owner praised). Not checked: how often the stress reading agrees with the owner. `second` with the new text is tried only when the cellar run gets there.

- 2026-12-30 14:40 Owner on `dopasowanie2`: gentle is better than strong; static going along with the voice in "Dzoni, to zajmie piec minut" (fine in the radio line). Cause: `rough` in fit_scene.py; 8 of 56 lines had it in the gentle version, and all three lines the owner named had the maximum. Now never added without an order (`voice LINE rough=.1`, for a radio); the report says when the original measured rougher. New mix learn/fit-clear, page `listen/dopasowanie3`. Further polishing of the fitting: later rounds (owner).

- 2026-12-30 15:30 **Livelier melody comes from the sample and the choice, not from our correction** (owner's order of 14:36; numbers in `notes/learning/ear.md`). Stress after our correction is as big as in the plays (2.8 st, plays 2.5-3.2), but the melody is narrower (7.2 st, plays 9-10). Our choice preferred flat takes (6.1 st, all candidates 7.6). The actor's own line in the sample gives 12.3 st against 6.0, the voice stays. Built in: liveliness in the choice (weight .4), the best four versions of a line measured as they sound before one is taken (tempo, stress, holes), one own-line take for every line, a flat melody reported to the LLM, `ear.py` added to the stress mark. The known scene chosen anew from the same takes: `learn/direct3` (15 of 47 differ), page `listen/dopasowanie4`. Not heard yet.
- 2026-12-30 15:45 `listen/dopasowanie4` is ready (same takes and fitting as 3, only the choice is new): the clip report counts 6 flat clips instead of 11; stress 13, tempo 9, endings 12, nothing suspect 22 of 56, i.e. NOT better there. Our clips stress the last word too often (36 % against 24 % in the plays), already in the raw takes. Trial running: stress marks in the generator's phonetic input (`bench/ipa_stress.py`), X-Voice now also runs on the laptop (`venv/xvcpu`, minutes per take, only for small trials).
- 2026-12-30 16:27 Stress marks, first five pairs: 4 of 5 better by 1.0 on average, no missed word hit yet; not built in. Night trial on jmpc (timer `lektor-accent`, 01:01, after `lektor-night`): `out/accent_night_in` -> `out/accent_night_out`, 75 takes. Morning: rsync, measure the margin per variant, then decide. Cellar 49 of 68 takes; when the guard ends at 16:47 the waiting task goes on by itself with `--again speak` (now also one own-line take per line).
- 2026-12-30 17:32 **The owner on `dopasowanie4`: the actor sounds completely different in the added clips; is there a tool for that, is it in the report?** There was one (speaker embeddings), used by hand, in neither the report nor the choice. Now `bench/voice_like.py`: in `clip_report.py` (every clip; VOICE under .2) and in the choice (less like the actor than the best version of the line = lower mark). Likeness to the actor's sample, higher = closer: his real lines .50/.52 (Barbra/Johnny), raw takes .37/.40, after our melody .34/.40, after Sidon .29/.32, fitted .30/.29, the other actor .1. OPEN: get the likeness back up; Sidon costs about .06 (part may be only the recording's sound), the generator .12.
- 2026-12-30 17:45 The owner: a measure where the actor himself gets .5 is little certainty. Right (it is a cosine, not per cent): told apart by ONE sample, four men of the film, it was wrong in 10-27 %. The reference is now the mean of the actor's real lines: wrong in 4 % of clips of 1.2-2 s, 10 % longer, 15 % shorter; himself .56-.65, another man .19-.23, limit .38. Counted anew (first scene, clips over 1.2 s): raw takes 11 of 43 like himself, 30 doubtful, 2 somebody else; after Sidon 5 / 27 / 13 of 45. Not separated yet: language (his lines are English, ours Polish) and Sidon's cleaner sound; the second is being tested on the actor's own lines.
