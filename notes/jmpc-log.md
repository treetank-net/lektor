# jmpc log (pauses/resumes of the Encode task, installs, night runs)

- 2026-12-21 20:20–20:28 installs only (nice/ionice, no model runs, Encode untouched): `~/.cache/lektor-bench`
  venv/cbx (torch 2.6.0+cu124, arch list includes sm_50 → runs on the 970's sm_52; chatterbox-tts 0.1.7; demucs
  4.1.0), venv/pocket (CPU torch, pocket-tts), Chatterbox Multilingual weights 3.0 GB in ~/.cache/huggingface,
  htdemucs weights. Disk free 58 → 48 GB (part of it may be the Encode task's output).
- 2026-12-21 20:30 night runner `bench/jmpc_night.py` + `bench/jmpc-jobs-1.json` copied; transient user timers
  `lektor-night2` (2026-12-22 01:05) and `lektor-night2-resume` (06:45 safety net: resumes anything still listed in
  out/night-paused.json). The runner skips if the player or a Chromecast is playing, pauses only running
  encode/shrink tasks, stops starting jobs at 06:30, resumes in `finally`. Log: jmpc:~/.cache/lektor-bench/out/night-2026-12-22.log.
  (First attempt `lektor-night`/`lektor-night-resume` had an unexpanded %h; stopped before firing.)

## 2026-12-21 22:50 quick run instead of the night (owner)

Owner: no overnight benchmarks on jmpc; run something short now. Stopped `lektor-night2.timer` and
`lektor-night2-resume.timer`. Added `--now MINUTES` to jmpc_night.py (window check replaced by a hard deadline).
Started `lektor-quick1` (35 min deadline, bench/jmpc-jobs-quick.json: Chatterbox per-line 10 cues, Demucs GPU on 5 min,
Chatterbox default 10 sentences) + safety resume timer `lektor-quick1-resume` (+45 min).
22:50:52 paused encode task 8ec9653e (API: paused=true, state queued; its ffmpeg process in state T).
Quick run finished 22:58:49, encode 8ec9653e resumed (API state queued).

## 2026-12-21 23:06 dub demo attempts (owner-approved short runs)

`bench/run_dub_lineref.sh`: Chatterbox tts_server on cuda via `jmpc_night.py --now`, safety resume unit `lektor-dub-resume`.
- 23:06:25 paused encode 8ec9653e, 23:07:16 resumed: laptop tunnel port 8797 was taken, run aborted.
- 23:07:37 paused, 23:08:30 resumed: server answered HTTP 500 during calibration (no traceback logged then; logging added).
  A leftover `lektor-dub-resume.timer` fires once later; resume is idempotent.
- 23:51 third attempt: calibration OK, HTTP 500 on a very short line (Chatterbox alignment analyser IndexError);
  encode 8ec9653e resumed 23:54:20. Fixed in tts_server (retry with a trailing pause).
- 23:55 fourth attempt: complete, lektor run 9:07 for 55 cues; server ran 573 s; encode resumed 2026-12-22 00:04:40.
- 00:16 accent A/B: OOM (Chatterbox TTS + VC do not fit in 4 GB together), encode resumed 00:16:40.
- 00:17 accent A/B v2 (two phases): 164 s, encode resumed 00:20:13.
- 00:30 accent pooled-reference run: OOM at the 2nd line (10 s reference + model > 4 GB), encode resumed 00:31:26.
- 00:32 retry with empty_cache + inference_mode + expandable_segments: 143 s, encode resumed 00:34:41.
- 00:40 VC from Supertonic/Piper sources: 59 s, encode resumed 00:41:03.
- 00:51 VC from Canora / Edge Multilingual sources: encode resumed 00:54:53.
- 00:56 VC from context-padded Edge lines: 33 s, encode resumed 00:57:01. No further jmpc runs tonight (owner asleep;
  only the harmless lektor-vcsrc3-resume timer left, fires 01:12).
- 08:25 (owner: "śmigaj", daytime short run) dub with fixed per-character profiles: VC of 53 lines, Encode paused 08:25:10.
  VC 53 lines in 128 s, Encode resumed 08:27:38 (safety timer stopped).
- 08:29 same, profiles from typical-pitch lines: VC 122 s, Encode resumed 08:31:32 (safety timer stopped).
- 08:53 word-aligned prosody test: VC of 14 lines x 3 variants, 95 s, Encode resumed 08:54:59 (safety timer stopped).
- 09:20 word-prosody 'shape' variant: VC 14 lines, 42 s, Encode resumed 09:21:09 (safety timer stopped).
- 09:41 word-prosody stress/timing + profile bank: VC 66 s + 39 s, Encode resumed 09:43:34 (safety timer stopped).
- 09:45 melody-aware translation, VC 39 s, Encode resumed 09:45:42 (safety timer stopped).
- 09:55 phrase-contour variant x 3 translations (old / Sonnet / Codex), VC 3 x ~40 s, Encode resumed 09:57:42 (safety timer stopped).
- 10:08 phrase v2 (no tempo jumps) x 3 translations, VC 3 x ~40 s, Encode resumed 10:10:47 (safety timer stopped).
- 11:40 syllable-level acting transfer (syll / sylld), VC 2 x ~38 s, Encode resumed 11:42:33 (safety timer stopped).
- 12:01 monotone-base variants (mword / mphrase) x 2 translations, VC 4 x ~40 s, Encode resumed 12:04:24 (safety timer stopped).
- 13:29 director-template variants (mono / dir / dira), VC 3 x ~40 s, Encode resumed 13:31:27 (safety timer stopped).
- 14:06 neutral-base variants (neu, dirn v1), VC 2 x ~39 s, Encode resumed 14:08:29; 14:09 dirn v2 (end region owned by the director), VC ~40 s, Encode resumed 14:10:05 (safety timers stopped).
- 14:12 neutral base v2 (per-phrase linear detrend) neu + dirn, VC 2 x ~40 s, Encode resumed 14:13:52 (safety timer stopped).
- 14:51 neutral base 50/25 % (syllable levels squeezed, inside-syllable movement kept) neu50, neu25, dirn25, VC 3 x ~41 s, Encode resumed 14:54:05 (safety timer stopped).
- 14:57 neutral base 50/25 % v2 (phrase-final syllable squeezed too) neu50, neu25, dirn25, VC 3 x ~42 s, Encode resumed ~14:59 (safety timer stopped).
- 15:10 timdir + dir25x, VC 2 x ~41 s, Encode resumed (safety timer stopped); superseded by the pause version.
- 15:16 timdir + dir25x with the director's pauses, VC 2 x ~41 s, Encode resumed 15:17:35 (safety timer stopped).
- 15:36 dirm25 (actor melody adapted where the director marks it), VC ~41 s, Encode resumed 15:37:36 (safety timer stopped).
- 15:52 dirm25 v2 (syllables from spelling, linear ramp, actor syllable tempo), VC ~41 s, Encode resumed 15:53:10 (safety timer stopped).
- 15:58 dirm25 v3 (actor's tempo for the line, voiced only, up to 1.4x), VC ~41 s, Encode resumed 15:59:20 (safety timer stopped).
- 16:16 dirm25 v4 (adapted lines keep the actor's ends; no actor-tempo stretch), VC ~41 s, Encode resumed 16:17:11 (safety timer stopped).
- 16:25 dirm5 (actor melody simplified to straight segments, replaces Edge's; legato), VC ~41 s, Encode resumed 16:26:42 (safety timer stopped).
- 16:45 dirg (LLM guidelines + per-syllable score of the actor's melody, sensitive actor pitch), VC ~41 s, Encode resumed 16:46:12 (safety timer stopped).
- 17:02 dirg v2 (scores regenerated from the shared pitch tracker, peak climb on 'you' now seen), VC ~41 s, Encode resumed 17:04:09 (safety timer stopped).
- 17:14 dirg v3 (each phrase as long as the actor's), VC ~41 s, Encode resumed 17:16:10 (safety timer stopped).
- 17:16 dirg v3, 4 VC takes per line (seeds 0-3) to pick the one closest to the source melody, VC ~3 min, Encode resumed 17:19:50 (safety timer stopped).
- 17:36 dirg on all 14 lines (actor clips widened to the aligned words, phrase lengths without long pauses), 4 VC takes, ~3 min, Encode resumed 17:39:47 (safety timer stopped).
- 17:53 dirg with line 59 cleaned of Barbra's "John!", 4 VC takes, ~3 min, Encode resumed 17:56:47 (safety timer stopped).
- 18:55 dirg after input hygiene (clips from words, HNR gate, neighbour words dropped, pauses on real silence, score within the actor's range), 4 VC takes, ~3 min, Encode resumed 18:58:49 (safety timer stopped).
- 20:57 dirg with Edge's last word kept voiced (spoken with a trailing " i", cut off), 4 VC takes, ~2 min, Encode resumed 20:59:17 (safety timer stopped).
- 21:10 dirg: line 7 without the actor's voice break, 5/57 "w"/"z" joined to the next syllable, 59 with its own whispered clip as the reference; 4 VC takes, ~2 min, Encode resumed 21:13:04 (safety timer stopped).
- 21:18 dirg: Edge with a trailing "tak" (cut off), final syllable >= 0.18 s voiced, 59 own reference; 4 VC takes, ~2 min, Encode resumed 21:20:41 (safety timer stopped).
- 21:40 dirg (endings: cut at the "t" closure) + dirg on the length-budget translation (word-prosody-fit), 4 VC takes each, ~4 min; no Encode task was running at 21:40 (queued since the 21:20 resume), so nothing was paused or resumed; safety timer stopped.
- 22:22 dirg + dirgfit after neighbour-context FA, Polish rhythm factors, VC input padded 0.3 s, new candidate translation; 4 VC takes each, ~4 min, Encode resumed 22:25:55 (safety timer stopped).
- 22:37 dirg + dirgfit with a 90 ms end fade on Edge; 4 VC takes each, ~4 min, Encode resumed 22:40:56 (safety timer stopped).
- 23:41 dirg (W), dirgfit (F) and dirk (corpus score, K) with the new rhythm (line end / last penult / comma only) and pl_syl syllables; 4 VC takes each, ~6 min, Encode resumed (see log; safety timer stopped).
- 23:48 abs corpus VC batch (20 nEMO items: transplanted focus clips + Edge controls, refs = other sentences of the same speaker), ~1 min, Encode resumed 23:49:55 (safety timer stopped).
- 00:37 cross VC batch (score x voice sample, 24 items, bench/cross_vc.py), 60 s, Encode 8ec9653e resumed 00:38:38 (safety timer stopped).
- 08:39 four-melodies VC batch (56 items, bench/four_melodies.py), 92 s, Encode 8ec9653e resumed 08:41:01 (safety timer stopped).
- 09:21 rfix VC batch (180 items: r through VC, bench/r_fix.py): OOM after 105 items, Encode resumed 09:25:16; refs kept off the GPU, resumed 09:29, 152 s, Encode resumed 09:31:49 (safety timer stopped both times).
- 10:13 v2 build, first run (84 takes: 14 lines x 6, vc_variants.py + stt_score.py), 223 s, Encode 8ec9653e resumed 10:17:11 (safety timer stopped). Discarded: questions had lost their rise, pauses too long.
- 10:22 v2 build, second run (84 takes, same scripts), 213 s, Encode 8ec9653e resumed 10:26:04 (safety timer stopped).
- 11:33-12:02 X-Voice install (venv/xv borrowing torch from venv/cbx, private espeak-ng build in ext/espeak, model 1.36 GB); lektor-bench 11 GB in total.
- 11:59 X-Voice test (36 items planned), stopped by hand at 20 items, 334 s: GPU at 91-92 C (fan 98 %, 130 W, clock down to 550 of 1443 MHz, shutdown limit 96 C). Encode 8ec9653e resumed 12:05:51 (safety timer stopped); 71 C half a minute later. CPU was at 68 C. From now on: GPU jobs in short batches with a temperature guard.
- 12:34 X-Voice build of 14 lines (84 items planned), stopped by its 1500 s limit at 52 items (temperature guard pauses at 84 C), Encode 8ec9653e resumed 13:00:13 (safety timer stopped).
- 13:32 X-Voice round 2 (50 items, 10 lines, spare time at the end) + Whisper word scores, 1382 s, Encode 8ec9653e resumed 13:55:52 (safety timer stopped).
- 14:21 X-Voice round 3 (41 items, 7 lines) + Whisper word scores, 931 s, Encode 8ec9653e resumed 14:37:17 (safety timer stopped).
- 14:53 X-Voice line 20 with a new text (16 items) + Whisper word scores, 186 s, Encode 8ec9653e resumed 14:56:18 (safety timer stopped).
- 15:33-16:28 X-Voice whole scene (112 items planned): two runs stopped by their 1650 s limit, 34 + 32 clips (about 50 s per clip with 7-11 s samples), Encode resumed 16:00:56 and 16:28:54.
- 16:29 voice-evening test (56 items, Chatterbox VC), 133 s, Encode resumed 16:31:46. Then Whisper word scores of 66 clips, Encode resumed.
- 16:37 X-Voice second takes for 18 failed lines (36 items), running.
- 16:37 second takes: stopped by the 1650 s limit at 34 of 36, Encode resumed 17:05:43. A clip takes 19-47 s to compute and about 20 s of cooling pause. 17:07 word scores, 19 s, Encode resumed 17:07:38.
- 17:0x takes with padded samples (`learn/full3`, 18 clips, 9 lines) and word scores, Encode resumed.
- 17:2x whole speeches (`learn/runs`, 17 clips), 1160 s, Encode 8ec9653e resumed 17:46:23 (safety timer stopped).
- 17:49 third build of the scene (`learn/one`, 88 clips, 47 speeches, up to 3 parts of at most 1650 s), running.
- 17:48-19:03 third build: three parts (1650, ~1650, 1168 s), 88 clips, Encode 8ec9653e resumed 18:15:35, 18:43:33, 19:03:32.
- 19:04 `handx` (6 clips), 154 s, Encode resumed 19:06:44. 19:0x-19:36 `one2` (36 clips), Encode resumed 19:36:49 (safety timers stopped).
- 22:10 livelier-takes pilot (`learn/livep`, X-Voice, 18 clips) + word scores, 712 s, Encode 8ec9653e resumed 22:22:51 (state: queued; safety timer stopped).
- 22:28 first livelier takes (`learn/live`, X-Voice), stopped by hand after 2.5 min (4 clips) to let the same-words test go first; Encode 8ec9653e resumed 22:31:12 with `--resume-pending`, safety timer gone.
- 22:31 same-words test (`learn/same`, Chatterbox VC, 190 clips): out of GPU memory after 64, 282 s, Encode 8ec9653e resumed 22:36:39 (safety timer stopped).
- 22:36 a second livelier-takes run was started by mistake of order and stopped at once, Encode resumed 22:37:00.
- 22:37 same-words test, the remaining clips in fresh processes (a first try ended in 0 s on a shell mistake); see the night log for the times, Encode 8ec9653e resumed after each (checked), safety timers stopped.
- 22:44 livelier takes (`learn/live`), stopped by hand after 2 min on the coordinator's request (6 of 168 clips exist), Encode 8ec9653e resumed 22:47:03 (state: queued; safety timer gone). Next jmpc run after 08:00.
- 2026-12-25 22:50-22:58 `noj` (X-Voice, 13 takes of line 2 with "Nojuż" as one word), 472 s, Encode 8ec9653e paused 22:50:40, resumed 22:58:52 (state: queued; safety timer stopped).
  Owner at 22:50: when a run uses the GPU, do not worry about the encoding (it uses the CPU: the GPU was at 0% before the run), so a GPU run need not pause it.
- 2026-12-25 23:09-23:16 `noj2` (stopped after 1 take) and `noj3` (8 of 12 takes, then stopped), X-Voice next to the running Encode task, which was not paused (owner's word); about 40 s a take.
- 2026-12-28 21:47 jobs-okr.json: 14 takes of line 53 with X-Voice, --now 20
- 2026-12-28 21:50 jobs-okr done (385 s); Encode task paused 21:43:51, resumed 21:50:36, ffmpeg running again.
- 2026-12-28 22:30 play_emit.py: letter probabilities for two plays (175 min of sound) on the GPU, Encode task not paused
- 2026-12-28 22:41 play_emit.py done (935 s of GPU work), Encode task was not paused.
- 2026-12-29 16:10 The 3 GHz CPU cap is lost on every reboot; only the owner can set it back (root): `ssh -t jmpc "echo 3000000 | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq"`. `cpupower` is not usable there (no tools for that kernel). After a reboot, check and remind.
- 2026-12-30 15:47 timer lektor-accent (user systemd, 01:01): waits for lektor-night, then 45 short takes with stress marks, guard until 07:00; out/accent_night_out
- 2026-12-30 17:55 job sample (48 takes, night_guard, waits for p_cellar_speak on the card's lock, until 22:00; out/sample_in -> out/sample_out)
- 2026-12-30 18:25 job vc4 (140 voice conversions, Chatterbox VC and Seed-VC, night_guard, waits for p_cellar_speak), then sample (48 takes); new on the disk: venv/seed, src-seedvc (about 2 GB)
- 2026-12-30 19:40 jobs vc4 (106 of 140 done) and sample (not started) stopped by me; job d3_voice: 184 conversions for the whole first scene, guard until 23:00
- 2026-12-30 19:45 lektor-night.timer stopped by me (same script, older samples), instead: user unit lektor-cemetery: 213 takes for projects/cemetery, waits for d3_voice, guard until 07:00, out/p_cemetery/run_raw; lektor-accent (01:01) waits behind it
- 2026-12-30 20:40 user unit lektor-clean-trial: the same lines from the noisy and the cleaned (Sidon) sample, X-Voice, both scenes; waits for d3_voice; lektor-cemetery restarted to wait behind it
- 2026-12-30 20:45 d3_voice (Seed-VC) stopped by me after 74 of 184; d3_cbx: 184 conversions with Chatterbox; clean-trial and cemetery units restarted behind it
- 2026-12-30 20:53 stopped my own waiting units lektor-clean-trial and lektor-cemetery, queued again behind lektor-ben (16 takes). Encode task not touched.
