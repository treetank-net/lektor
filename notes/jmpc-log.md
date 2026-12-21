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
