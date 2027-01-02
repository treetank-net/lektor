# lektor: notes for the agent

Research-week project (started 2026-12-21 in a MagneticPlayer session, moved here the same evening). A small CLI,
in the spirit of ffmpeg, that turns video + subtitles into a voice-over track (Polish "lektor", optionally several
voices / dubbing), calling external TTS/LLM "codecs". Answer the owner in Polish; repo content in English.

**Before any work on melody or stress read `notes/learning/corpus-plan.md`, `notes/learning/verdicts.jsonl` and `notes/learning/heard-dulska.jsonl`** (the owner's verdicts with reasons; add new ones in `bench/verdicts.py`).

**Start every session and every wake-up with `STATUS.md`**: rules, plan A–K, log. Findings go to `notes/`, design to
`docs/design.md`, benchmarks to `bench/` (scripts) and `~/.cache/lektor-bench/` (venvs, models, outputs, clips).

**Before giving the owner any page or film, run `bench/clip_report.py page BENCH CLIPS_DIR` (or `set` for single clips) and READ it** (owner, 2026-12-30):
is each line fast or slow against the actor, where does the stress fall, pauses, ending. Choose clips with it, and tell the owner what it still finds wrong.
**The report is made as soon as the voices are generated** (owner, 2026-12-30 20:36), as the last part of the job that makes them, also in trials (`clip_report.py set`), and the choice uses it; not when a page is put together.

## Tests (owner, 2027-01-01 23:50-23:55)

- The minimum of minimums: this repo is scaffolding with some good rules, the quality of the generators is known. `tests/`: units in seconds; the whole chain with Piper instead of the card, a few minutes at most.
- **No full run with the card to check a change**, not even "once before a release", unless the owner asks for it. To hear a change in the sound: the same 4-6 lines. A change after the recording stage works on the recordings which are there.

## Token budget (owner's request, 2026-12-21)

- No frequent polling. Long jobs run in the background and notify on completion; a fallback wake-up at most every
  ~2 hours, and none at all while nothing is running and the next step needs a night window.
- Read big outputs with `tail`/`grep`, not whole; delegate broad web research to one subagent at a time.

## Context carried over

- Owner's asks: look at FastDub (done: `notes/fastdub.md`), consider real dubbing and lektor (`notes/dubbing-vs-lektor.md`),
  how much runs on own machines and in real time, what a Chrome extension could do (`notes/chrome-extension.md`), show
  the result after a week (report due 2026-12-28 ~18:00).
- Hardware: laptop i7-1265U, 30 GB, no dGPU; `ssh jmpc`: GTX 970 4 GB (Maxwell, driver 580), i7-6700, 23 GB,
  58 GB free disk. jmpc rules (Encode task priority, night window 01:00–07:00, pause/resume protocol) are in STATUS.md;
  how to call the MagneticPlayer agent API without printing the token:
  `~/projects/personal/MagneticPlayer/.claude/skills/mp-agent-api/SKILL.md`.
- Public-domain test clip: `~/.cache/lektor-bench/clips/notld-15min.mp4` (Night of the Living Dead, 1968, first 15 min
  from archive.org) + archive.org's (poor) ASR subtitles `notld.asr.srt`.
- `notes/tts-landscape.md` was being written by a subagent in the old session; if missing or cut off, redo item D.
- Rules: no `rm` (move to `_trash/`), commits are always pushed to `origin` (the owner, 2027-01-01; gitlab.com/treetank/lektor, PUBLIC since 2027-01-01 with its whole history: write nothing into it which the world should not read; the GitHub mirror follows by itself), no other remote, making anything public only on their word, no git checkout/reset, never print tokens,
  no titles from the owner's disk (the repo may go public).
