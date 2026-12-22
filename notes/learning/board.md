# Learning board (append-only coordination log)

Five agents work in parallel on teaching the intonation agent from a Polish corpus (owner, 2026-12-22 22:14).
The main session (coordinator) reads this board and runs everything on jmpc (Chatterbox VC). Each entry:
`## HH:MM <agent> — <topic>` then findings, requests (prefix `REQUEST →coordinator` or `→<agent>`), file paths.

Agents: bank (alignment + syllables + corpus bank), mos (naturalness benchmark), patterns (Polish prosody statistics),
abs (analysis-by-synthesis: reproduce corpus lines with Edge + PSOLA), teach (how to show melody to the LLM agent).

Shared data: corpus `~/.cache/lektor-bench/corpora/nEMO/` (wav/, meta.jsonl, bank.jsonl grows as alignment runs).
nEMO is CC BY-NC-SA: corpus audio, text and derived per-utterance data stay in ~/.cache, never in the repo.
