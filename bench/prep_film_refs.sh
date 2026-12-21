#!/bin/bash
# Laptop prep for the expressiveness test: test subs for the clip, vocals of its first 5 min, per-cue references,
# then copy them to jmpc for the night run. Heavy steps under nice; one at a time.
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
S=$B/clips/notld-subs
cd "$B"
log() { echo "$(date +%T) $*"; }

if [ ! -s "$S/en.srt" ]; then
  nice -n 19 timeout 3600 venv/fw/bin/python "$L/bench/make_test_subs.py" transcribe clips/notld-15min.mp4 "$S" medium \
    > out/transcribe.log 2>&1; tail -1 out/transcribe.log
fi
log transcribed
[ -s "$S/pl.srt" ] || timeout 1800 python3 "$L/bench/make_test_subs.py" translate "$S" "claude -p --model haiku" \
  > out/translate.log 2>&1; tail -1 out/translate.log
log translated
V=out/laptop-demucs/htdemucs/notld-5min/vocals.wav
if [ ! -s "$V" ]; then
  /usr/bin/time -v nice -n 19 timeout 3600 venv/pocket/bin/python -m demucs -n htdemucs --two-stems vocals -d cpu \
    -o out/laptop-demucs clips/notld-5min.wav > out/laptop-demucs.log 2>&1
  grep -E "Elapsed|Maximum resident" out/laptop-demucs.log
fi
log separated
venv/pocket/bin/python "$L/bench/prosody.py" cues "$V" "$S" out/film-cues --max-s 300 --n 24
# film reference for the cloning/VC jobs: the longest clean cue
R=$(python3 -c "import json;print(json.load(open('out/film-cues/cues.json'))[0]['actor_ref'])")
ssh jmpc 'mkdir -p ~/.cache/lektor-bench/src/refs ~/.cache/lektor-bench/src/film-cues'
scp -q "$R" jmpc:.cache/lektor-bench/src/refs/film-longest.wav
scp -q -r out/film-cues/refs out/film-cues/cues.json jmpc:.cache/lektor-bench/src/film-cues/
ssh jmpc 'cd ~/.cache/lektor-bench/src/film-cues && sed -i "s#out/film-cues/refs#src/film-cues/refs#g" cues.json && ls refs | wc -l'
log copied to jmpc
