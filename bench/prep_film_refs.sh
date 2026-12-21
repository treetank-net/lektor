#!/bin/bash
# Laptop prep for the expressiveness / film-voice tests on jmpc: vocals of the DVD clip's dialogue window
# (2:00-8:00), per-cue references from the fitted subtitles, copied to jmpc before the night run.
# Needs clips/notld-dvd/{night-15min.mkv,en.srt,pl.srt} (see bench/run_film_demo.sh). Heavy steps under nice.
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
S=$B/clips/notld-dvd
OFF=120; DUR=360
cd "$B"
log() { echo "$(date +%T) $*"; }
W=clips/notld-dvd/dialogue-2m-8m.wav
[ -s "$W" ] || ffmpeg -nostdin -v error -y -ss $OFF -t $DUR -i "$S/night-15min.mkv" -vn -ac 2 -ar 44100 "$W"
V=out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav
if [ ! -s "$V" ]; then
  /usr/bin/time -v nice -n 19 timeout 3600 venv/pocket/bin/python -m demucs -n htdemucs --two-stems vocals -d cpu \
    -o out/laptop-demucs "$W" > out/laptop-demucs-dvd.log 2>&1
  grep -E "Elapsed|Maximum resident" out/laptop-demucs-dvd.log
fi
log separated
venv/pocket/bin/python "$L/bench/prosody.py" cues "$V" "$S" out/film-cues --offset $OFF --max-s $((OFF + DUR)) --n 24
R=$(python3 -c "import json;print(json.load(open('out/film-cues/cues.json'))[0]['actor_ref'])")
ssh jmpc 'mkdir -p ~/.cache/lektor-bench/src/refs ~/.cache/lektor-bench/src/film-cues'
scp -q "$R" jmpc:.cache/lektor-bench/src/refs/film-longest.wav
scp -q -r out/film-cues/refs out/film-cues/cues.json jmpc:.cache/lektor-bench/src/film-cues/
ssh jmpc 'cd ~/.cache/lektor-bench/src/film-cues && sed -i "s#out/film-cues/refs#src/film-cues/refs#g" cues.json && ls refs | wc -l'
log copied to jmpc
