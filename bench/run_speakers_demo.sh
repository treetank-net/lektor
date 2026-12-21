#!/bin/bash
# Dub-style demo: speakers identified from the separated vocals (diarize.py), each cloned by Pocket TTS from their
# own lines. DVD clip window 2:00-8:00 (needs the vocals from prep_film_refs.sh). Usage: run_speakers_demo.sh [THRESHOLD]
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
TH=${1:-0.3}
MINS=${2:-15}   # clusters with less speech are merged into the nearest bigger one
CLIP=$B/clips/notld-dvd/night-15min.mkv
SUBS=$B/clips/notld-dvd/en.srt   # source subtitles: lektor translates with film context
V=$B/out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav
D=$B/out/film/speakers-$TH-$MINS
cd "$B/out/film"
nice -n 19 "$B/venv/pocket/bin/python" "$L/proto/diarize.py" "$V" "$SUBS" "$D" --offset 120 --start 120 --end 480 \
  --threshold "$TH" --min-seconds "$MINS" 2>&1 | grep -v -i warn | tail -2
nice -n 19 "$B/venv/pocket/bin/python" "$L/proto/tts_server.py" pocket --ref "$B/src/pocket-pl/reference.wav" \
  --voices "$D/voices" --threads 4 --port 8795 > "$D/server.log" 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q ready "$D/server.log" && break; sleep 2; done
nice -n 19 "$B/venv/piper/bin/python" "$L/proto/lektor.py" run "$CLIP" --subs "$SUBS" --start 120 --end 480 \
  --voice "openai:http://127.0.0.1:8795/v1?model=pocket&voice=default&speed=0" \
  --speakers "$D/speakers.json" --speaker-voice "openai:http://127.0.0.1:8795/v1?model=pocket&voice={speaker}&speed=0" \
  --src English --about "Night of the Living Dead (1968)" \
  --llm "claude -p --model haiku" --audio-only "$D/dub.m4a" --work "$D/work" 2>&1 | grep -E '"(speakers|fit|done)"'
kill $SP
cp "$D/dub.m4a" "$B/listen/mix/mówcy z filmu (diaryzacja $TH, min $MINS s, Pocket klonuje każdego, z kontekstem), 2:00-8:00.m4a"
python3 "$L/bench/make_listen_page.py" "$B" > /dev/null
echo done
