#!/bin/bash
# Lektor with a small cast of narrators: speakers from diarize.py, each gets a narrator of their gender, two speakers
# of the same gender get different voices (pool: Piper darkman + mc_speech for men, Piper gosia + Pocket card voice
# for women). No cloning: the narrators only follow who speaks. DVD clip window 2:00-8:00.
# Usage: run_cast_demo.sh [SPEAKERS_DIR]   (default: out/film/speakers-0.3-15 from run_speakers_demo.sh)
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
D=${1:-$B/out/film/speakers-0.3-15}
P=$B/models/piper
cd "$B/out/film"
nice -n 19 "$B/venv/pocket/bin/python" "$L/proto/tts_server.py" pocket --ref "$B/src/pocket-pl/reference.wav" \
  --threads 4 --port 8796 > cast.server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q ready cast.server.log && break; sleep 2; done
nice -n 19 "$B/venv/piper/bin/python" "$L/proto/lektor.py" run "$B/clips/notld-dvd/night-15min.mkv" \
  --subs "$B/clips/notld-dvd/en.srt" --start 120 --end 480 --speakers "$D/speakers.json" \
  --voice "piper:$P/pl_PL-darkman-medium.onnx" \
  --voice-m "piper:$P/pl_PL-darkman-medium.onnx" --voice-m "piper:$P/pl_PL-mc_speech-medium.onnx" \
  --voice-f "piper:$P/pl_PL-gosia-medium.onnx" --voice-f "openai:http://127.0.0.1:8796/v1?model=pocket&voice=default&speed=0" \
  --src English --about "Night of the Living Dead (1968)" --llm "claude -p --model haiku" \
  --audio-only "$D/cast.m4a" --work "$D/work-cast" 2>&1 | grep -E '"(gender|cast|fit|done)"'
kill $SP
cat "$D/work-cast/casting.json"
cp "$D/cast.m4a" "$B/listen/mix/lektor-obsada (narrator wg mówcy i płci, bez klonowania), 2:00-8:00.m4a"
python3 "$L/bench/make_listen_page.py" "$B" > /dev/null
echo done
