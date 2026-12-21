#!/bin/bash
# Dub demo: Chatterbox Multilingual on jmpc's GPU, every line synthesised with the actor's own line as the reference
# (emotion and timbre follow the original), Polish text from lektor's context pass; mixed over the Demucs background.
# A short owner-approved jmpc run: the Encode task is paused by jmpc_night.py --now and resumed when the server stops.
# Usage: run_dub_lineref.sh [MINUTES]   (DVD clip window 2:00-8:00)
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
MIN=${1:-25}
PORT=${PORT:-8811}   # 8797 is taken on the laptop by an unrelated http.server
D=$B/out/film/dub-lineref
V=$B/out/laptop-demucs/htdemucs/dialogue-2m-8m
mkdir -p "$D"
scp -q "$L/proto/tts_server.py" jmpc:.cache/lektor-bench/bench/
cat > "$D/jobs.json" <<EOF
[{"name": "jmpc-dub-server", "timeout_s": $((MIN * 60)),
  "cmd": "nice -n 5 venv/cbx/bin/python bench/tts_server.py chatterbox --device cuda --port $PORT --voices out/dub-voices"}]
EOF
scp -q "$D/jobs.json" jmpc:.cache/lektor-bench/bench/jmpc-jobs-dub.json
ssh jmpc "systemctl --user reset-failed lektor-dub lektor-dub-resume 2>/dev/null; \
  systemd-run --user --unit lektor-dub --working-directory=/home/jm/.cache/lektor-bench /usr/bin/python3 \
  /home/jm/.cache/lektor-bench/bench/jmpc_night.py /home/jm/.cache/lektor-bench/bench/jmpc-jobs-dub.json --now $MIN && \
  systemd-run --user --unit lektor-dub-resume --on-active=$((MIN + 10))min --working-directory=/home/jm/.cache/lektor-bench \
  /usr/bin/python3 /home/jm/.cache/lektor-bench/bench/jmpc_night.py --resume-pending" > /dev/null
for i in $(seq 1 60); do ssh jmpc "curl -sf http://127.0.0.1:$PORT/v1/models" > /dev/null && break; sleep 5; done
ssh -N -L $PORT:127.0.0.1:$PORT jmpc &
TUN=$!
sleep 2
if ! curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then
  echo "tunnel/server not reachable"; kill $TUN
  ssh jmpc "kill \$(pgrep -f '[t]ts_server.py chatterbox --device cuda --port $PORT')"; exit 1
fi
/usr/bin/time -v nice -n 19 "$B/venv/piper/bin/python" "$L/proto/lektor.py" run "$B/clips/notld-dvd/night-15min.mkv" \
  --subs "$B/clips/notld-dvd/en.srt" --start 120 --end 480 --vocals "$V/vocals.wav" --vocals-offset 120 --line-ref \
  --voice "openai:http://127.0.0.1:$PORT/v1?model=chatterbox&voice=default&speed=0" \
  --src English --about "Night of the Living Dead (1968)" --llm "claude -p --model haiku" \
  --audio-only "$D/voice-over.m4a" --work "$D/work" > "$D/lektor.log" 2>&1
grep -E '"(line_ref|fit|done)"|Elapsed' "$D/lektor.log"
kill $TUN
ssh jmpc "kill \$(pgrep -f '[t]ts_server.py chatterbox --device cuda --port $PORT') ; sleep 5; tail -3 ~/.cache/lektor-bench/out/night-\$(date +%F).log"
# dub mix: Polish voices over the original background (music, effects) without the original voices
ffmpeg -nostdin -v error -y -i "$D/work/voice.wav" -i "$V/no_vocals.wav" \
  -filter_complex "[1:a]aresample=48000,pan=stereo|c0=c0|c1=c1[bg];[0:a]aresample=48000,pan=stereo|c0=c0|c1=c0,volume=1.6[v];[bg][v]amix=inputs=2:normalize=0[o]" \
  -map "[o]" -c:a aac -b:a 160k "$D/dub.m4a"
cp "$D/dub.m4a" "$B/listen/mix/dubbing Chatterbox GPU, emocja z kwestii aktora, tło z Demucsa, 2:00-8:00.m4a"
python3 "$L/bench/make_listen_page.py" "$B" > /dev/null
echo done
