#!/bin/bash
# Full lektor run on the public-domain clip with two voices: Pocket TTS pl (natural, cloned from a reference clip,
# via proto/tts_server.py) and Piper gosia. Outputs MKV with the extra Polish track + an m4a for the listening page.
# Usage: run_film_demo.sh [REF.wav] [NAME]   (default: the Pocket model card's reference)
set -u
B=~/.cache/lektor-bench
L=$(cd "$(dirname "$0")/.." && pwd)
REF=${1:-$B/src/pocket-pl/reference.wav}
NAME=${2:-cardref}
CLIP=${CLIP:-$B/clips/notld-dvd/night-15min.mkv}   # DVD release, first 15 min
SUBS=${SUBS:-$B/clips/notld-dvd/en.srt}   # OpenSubtitles en (fitted in MagneticPlayer research)
EXTRA_ARGS=(--src "${SRC:-English}" --about "${ABOUT:-Night of the Living Dead (1968)}")   # translate with film context
G=${G:-gosia-ctx}   # name of the Piper run
LLM="claude -p --model haiku"
mkdir -p "$B/out/film" "$B/listen/mix"
cd "$B/out/film"

nice -n 19 "$B/venv/pocket/bin/python" "$L/proto/tts_server.py" pocket --ref "$REF" --threads 4 --port 8794 \
  > "pocket-$NAME.server.log" 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q ready "pocket-$NAME.server.log" && break; sleep 2; done
/usr/bin/time -v nice -n 19 "$B/venv/piper/bin/python" "$L/proto/lektor.py" run "$CLIP" --subs "$SUBS" \
  --voice "openai:http://127.0.0.1:8794/v1?model=pocket&voice=default&speed=0" --llm "$LLM" "${EXTRA_ARGS[@]}" \
  --out "notld-pocket-$NAME.mkv" --work "work-pocket-$NAME" > "pocket-$NAME.log" 2>&1
kill $SP
grep -E '"(calibrate|fit|place|done)"|Elapsed|Maximum resident' "pocket-$NAME.log"

if [ ! -s notld-piper-$G.mkv ]; then
  /usr/bin/time -v nice -n 19 "$B/venv/piper/bin/python" "$L/proto/lektor.py" run "$CLIP" --subs "$SUBS" \
    --voice "piper:$B/models/piper/pl_PL-gosia-medium.onnx" --llm "$LLM" "${EXTRA_ARGS[@]}" \
    --out notld-piper-$G.mkv --work work-piper-$G > piper-$G.log 2>&1
  grep -E '"(fit|done)"|Elapsed' piper-$G.log
fi
# 3-minute excerpts with dialogue for the listening page (lektor track only, original ducked underneath)
for f in notld-pocket-$NAME notld-piper-$G; do
  ffmpeg -nostdin -v error -y -ss 133 -t 180 -i "$f.mkv" -map 0:a:1 -c:a aac -b:a 128k "$B/listen/mix/$f 2:13-5:13.m4a"
done
python3 "$L/bench/make_listen_page.py" "$B" > /dev/null
echo done
