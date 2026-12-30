#!/bin/bash
# After the recording: script.json + raw takes on jmpc -> finished scene. Usage (laptop, from bench/): from_script.sh NAME [takes|all]   NAME = out/NAME_{in,out} on jmpc
# takes = measure and correct only. CPU here: two slow cores. Cleaning runs on the GPU of jmpc under night_guard.py, not while a film is playing.
set -e; B=$HOME/.cache/lektor-bench; PY=$B/venv/od/bin/python; cd "$(dirname "$0")"
export SCRIPT=${SCRIPT:-$B/learn/script/script.json} NIGHT=$1 DIRECT=learn/$1-run OMP_NUM_THREADS=1; R="nice -n 19 taskset -c 10-11 timeout 7000"; D=$B/$DIRECT; mkdir -p $D/takes $D/clean
rsync -a jmpc:.cache/lektor-bench/out/$1_out/ $B/out/$1_raw/
$R $PY scene_script.py trim $B
for i in 0 1; do ($R $PY scene_script.py words $B $i 2; $R $PY scene_script.py judge $B $i 2) & done; wait
for i in 0 1; do $R $PY direct.py x $B all $i 2 & done; wait
$R $PY scene_script.py choose $B
[ "$2" = all ] || exit 0
ssh jmpc 'cd ~/.cache/lektor-bench/code/bench; python3 -c "import jmpc_night as j,sys; b=j.busy(); print(b); sys.exit(bool(b))"'
ssh jmpc "mkdir -p ~/.cache/lektor-bench/out/$1_cin"; rsync -a $D/in/ jmpc:.cache/lektor-bench/out/$1_cin/
ssh jmpc "cd ~/.cache/lektor-bench; END=\$(date -d '+40 minutes' +%H:%M); timeout 2700 python3 code/bench/night_guard.py clean \$END -- venv/xv/bin/python code/bench/repair_sidon.py \$PWD out/$1_cin out/$1_cout cuda; tail -2 out/guard-clean.log"
rsync -a jmpc:.cache/lektor-bench/out/$1_cout/ $D/clean/; $R $PY scene_script.py page $B | grep -v "English stem"
