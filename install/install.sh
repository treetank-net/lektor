#!/usr/bin/env bash
# Everything lektor needs, in one folder (about 15 GB): three Python environments, espeak-ng, X-Voice, the models. Nothing outside the folder is changed, no root.
# Usage: install/install.sh [all|laptop|card] [FOLDER]
#   all = one machine with an NVIDIA card; laptop / card = two machines, each its own part. FOLDER = ~/.cache/lektor-bench (the card's part must stay there for now)
# Needs: uv, git, curl, ffmpeg, rsync, a C compiler (for espeak-ng). Run again after a failure: finished parts are skipped.
set -euo pipefail; export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600} UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}
PART=${1:-all}; BASE=${2:-$HOME/.cache/lektor-bench}; HERE=$(cd "$(dirname "$0")" && pwd)
for x in uv git curl ffmpeg rsync; do command -v $x >/dev/null || { echo "missing: $x"; exit 1; }; done
mkdir -p "$BASE"/{venv,models,ext,out,projects}; cd "$BASE"
hf() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { curl -fL --retry 3 -o "$2.part" "https://huggingface.co/$1" && mv "$2.part" "$2"; }; }
env_() { [ -e "venv/$1/ready" ] && return; [ -e "venv/$1/bin/python" ] || uv venv -q --python "$2" "venv/$1"; uv pip install -q --index-strategy unsafe-best-match -p "venv/$1" "${@:4}" -r "$HERE/$3"; touch "venv/$1/ready"; }

if [ "$PART" != card ]; then
  env_ od 3.12 od.txt
  [ -e venv/fw ] || ln -s od venv/fw
  for f in config.json model.bin tokenizer.json vocabulary.txt; do hf "Systran/faster-whisper-small/resolve/main/$f" "models/whisper-small/$f"; done
  f=src/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx; mkdir -p src/sherpa
  [ -s $f ] || { curl -fL --retry 3 -o $f.part "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/$(basename $f)" && mv $f.part $f; }
fi
if [ "$PART" != laptop ]; then
  CMAKE=$(command -v cmake || echo "uvx cmake")
  command -v cc >/dev/null || { echo "missing: a C compiler"; exit 1; }
  env_ cbx 3.10 cbx.txt
  env_ xv 3.10 xv.txt --no-deps
  (cd venv/cbx/lib/python3.10/site-packages && pwd) > venv/xv/lib/python3.10/site-packages/cbx.pth
  # the very commit X-Voice asks for; its own prepare_ipa.sh needs root and removes the system's copy
  if ! find ext/espeak -name 'libespeak-ng.so*' 2>/dev/null | grep -q .; then
    [ -d ext/espeak-src ] || git clone -q https://github.com/espeak-ng/espeak-ng.git ext/espeak-src
    git -C ext/espeak-src -c advice.detachedHead=false checkout -q b0b605c8a80f76c4c19e18033c6780c3cc4afc5b
    $CMAKE -S ext/espeak-src -B ext/espeak-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$BASE/ext/espeak" > ext/espeak.log
    $CMAKE --build ext/espeak-build -j 2 >> ext/espeak.log 2>&1; $CMAKE --install ext/espeak-build >> ext/espeak.log
  fi
  [ -d ext/xvoice ] || { git clone -q https://github.com/sunnyxrxrx/X-Voice.git ext/xvoice; git -C ext/xvoice -c advice.detachedHead=false checkout -q e34c380fa6b938ba473978479851664d3ae19061; }
  hf XRXRX/X-Voice/resolve/main/XVoice_Base_Stage1/model_600000.safetensors models/xvoice/model_600000.safetensors
  hf XRXRX/X-Voice/resolve/main/XVoice_Base_Stage1/vocab.txt models/xvoice/vocab.txt
  for f in config.yaml pytorch_model.bin; do hf "charactr/vocos-mel-24khz/resolve/main/$f" "models/xvoice/vocos/$f"; done
  for f in decoder_cuda.pt feature_extractor_cuda.pt; do hf "sarulab-speech/sidon-v0.1/resolve/main/$f" "models/sidon/$f"; done
  hf facebook/w2v-bert-2.0/resolve/main/preprocessor_config.json models/sidon/preprocessor_config.json
  venv/cbx/bin/python - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", allow_patterns=["*.json", "*.safetensors"])
P
fi
echo "done: $BASE ($PART). Chatterbox and the separation model download themselves at first use. Check: lektor check"
