#!/usr/bin/env bash
# Installs parts of lektor into one folder. Nothing outside it is changed (but for the usual caches of uv and Hugging Face), no root. What is there already is skipped.
# Usage: install/install.sh PART...        `lektor` calls it by itself for a part it misses; BASE=folder (~/.cache/lektor-bench)
#   base        1.3 GB  this machine: recognition, separation, measuring, mixing. Always needed
#   piper       0.3 GB  this machine: quick voice for --mode fast, and a clear Polish way of speaking for --mode roles; GPL-3, a program of its own
#   edge        0.05 GB this machine, only when asked for: voices of Microsoft over the internet; the text leaves the computer, unofficial access; LGPL-3, a program of its own
#   phonemes    1.3 GB  this machine: hears a recording sound by sound: "nieplawda", a lisp (optional)
#   torch       3-5 GB  the machine with the card: PyTorch for the card found there. Always needed there
#   chatterbox  3.5 GB   voice generator, MIT                         } one of them
#   xvoice      1.6 GB  voice generator, CC-BY-NC; brings espeak-ng  } is enough
#   sidon       1 GB    cleans the recordings (optional)
#   emotion     0.7 GB  hears the actor's mood for the LLM (optional), non-commercial
# Your own PyTorch: LEKTOR_PYTHON=/path/to/python of an environment with torch and torchaudio; nothing of torch is installed then.
# Another build: LEKTOR_TORCH="2.7.1 cu128" (version, build of download.pytorch.org)
set -euo pipefail; export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600} UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}; PATH=$PATH:$HOME/.local/bin
main() {
BASE=${BASE:-$HOME/.cache/lektor-bench}; HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -gt 0 ] || { sed -n 2,16p "$0"; exit 1; }
for x in uv curl ffmpeg; do command -v $x >/dev/null || { echo "missing: $x"; exit 1; }; done
mkdir -p "$BASE"/{venv,models,ext,out,projects,src}; cd "$BASE"
for p in "$@"; do echo "== $p"; "part_$p"; mkdir -p installed; touch "installed/$p"; done; echo "done: $*"
}
get() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
hf() { get "https://huggingface.co/$1" "$2"; }
site() { "$1/bin/python" -c 'import site; print(site.getsitepackages()[0])'; }
on_gpu() { # an environment which sees everything in gpu
  [ -x venv/gpu/bin/python ] || part_torch
  [ -x "venv/$1/bin/python" ] || uv venv -q --python "$(venv/gpu/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" "venv/$1"
  { site venv/gpu; cat "$(site venv/gpu)/own.pth" 2>/dev/null || true; } > "$(site "venv/$1")/gpu.pth"; }
card() { # version and build of torch for this card
  [ -z "${LEKTOR_TORCH:-}" ] || { echo "$LEKTOR_TORCH"; return; }
  local q; q=$(nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -1) || true
  [ -n "$q" ] || { echo "2.6.0 cpu"; return; }
  local driver=${q%%.*} cap=${q##*, }
  if [ "${cap%%.*}" -ge 12 ]; then echo "2.7.1 cu128"; elif [ "$driver" -ge 525 ]; then echo "2.6.0 cu124"; else echo "2.6.0 cu118"; fi; }

part_base() {
  [ -x venv/od/bin/python ] || uv venv -q --python 3.12 venv/od
  uv pip install -q --index-strategy unsafe-best-match -p venv/od -r "$HERE/od.txt"
  [ -e venv/fw ] || ln -s od venv/fw
  for f in config.json model.bin tokenizer.json vocabulary.txt; do hf "Systran/faster-whisper-small/resolve/main/$f" "models/whisper-small/$f"; done
  f=3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx; get "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/$f" "src/sherpa/$f"; }
part_edge() {
  [ -x venv/edge/bin/python ] || uv venv -q --python 3.12 venv/edge
  uv pip install -q -p venv/edge edge-tts==7.4.2; }
part_piper() {
  [ -x venv/piper/bin/python ] || uv venv -q --python 3.12 venv/piper
  uv pip install -q -p venv/piper piper-tts==1.9.2
  for n in darkman gosia; do for e in onnx onnx.json; do hf "rhasspy/piper-voices/resolve/main/pl/pl_PL/$n/medium/pl_PL-$n-medium.$e" "models/piper/pl_PL-$n-medium.$e"; done; done; }
part_phonemes() {
  for f in config.json preprocessor_config.json vocab.json pytorch_model.bin; do hf "facebook/wav2vec2-xlsr-53-espeak-cv-ft/resolve/main/$f" "models/phonemes/$f"; done; }
part_torch() {
  if [ -n "${LEKTOR_PYTHON:-}" ]; then
    "$LEKTOR_PYTHON" -c 'import torch, torchaudio; print("your torch", torch.__version__, "| sees the card:", torch.cuda.is_available())'
    [ -x venv/gpu/bin/python ] || uv venv -q --python "$LEKTOR_PYTHON" venv/gpu
    "$LEKTOR_PYTHON" -c 'import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)))' > "$(site venv/gpu)/own.pth"
  else
    [ -x venv/gpu/bin/python ] || uv venv -q --python 3.10 venv/gpu
    read -r v b <<< "$(card)"; echo "torch $v, build $b"; [ "$b" != cpu ] || echo "no NVIDIA card: torch for the processor, recording will take hours"
    uv pip install -q -p venv/gpu --index-url "https://download.pytorch.org/whl/$b" "torch==$v" "torchaudio==$v"
  fi
  uv pip install -q -p venv/gpu -r "$HERE/gpu.txt"; venv/gpu/bin/python -c 'import torch, torchaudio, transformers'; }
part_chatterbox() {
  on_gpu cbx; uv pip install -q -p venv/cbx --no-deps -r "$HERE/chatterbox.txt"
  venv/cbx/bin/python -c 'from chatterbox.mtl_tts import ChatterboxMultilingualTTS'
  venv/cbx/bin/python -c 'from huggingface_hub import snapshot_download as d; d("ResembleAI/chatterbox", allow_patterns=["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"])'; }
part_xvoice() {
  command -v git >/dev/null && command -v cc >/dev/null || { echo "missing: git or a C compiler"; exit 1; }; local cm; cm=$(command -v cmake || echo "uvx cmake")
  on_gpu xv; uv pip install -q -p venv/xv --no-deps -r "$HERE/xvoice.txt"
  # the very commit X-Voice asks for; its own prepare_ipa.sh needs root and removes the system's copy
  if ! find ext/espeak -name 'libespeak-ng.so*' 2>/dev/null | grep -q .; then
    [ -d ext/espeak-src ] || git clone -q https://github.com/espeak-ng/espeak-ng.git ext/espeak-src
    git -C ext/espeak-src -c advice.detachedHead=false checkout -q b0b605c8a80f76c4c19e18033c6780c3cc4afc5b
    $cm -S ext/espeak-src -B ext/espeak-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$BASE/ext/espeak" > ext/espeak.log
    $cm --build ext/espeak-build -j 2 >> ext/espeak.log 2>&1; $cm --install ext/espeak-build >> ext/espeak.log
  fi
  [ -d ext/xvoice ] || { git clone -q https://github.com/sunnyxrxrx/X-Voice.git ext/xvoice; git -C ext/xvoice -c advice.detachedHead=false checkout -q e34c380fa6b938ba473978479851664d3ae19061; }
  hf XRXRX/X-Voice/resolve/main/XVoice_Base_Stage1/vocab.txt models/xvoice/vocab.txt
  for f in config.yaml pytorch_model.bin; do hf "charactr/vocos-mel-24khz/resolve/main/$f" "models/xvoice/vocos/$f"; done
  hf XRXRX/X-Voice/resolve/main/XVoice_Base_Stage1/model_600000.safetensors models/xvoice/model_600000.safetensors; }
part_sidon() {
  [ -x venv/gpu/bin/python ] || part_torch
  hf facebook/w2v-bert-2.0/resolve/main/preprocessor_config.json models/sidon/preprocessor_config.json
  local d; d=$(venv/gpu/bin/python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')
  for f in "feature_extractor_$d.pt" "decoder_$d.pt"; do hf "sarulab-speech/sidon-v0.1/resolve/main/$f" "models/sidon/$f"; done; }
part_emotion() {
  [ -x venv/gpu/bin/python ] || part_torch
  venv/gpu/bin/python -c 'from huggingface_hub import snapshot_download as d; d("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", allow_patterns=["*.json", "*.safetensors"])'; }
main "$@"; exit
