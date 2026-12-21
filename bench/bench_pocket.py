"""Benchmark Pocket TTS (Polish 6-layer community fine-tune) on a corpus, same output format as bench_piper.py.

Usage: python bench_pocket.py REFERENCE.wav CORPUS.txt OUTDIR [--int8] [--threads N]
RTF = synthesis seconds / audio seconds (lower is better; < 1 means faster than real time).
first_chunk_s = time to the first streamed audio chunk of line 0 (only if the API exposes streaming).
"""
import json
import resource
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from pocket_tts import TTSModel

ref, corpus, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
int8 = "--int8" in sys.argv
if "--threads" in sys.argv:
    torch.set_num_threads(int(sys.argv[sys.argv.index("--threads") + 1]))
outdir.mkdir(parents=True, exist_ok=True)
lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]

t0 = time.perf_counter()
model = TTSModel.load_model(config="hf://shefowl/pocket-tts-polish-6l/config.yaml", temp=0.3, quantize=int8)
load_s = time.perf_counter() - t0
if "--threads" in sys.argv:  # pocket_tts resets the thread count while loading; set it again
    torch.set_num_threads(int(sys.argv[sys.argv.index("--threads") + 1]))
t0 = time.perf_counter()
state = model.get_state_for_audio_prompt(ref)
prompt_s = time.perf_counter() - t0

first_chunk = None
if hasattr(model, "generate_audio_stream"):
    t = time.perf_counter()
    for _chunk in model.generate_audio_stream(state, lines[0]):
        first_chunk = time.perf_counter() - t
        break

rows = []
for i, text in enumerate(lines):
    t = time.perf_counter()
    wav = model.generate_audio(state, text)
    synth = time.perf_counter() - t
    a = wav.numpy().squeeze()
    sf.write(str(outdir / f"{i:03d}.wav"), a, model.sample_rate)
    rows.append({"i": i, "chars": len(text), "synth_s": round(synth, 3), "audio_s": round(len(a) / model.sample_rate, 3)})
    print(i, rows[-1], flush=True)

tot_synth = sum(r["synth_s"] for r in rows)
tot_audio = sum(r["audio_s"] for r in rows)
summary = {
    "model": "pocket-tts-polish-6l" + (" int8" if int8 else " fp32"),
    "threads": torch.get_num_threads(),
    "lines": len(rows),
    "load_s": round(load_s, 2),
    "voice_prompt_s": round(prompt_s, 2),
    "first_chunk_s": None if first_chunk is None else round(first_chunk, 3),
    "synth_s": round(tot_synth, 2),
    "audio_s": round(tot_audio, 2),
    "rtf": round(tot_synth / tot_audio, 4),
    "first_line_s": rows[0]["synth_s"],
    "max_line_s": max(r["synth_s"] for r in rows),
    "chars_per_audio_s": round(sum(r["chars"] for r in rows) / tot_audio, 1),
    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
}
json.dump({"summary": summary, "rows": rows}, open(outdir / "result.json", "w"), indent=1)
print(json.dumps(summary))
