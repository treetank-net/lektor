"""Benchmark Piper on a corpus: load time, per-line synthesis time, audio length, real-time factor, peak RSS.

Usage: python bench_piper.py MODEL.onnx CORPUS.txt OUTDIR [--threads N]
RTF = synthesis seconds / audio seconds (lower is better; < 1 means faster than real time).
"""
import json
import resource
import sys
import time
import wave
from pathlib import Path

from piper import PiperVoice

model, corpus, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)
lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]

t0 = time.perf_counter()
voice = PiperVoice.load(model)
load_s = time.perf_counter() - t0

rows = []
for i, text in enumerate(lines):
    out = outdir / f"{i:03d}.wav"
    t = time.perf_counter()
    with wave.open(str(out), "wb") as wf:
        voice.synthesize_wav(text, wf)
    synth = time.perf_counter() - t
    with wave.open(str(out)) as wf:
        dur = wf.getnframes() / wf.getframerate()
    rows.append({"i": i, "chars": len(text), "synth_s": round(synth, 3), "audio_s": round(dur, 3)})

tot_synth = sum(r["synth_s"] for r in rows)
tot_audio = sum(r["audio_s"] for r in rows)
summary = {
    "model": Path(model).name,
    "lines": len(rows),
    "load_s": round(load_s, 2),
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
