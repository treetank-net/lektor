"""Benchmark Chatterbox Multilingual (Polish) on a corpus, same output format as bench_piper.py.

Usage: python bench_chatterbox.py CORPUS.txt OUTDIR [--device cuda|cpu] [--ref REF.wav] [--limit N]
Without --ref the model's built-in default voice (conds.pt) is used.
RTF = synthesis seconds / audio seconds (lower is better). peak_vram_mb = torch.cuda.max_memory_allocated
(what PyTorch allocated, not the whole process; nvidia-smi shows more).
"""
import json
import resource
import sys
import time
from pathlib import Path

import torch
import torchaudio
import perth  # resemble-perth needs pkg_resources (setuptools < 81); without it the watermarker class is None
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

corpus, outdir = sys.argv[1], Path(sys.argv[2])
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
device, ref, limit = arg("--device", "cuda"), arg("--ref"), int(arg("--limit", 0))
outdir.mkdir(parents=True, exist_ok=True)
lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]
if limit:
    lines = lines[:limit]


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


t0 = time.perf_counter()
model = ChatterboxMultilingualTTS.from_pretrained(device=device)
sync()
load_s = time.perf_counter() - t0
if ref:
    model.prepare_conditionals(ref)

rows = []
for i, text in enumerate(lines):
    sync()
    t = time.perf_counter()
    wav = model.generate(text, language_id="pl")
    sync()
    synth = time.perf_counter() - t
    torchaudio.save(str(outdir / f"{i:03d}.wav"), wav.cpu(), model.sr)
    rows.append({"i": i, "chars": len(text), "synth_s": round(synth, 3), "audio_s": round(wav.shape[-1] / model.sr, 3)})
    print(i, rows[-1], flush=True)

tot_synth = sum(r["synth_s"] for r in rows)
tot_audio = sum(r["audio_s"] for r in rows)
summary = {
    "model": "chatterbox-multilingual " + device + (" ref" if ref else " default-voice"),
    "lines": len(rows),
    "load_s": round(load_s, 2),
    "synth_s": round(tot_synth, 2),
    "audio_s": round(tot_audio, 2),
    "rtf": round(tot_synth / tot_audio, 4),
    "first_line_s": rows[0]["synth_s"],
    "max_line_s": max(r["synth_s"] for r in rows),
    "chars_per_audio_s": round(sum(r["chars"] for r in rows) / tot_audio, 1),
    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
}
json.dump({"summary": summary, "rows": rows}, open(outdir / "result.json", "w"), indent=1)
print(json.dumps(summary))
