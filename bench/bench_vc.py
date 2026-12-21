"""Voice conversion benchmark: re-voice existing TTS lines (e.g. Piper) with a target timbre (Chatterbox VC).

Usage: python bench_vc.py SRC_DIR TARGET.wav OUTDIR [--device cuda|cpu] [--limit N]
SRC_DIR holds NNN.wav (e.g. a Piper bench run); OUTDIR gets NNN.wav in the target voice + result.json.
RTF = conversion seconds / audio seconds (lower is better). The source keeps words, timing and intonation;
only the timbre changes, so the lektor's duration fit done on the source still holds (to be verified).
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
from chatterbox.vc import ChatterboxVC

src, target, outdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
device, limit = arg("--device", "cuda"), int(arg("--limit", 0))
outdir.mkdir(parents=True, exist_ok=True)
files = sorted(src.glob("[0-9][0-9][0-9].wav"))[: limit or None]

t0 = time.perf_counter()
vc = ChatterboxVC.from_pretrained(device)
vc.set_target_voice(target)
load_s = time.perf_counter() - t0
rows = []
for f in files:
    t = time.perf_counter()
    wav = vc.generate(str(f))
    if device == "cuda":
        torch.cuda.synchronize()
    conv = time.perf_counter() - t
    torchaudio.save(str(outdir / f.name), wav, vc.sr)
    src_s = torchaudio.info(str(f)).num_frames / torchaudio.info(str(f)).sample_rate
    rows.append({"i": int(f.stem), "synth_s": round(conv, 3), "audio_s": round(wav.shape[-1] / vc.sr, 3),
                 "src_audio_s": round(src_s, 3)})
    print(rows[-1], flush=True)
tot = sum(r["synth_s"] for r in rows)
aud = sum(r["audio_s"] for r in rows)
summary = {"model": f"chatterbox-vc {device} -> {Path(target).name}", "lines": len(rows), "load_s": round(load_s, 2),
           "synth_s": round(tot, 2), "audio_s": round(aud, 2), "rtf": round(tot / aud, 4),
           "duration_change": round(aud / sum(r["src_audio_s"] for r in rows), 3),
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
           "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None}
json.dump({"summary": summary, "rows": rows}, open(outdir / "result.json", "w"), indent=1)
print(json.dumps(summary))
