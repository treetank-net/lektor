"""Timbre transfer from several native Polish TTS sources (owner, 2026-12-22: Edge + Chatterbox VC with a ~10 s
same-speaker reference sounded best so far; compare other sources).

Usage (jmpc, venv/cbx): python vc_sources.py PAIRS_DIR OUTDIR SRC [SRC ...]
For every line in PAIRS_DIR/lines.json converts NNNN-SRC.wav to the voice in NNNN-pool.wav -> OUTDIR/NNNN-c-SRC.wav.
"""
import json
import sys
import time
from pathlib import Path

import perth  # needs pkg_resources (setuptools < 81); without it the watermarker class is None
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
import torch
import torchaudio
from chatterbox.vc import ChatterboxVC

src, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
vc = ChatterboxVC.from_pretrained("cuda" if torch.cuda.is_available() else "cpu")
rows = []
for ln in json.load(open(src / "lines.json")):
    i = ln["id"]
    vc.set_target_voice(str(src / f"{i:04d}-pool.wav"))
    for n in names:
        t = time.perf_counter()
        with torch.inference_mode():
            wav = vc.generate(str(src / f"{i:04d}-{n}.wav"))
        torchaudio.save(str(out / f"{i:04d}-c-{n}.wav"), wav.cpu(), vc.sr)
        rows.append({"id": i, "src": n, "s": round(time.perf_counter() - t, 2)})
json.dump(rows, open(out / "result.json", "w"), indent=1)
