"""Chatterbox VC over a manifest (the abs agent's corpus batch: notes/learning/board.md, 23:00).

Usage (jmpc, venv/cbx): python vc_manifest.py IN_DIR OUT_DIR
IN_DIR/manifest.json = {"items": [{"src", "ref", "out"}]}, paths relative to IN_DIR; writes OUT_DIR/<out>, seed 0.
"""
import json
import sys
from pathlib import Path

import perth  # needs pkg_resources (setuptools < 81); without it the watermarker class is None
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
import torch
import torchaudio
from chatterbox.vc import ChatterboxVC

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
vc = ChatterboxVC.from_pretrained("cuda" if torch.cuda.is_available() else "cpu")
for it in json.load(open(src / "manifest.json"))["items"]:
    vc.set_target_voice(str(src / it["ref"]))
    torch.manual_seed(0)
    with torch.inference_mode():
        wav = vc.generate(str(src / it["src"]))
    torchaudio.save(str(out / it["out"]), wav.cpu(), vc.sr)
    print(it["out"], flush=True)
