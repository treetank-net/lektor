"""Expressiveness test with Chatterbox Multilingual: does the Polish line follow the actor's delivery?

Usage: python bench_perline.py CUES.json OUTDIR [--device cuda] [--variants flat,mapped,perline]
CUES.json: [{"id", "pl", "ref": "path to the actor's own line (separated vocals)", "arousal": -1..1,
             "actor_ref": "path to a longer clean clip of the same actor"}]  (made by prosody.py cues)
Variants (each writes OUTDIR/<variant>/<id>.wav):
  flat     built-in voice, exaggeration 0.5 (the monotone baseline)
  mapped   actor_ref timbre, exaggeration mapped from the original line's arousal (0.25 calm .. 1.0 shouting)
  perline  the actor's own line as the reference (timbre + delivery), exaggeration 0.5
Timing per line goes to OUTDIR/result.json (RTF = synthesis seconds / audio seconds, lower is better).
"""
import json
import sys
import time
from pathlib import Path

import torch
import torchaudio
import perth  # resemble-perth needs pkg_resources (setuptools < 81); without it the watermarker class is None
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

cues, outdir = json.load(open(sys.argv[1])), Path(sys.argv[2])
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
device = arg("--device", "cuda")
variants = arg("--variants", "flat,mapped,perline").split(",")
if arg("--limit"):
    cues = cues[:int(arg("--limit"))]
model = ChatterboxMultilingualTTS.from_pretrained(device=device)
builtin = model.conds
rows = []
for v in variants:
    (outdir / v).mkdir(parents=True, exist_ok=True)
    for c in cues:
        t = time.perf_counter()
        if v == "flat":
            model.conds = builtin
            wav = model.generate(c["pl"], language_id="pl", exaggeration=0.5)
        elif v == "mapped":
            ex = round(0.25 + 0.75 * (max(-1.0, min(1.0, c["arousal"])) + 1) / 2, 2)
            wav = model.generate(c["pl"], language_id="pl", audio_prompt_path=c["actor_ref"], exaggeration=ex)
        else:
            wav = model.generate(c["pl"], language_id="pl", audio_prompt_path=c["ref"], exaggeration=0.5)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        torchaudio.save(str(outdir / v / f"{c['id']:04d}.wav"), wav.cpu(), model.sr)
        rows.append({"variant": v, "id": c["id"], "synth_s": round(dt, 3), "audio_s": round(wav.shape[-1] / model.sr, 3)})
        print(rows[-1], flush=True)
summary = {}
for v in variants:
    r = [x for x in rows if x["variant"] == v]
    summary[v] = {"lines": len(r), "rtf": round(sum(x["synth_s"] for x in r) / max(1e-9, sum(x["audio_s"] for x in r)), 3)}
json.dump({"summary": summary, "rows": rows}, open(outdir / "result.json", "w"), indent=1)
print(json.dumps(summary))
