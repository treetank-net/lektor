"""Accent A/B for the per-line-reference dub (owner, 2026-12-22: Chatterbox with an English actor's line as the
reference speaks Polish with a foreign accent, e.g. a dental "ł").

Usage (jmpc, venv/cbx): python accent_ab.py PAIRS_DIR OUTDIR [--device cuda]
PAIRS_DIR holds lines.json [{"id", "say"}], NNNN-ref.wav (actor's line) and NNNN-pl.wav (a native Polish TTS of
the same text, e.g. Edge). For each line it writes:
  NNNN-a-cfg05.wav  Chatterbox Multilingual, reference = actor, cfg_weight 0.5 (what the dub used)
  NNNN-b-cfg0.wav   same with cfg_weight 0 (the Chatterbox README's advice when the reference language differs)
  NNNN-c-vc.wav     the native Polish TTS line, timbre converted to the actor with Chatterbox VC (words, accent
                    and intonation stay Polish; only the voice changes)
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
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.vc import ChatterboxVC

src, out = Path(sys.argv[1]), Path(sys.argv[2])
device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda"
pool = "--pool" in sys.argv  # reference = this line + ~8 s more of the same speaker (NNNN-pool.wav)
refname = "pool" if pool else "ref"
variants = (("a-pool", 0.5),) if pool else (("a-cfg05", 0.5), ("b-cfg0", 0.0))
out.mkdir(parents=True, exist_ok=True)
lines = json.load(open(src / "lines.json"))
tts = ChatterboxMultilingualTTS.from_pretrained(device=device)  # TTS and VC together do not fit in 4 GB: two phases
rows = {}


def gen(text, **kw):
    for pad in ("", " …", " … …"):  # very short text crashes the alignment analyser
        try:
            return tts.generate(text + pad, language_id="pl", **kw)
        except IndexError:
            pass
    raise RuntimeError(text)


for ln in lines:
    i, ref = ln["id"], src / f"{ln['id']:04d}-{refname}.wav"
    row = rows[i] = {"id": i, "say": ln["say"]}
    torch.cuda.empty_cache()  # a 10 s reference barely fits next to the model on a 4 GB card
    with torch.inference_mode():
        tts.prepare_conditionals(str(ref))
    for tag, cfg in variants:
        t = time.perf_counter()
        with torch.inference_mode():
            wav = gen(ln["say"], cfg_weight=cfg)
        torchaudio.save(str(out / f"{i:04d}-{tag}.wav"), wav.cpu(), tts.sr)
        row[tag] = round(time.perf_counter() - t, 2)
    print(json.dumps(row, ensure_ascii=False), flush=True)
del tts
torch.cuda.empty_cache()
vc = ChatterboxVC.from_pretrained(device)
for ln in lines:
    i = ln["id"]
    t = time.perf_counter()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        wav = vc.generate(str(src / f"{i:04d}-pl.wav"), target_voice_path=str(src / f"{i:04d}-{refname}.wav"))
    torchaudio.save(str(out / f"{i:04d}-c-{'pool' if pool else 'vc'}.wav"), wav.cpu(), vc.sr)
    rows[i]["c-pool" if pool else "c-vc"] = round(time.perf_counter() - t, 2)
json.dump(list(rows.values()), open(out / "result.json", "w"), ensure_ascii=False, indent=1)
