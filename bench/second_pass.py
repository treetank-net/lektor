"""The owner's second pass (2026-12-31): X-Voice reads the line again from OUR OWN Polish recordings instead of the English film. Usage (venv/od, from bench/): second_pass.py BENCH -> out/second/{ref/,manifest.json}, first/LINE-e0.wav = the first pass
A = our first recording of this line alone; P = two clear Polish recordings of the same character (the base), then our first recording of this line. The sample's text is exactly known and its language is Polish."""
import json, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
B = Path(sys.argv[1]).expanduser(); O = B / "out/second"; [(O / d).mkdir(parents=True, exist_ok=True) for d in ("ref", "first")]
night = lambda n: B / f"out/reg/clean/{n}.wav"; peek = lambda k: B / f"out/peek1/clean/{k}-f0.wav"
T = json.load(open(B / "out/ben_texts.json")); M = {i["out"]: i for i in json.load(open(B / "projects/cellar-match/out/run_in/manifest.json"))["items"]}; T = T | {k: M[f"{k}-0.wav"]["text"] for k in ("0005", "0021", "0028", "0012", "0037")}
LINE = {"0013": (night("0013-f0"), 4.54), "0019": (night("0019-f0"), 4.82)} | {k: (peek(k), M[f"{k}-0.wav"]["dur"] + .1) for k in ("0005", "0028", "0012", "0037")}
BASE = {"0013": ["0042", "0022"], "0019": ["0042", "0022"], "0005": ["0021", "0028"], "0028": ["0021", "0005"], "0012": ["0037"], "0037": ["0012"]}; piece = lambda k: night(f"{k}-d0") if k in ("0042", "0022") else peek(k)
rms = lambda x: np.sqrt(np.mean(x[abs(x) > .02 * abs(x).max()] ** 2)); items = []
for k, (f, dur) in LINE.items():
    own = sf.read(f, dtype="float32")[0]; shutil.copy(f, O / f"first/{k}-e0.wav")
    for w, base in (("a", []), ("p", BASE[k])):
        y = []
        for q in base: x = sf.read(piece(q), dtype="float32")[0]; y += [x * rms(own) / rms(x), np.zeros(12000, "float32")]
        y = np.concatenate(y + [own]); sf.write(O / f"ref/{k}-{w}.wav", y * min(1, .9 / abs(y).max()), 48000, subtype="FLOAT")
        items += [dict(ref=f"ref/{k}-{w}.wav", ref_text=" ".join(T[q] for q in base + [k]), ref_lang="pl", text=T[k], dur=round(dur, 2), seed=7000 + n, steps=16, out=f"{k}-{w}{n}.wav") for n in (0, 1)]
items.sort(key=lambda i: i["seed"]); json.dump(dict(items=items), open(O / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(items), "takes", {i["out"]: round(sf.info(O / i["ref"]).duration, 1) for i in items[:12]})
