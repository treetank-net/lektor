"""Does a wider melody and a longer opening consonant bring our clips nearer to natural Polish without spoiling the sound? The chosen takes of the first scene, corrected again. Usage (venv/od, from bench/, with ONSET, SWELL, DIRECT set): swell_try.py BENCH PART OF"""
import json, os, sys, shutil
from pathlib import Path
B = Path(sys.argv[1]).expanduser(); n, k = map(int, sys.argv[2:4]); C = json.load(open(B / "learn/direct2/choice.json"))["llm"]; sys.argv = ["x", "x", str(B), "none"]
import scene_full, direct, torch; torch.set_num_threads(1)
T = {t[0]: t[5] for t in scene_full.T}; D = B / os.environ["DIRECT"]; (D / "takes").mkdir(parents=True, exist_ok=True); (D / "pick").mkdir(exist_ok=True); out = {}
for i, v in [(i, v) for i, v in C.items() if v["g"] and 4 <= len(T[i].split()) <= 14 and (B / f"out/night_out/{v['take']}.wav").exists()][n::k]:
    r = direct.take(B / f"out/night_out/{v['take']}.wav", int(i), T[i]); q = max((q for q in r["versions"] if q["who"] == "llm" and q["g"]), key=lambda q: q["total"]); out[i] = {x: q[x] for x in ("g", "fit", "clean", "change", "blur", "saw", "obey", "total")}; shutil.copy(q["file"], D / f"pick/{int(i):04d}.wav")
json.dump(out, open(D / f"out-{n}.json", "w"))
