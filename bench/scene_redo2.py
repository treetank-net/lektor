"""Lines whose start is spoiled by the end of the voice sample leaking in: the same sample with 0.35 s of silence at its end.
(venv/od) scene_redo2.py x BENCH_DIR -> learn/full3/vc-in"""
import json
import numpy as np
import parselmouth
from scene_full import B, L, SR, T, rd
D = B / "learn/full3/vc-in"
(D / "ref").mkdir(parents=True, exist_ok=True)
SAY = {int(t[0]): t[5] for t in T}
items = []
for x in json.load(open(L / "vc-in/manifest.json"))["items"]:
    i = int(x["out"][:4])
    if i in (2, 4, 8, 12, 25, 40, 41, 44, 58):
        y = rd(L / "vc-in" / x["ref"])
        m = int(0.03 * SR)
        y[-m:] *= np.linspace(1, 0, m)
        parselmouth.Sound(np.r_[y, np.zeros(int(0.35 * SR))], SR).save(str(D / x["ref"]), "WAV")
        items.append(x | {"text": SAY[i], "seed": x["seed"] + 4, "out": f"{i:04d}-mix-{x['seed'] + 4}.wav"})
(D / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
print(len(items), "items")
