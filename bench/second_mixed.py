"""Second pass as the owner put it (2026-12-31): the base = the ACTOR'S film lines (English, after Sidon), the end = our own first Polish recording of this line. Usage (venv/od, from bench/, after second_pass.py): second_mixed.py BENCH -> out/mixed. M = this way; compare with A, P of out/second and the first pass."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
B = Path(sys.argv[1]).expanduser(); P = B / "projects/cellar-match"; O = B / "out/mixed"; (O / "ref").mkdir(parents=True, exist_ok=True); L = {l[0]: l for l in json.load(open(P / "lines.json"))}
GR = {"0027": "27", "0019": "19 20", "0021": "21", "0028": "28 29 30", "0037": "37", "0012": "12", "0005": "5"}; en = lambda k: " ".join(L[j][4] for j in GR[k].split())
BASE = {"0013": ["0027", "0019"], "0019": ["0027"], "0005": ["0021", "0028"], "0028": ["0021", "0005"], "0012": ["0037"], "0037": ["0012"]}
rms = lambda x: np.sqrt(np.mean(x[abs(x) > .02 * abs(x).max()] ** 2)); items = []; I = {i["out"]: i for i in json.load(open(B / "out/second/manifest.json"))["items"]}
for k, base in BASE.items():
    own = sf.read(B / f"out/second/first/{k}-e0.wav", dtype="float32")[0]; y = []
    for q in base: x = sf.read(P / f"out/match/clean_film/{q}.wav", dtype="float32")[0]; y += [x * rms(own) / rms(x), np.zeros(12000, "float32")]
    y = np.concatenate(y + [own]); sf.write(O / f"ref/{k}-m.wav", y * min(1, .9 / abs(y).max()), 48000, subtype="FLOAT")
    for n in (0, 1): i = I[f"{k}-a{n}.wav"]; items.append(dict(i, ref=f"ref/{k}-m.wav", ref_text=" ".join(en(q) for q in base) + " ‖ " + i["text"], base_lang="en", out=f"{k}-m{n}.wav"))
items.sort(key=lambda i: i["seed"]); json.dump(dict(items=items), open(O / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(items), items[0]["ref_text"][:300])
