"""Is the ladder of likeness real, line by line? first pass > K (actor + another Polish line) > N (Polish lines only), against the actor's film lines without the line itself. Usage (venv/od, from bench/): ladder_check.py BENCH"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from voice_like import embed
B = Path(sys.argv[1]).expanduser(); O = B / "out"; WHO = {"0013": "S1", "0019": "S1", "0005": "S0", "0028": "S0", "0012": "S2", "0037": "S2"}; u = lambda m: m / np.linalg.norm(m); e = lambda f: u(embed(*sf.read(f, dtype="float32")))
own = {l[0]: l[1] for l in json.load(open(B / "projects/cellar-match/lines.json"))}; F = json.load(open(B / "projects/cellar-match/out/match/film.json")); film = lambda k: u(np.mean([v["v"] for q, v in F.items() if own[q] == WHO[k] and int(q) != int(k)], 0)); D = {}
for w in "eakn":
    for k in WHO:
        X = [f for j in (0, 1) for f in (O / f"second/first/{k}-{w}{j}.wav", O / f"second/clean/{k}-{w}{j}.wav", O / f"repeat/clean/{k}-{w}{j}.wav") if f.exists()]; D[w, k] = [float(e(f) @ film(k)) for f in X]
    print(w, {k: [round(q, 2) for q in D[w, k]] for k in WHO}, "mean %.3f" % np.mean([np.mean(D[w, k]) for k in WHO]))
for a, b in ("ek", "kn", "en"): d = [np.mean(D[a, k]) - np.mean(D[b, k]) for k in WHO]; print(a, ">", b, "in", sum(x > 0 for x in d), "of 6 lines, by %.3f, spread of lines %.3f" % (np.mean(d), np.std(d, ddof=1)))
