"""First pass against the second (A own Polish take alone, P Polish base + own take, M the actor's film lines + own take): likeness, one voice, words. Usage (venv/od, from bench/): second_measure.py BENCH"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from heard import heard
from voice_like import embed, hz
B = Path(sys.argv[1]).expanduser(); O = B / "out"; WHO = {"0013": "S1", "0019": "S1", "0005": "S0", "0028": "S0", "0012": "S2", "0037": "S2"}; T = {i["out"][:4]: i["text"] for i in json.load(open(O / "second/manifest.json"))["items"]}; u = lambda m: m / np.linalg.norm(m); e = lambda f: embed(*sf.read(f, dtype="float32"))
own = {int(l[0]): l[1] for l in json.load(open(B / "projects/cellar-match/lines.json"))}; F = {k: v for k, v in json.load(open(B / "projects/cellar-match/out/match/film.json")).items()}; film = {w: u(np.mean([v["v"] for k, v in F.items() if own[int(k)] == w], 0)) for w in ("S0", "S1", "S2")}; R = {}
for w, n in (("e", (0,)), ("a", (0, 1)), ("p", (0, 1)), ("m", (0, 1)), ("n", (0, 1)), ("w", (0, 1)), ("k", (0, 1))):
    X = [(k, f) for k in WHO for j in n if (f := next((q for q in (O / f"second/first/{k}-{w}{j}.wav", O / f"second/clean/{k}-{w}{j}.wav", O / f"mixed/clean/{k}-{w}{j}.wav", O / f"repeat/clean/{k}-{w}{j}.wav") if q.exists()), None))]; V = [(k, e(f)) for k, f in X]; H = [heard(f, T[k]) for k, f in X]
    if not V: continue
    R[w] = r = dict(actor=[round(float(np.mean([v @ film[s] for k, v in V if WHO[k] == s])), 2) for s in film], nearest_other=round(float(np.mean([max(v @ film[s] for s in film if s != WHO[k]) for k, v in V])), 2), one_voice=round(float(np.mean([a @ b for k, a in V for j, b in V if k != j and WHO[k] == WHO[j]])), 2), others=round(float(np.mean([a @ b for k, a in V for j, b in V if WHO[k] != WHO[j]])), 2), height=round(float(np.median([abs(12 * np.log2(hz(f) / F[str(int(k))]["hz"])) for k, f in X])), 1), broken=sum(h["off"] > .12 for h in H), clips=len(X))
    print({"e": "first", "a": "A", "p": "P", "m": "M", "n": "N (P without the line)", "w": "W (the line first)", "k": "K (M, another line last)"}[w], "| to the actor Harry Ben Tom", r["actor"], "| nearest other actor", r["nearest_other"], "| one voice", r["one_voice"], "other characters", r["others"], "| height off", r["height"], "st | broken", r["broken"], "of", r["clips"], "|", {f"{k}{j}": h["off"] for j, ((k, f), h) in enumerate(zip(X, H)) if h["off"] > .12})
json.dump(R, open(O / "mixed/measure.json", "w"))
