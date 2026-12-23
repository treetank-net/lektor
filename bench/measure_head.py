"""The heads learned on Spanish-English pairs (measure_pairs.py test) on the owner's clips; test only, nothing is fitted.
Added after the other 16 measures had been reported. Centring as in measure_owner.py. (venv/od) measure_head.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from measure_owner import M, cos, questions
C, Q = dict(np.load(M / "owner-feats.npz")), questions()
V = {e: np.load(M / f"head-{e}.npy") for e in "xh"}
clips, origs = sorted({str(c) for q in Q.values() for g in q for c in g[2]}), sorted({str(g[1]) for q in Q.values() for g in q if g[1]})
f = lambda c, e: C["x|" + c][9] if e == "x" else C["h|" + c]
group = lambda c: str(Path(c).parent) + ("-own" if "/xvd/" in c else Path(c).stem[4:])
mean = {}
for c in clips:
    mean.setdefault(group(c), []).append(c)
un = lambda v: v / np.linalg.norm(v)


def one(o, c, e):
    a = f(o, e) - np.mean([f(k, e) for k in origs], 0)
    b = f(c, e) - np.mean([f(k, e) for k in mean[group(c)]], 0)
    return cos(un(a) @ V[e], un(b) @ V[e])


R = {}
for q in ("E1a", "E1b", "E2", "E7"):
    for n, es in (("head xlsr9", "x"), ("head hubert24", "h"), ("both heads", "xh")):
        p = [int(np.argmax([sum(one(str(g[1]), str(c), e) for e in es) for c in g[2]])) for g in Q[q]]
        w = [g[3] if isinstance(g[3], set) else {g[3]} for g in Q[q]]
        small = min(len(mean[group(str(c))]) for g in Q[q] for c in g[2])
        R[f"{q} {n}"] = [sum(a in b for a, b in zip(p, w)), len(p), f"picks {np.bincount(p, minlength=3).tolist()}", f"smallest version {small} clips"]
json.dump(R, open(M / "head-owner.json", "w"), indent=1)
for k, v in R.items():
    print(k, v)
