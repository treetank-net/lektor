"""The owner's rule (melody already in the first half = feeling, tune_where.py) as a detector on what they judged. Usage: x BENCH
Movement in the first half, st, raw and against the character's usual (percentile). (1) ladder: 13 pairs the owner ordered (feeling.py), chance 6.5; (2) the judged places, anger against the rest, AUC, chance .5; (3) judged angry against plain pieces, share of label shuffles as good."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from feeling import LAD, MORE
from play_deep import auc
from play_openers import C, F
from tune_where import halves

if __name__ == "__main__":
    U = json.load(open(C / "unclear.json")); PL = json.load(open(C / "places.json")); SR = 16000
    W = {a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(C.parent / f"dulska/{F['dulska'][a]}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32) for a in range(3)}
    with ThreadPoolExecutor(4) as ex: M = list(ex.map(lambda u: halves(W[u["act"]][int(u["t0"] * SR):int(u["t1"] * SR)], SR), U))
    who = np.array([u["who"] for u in U]); ok = np.array([m is not None for m in M]); print(ok.sum(), "of", len(U), "pieces measured")
    for i, n in enumerate(("movement first half", "movement second half", "share of the first", "movement whole")):
        v = np.array([m[i] if m else np.nan for m in M]); pc = np.array([100 * np.mean(v[ok & (who == w)] < x) if k else np.nan for x, w, k in zip(v, who, ok)])
        lad = [pc[min((j for j, u in enumerate(U) if u["act"] == a and u["who"] == "DULSKA"), key=lambda j: abs(U[j]["t0"] - t))] for a, t in LAD]; pr = [(lad[a - 1], lad[b - 1]) for a, b in MORE]; pr = [p for p in pr if p[0] == p[0] and p[1] == p[1]]
        s, y = [], []
        for a, p, q, z in PL:
            G = [j for j, u in enumerate(U) if u["act"] == a and min(u["t1"], q) - max(u["t0"], p) > .5 and ok[j]]
            if G: s.append(np.mean(pc[G])); y.append(z)
        s, y = np.array(s), np.array(y); g = np.random.default_rng(0); I, K = np.flatnonzero(y == 1), np.flatnonzero(y == 0); b = [auc(s[k], y[k]) for k in (np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000))]
        J = {1: [], 0: []}
        for l in open(Path(__file__).parent.parent / "notes/learning/heard-dulska.jsonl"):
            r = json.loads(l); h = r["heard"].lower()
            if not isinstance(r.get("at"), (int, float)) or not r["act"]: continue
            z = 1 if h.startswith(("anger", "angry", "definitely anger", "all of it angry", "held-back anger")) else 0 if h.startswith(("not angry", "no anger", "neutral", "without emotion")) else None; j = min((j for j, u in enumerate(U) if u["act"] == r["act"] - 1), key=lambda j: abs(U[j]["t0"] - r["at"]))
            if z is not None and abs(U[j]["t0"] - r["at"]) < .3 and ok[j]: J[z].append(pc[j])
        d = np.mean(J[1]) - np.mean(J[0]); al = np.array(J[1] + J[0]); sh = [(lambda p: p[:len(J[1])].mean() - p[len(J[1]):].mean())(g.permutation(al)) for _ in range(5000)]
        print(f"{n:21s} ladder pairs {sum(a > b_ for a, b_ in pr)} of {len(pr)} {np.round(lad).tolist()}; places AUC {auc(s, y):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}] ({len(I)}/{len(K)}); angry {np.mean(J[1]):.0f} plain {np.mean(J[0]):.0f} percentile, shuffles as good {100 * np.mean(np.array(sh) >= d):.1f} % ({len(J[1])}/{len(J[0])})")
