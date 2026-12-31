"""Can a voice changer (Chatterbox VC) on the finished clip steer the likeness to the actor, step by step? Eight finished Polish lines of three men; 1, 2, 3 passes, and one pass with a weaker / stronger pull.
Usage (venv/od, from bench/): knob_vc.py make BENCH -> out/kvc/{src,target,p1,p2,p3}; on the card: vc_run.py for p1, p2, p3 in turn | knob_vc.py measure BENCH -> out/kvc/measure.json
The actor is measured on film lines which are neither in the target sample nor the line itself, both with and without Sidon."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
C, B = sys.argv[1], Path(sys.argv[2]).expanduser(); P = B / "projects/cellar-match"; O = B / "out/kvc"; F = json.load(open(P / "out/match/film.json")); WHO = {l[0]: l[1] for l in json.load(open(P / "lines.json"))}
SRC = {k: B / f"out/second/first/{k}-e0.wav" for k in ("0005", "0028", "0012", "0037", "0013", "0019")} | {k: B / f"out/reg/clean/{k}-f0.wav" for k in ("0022", "0027")}; M = {i["out"]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}
mine = lambda w: [k for k in F if WHO[str(int(k))] == w]; film = lambda k, d: P / f"out/match/{d}/{int(k):04d}.wav"; load = lambda f: sf.read(f, dtype="float32"); sec = lambda k: sf.info(film(k, "raw")).duration
if C == "make":
    [(O / d).mkdir(parents=True, exist_ok=True) for d in ("src", "target", "p1", "p2", "p3")]; use = {}
    for w in ("S0", "S1", "S2"):
        good = [k for k in mine(w) if F[k].get("off") is not None and F[k]["off"] <= .15 and sec(k) > 1.2]; u = np.mean([F[k]["v"] for k in good], 0); good.sort(key=lambda k: -float(np.dot(F[k]["v"], u))); pick, t = [], 0
        for k in good[: max(1, len(mine(w)) - 3)]:  # three lines at least stay outside, to be measured against
            if t < 10: pick.append(k); t += sec(k)
        y = []; r = None
        for k in pick: x, r = load(film(k, "raw")); x = x if x.ndim == 1 else x.mean(1); y += [x * .08 / np.sqrt(np.mean(x ** 2)), np.zeros(r // 3, "float32")]
        y = np.concatenate(y); sf.write(O / f"target/{w}.wav", y * min(1, .9 / abs(y).max()), r); use[w] = pick; print(w, "lines", len(mine(w)), "sample", pick, round(t, 1), "s")
    json.dump(use, open(O / "used.json", "w")); it = {n: [] for n in ("p1", "p2", "p3")}
    for k, f in SRC.items():
        x, r = load(f); sf.write(O / f"src/{k}.wav", x, r); t = f"../target/{WHO[str(int(k))]}.wav"
        it["p1"] += [dict(src=f"../src/{k}.wav", target=t, out=f"{k}-p1.wav")] + [dict(src=f"../src/{k}.wav", target=t, out=f"{k}-c{c}.wav", pull=c / 10) for c in (0, 15, 30)]
        it["p2"].append(dict(src=f"../p1/out/{k}-p1.wav", target=t, out=f"{k}-p2.wav")); it["p3"].append(dict(src=f"../p2/out/{k}-p2.wav", target=t, out=f"{k}-p3.wav"))
    for n, v in it.items(): json.dump(dict(items=v), open(O / n / "manifest.json", "w"), indent=1)
else:
    from heard import heard; from voice_like import embed, hz
    use = json.load(open(O / "used.json")); un = lambda v: v / np.linalg.norm(v); e = lambda f: un(embed(*load(f))); E = {(k, d): e(film(k, d)) for k in F for d in ("raw", "clean_film") if F[k].get("off") is not None and sec(k) > .8}; R = {}; T = {k: M[f"{k}-0.wav"]["text"] for k in SRC}
    ref = lambda k, w, d: un(np.mean([v for (q, x), v in E.items() if x == d and WHO[str(int(q))] == w and q not in use[w] and int(q) != int(k)], 0))
    for n in ("src", "c0", "p1", "c15", "c30", "p2", "p3"):
        X = {k: (O / f"src/{k}.wav" if n == "src" else O / f"{'p1' if n[0] == 'c' else n}/out/{k}-{n}.wav") for k in SRC}; X = {k: f for k, f in X.items() if f.exists()}; V = {k: e(f) for k, f in X.items()}; w = {k: WHO[str(int(k))] for k in X}
        if len(X) < 4: continue
        like = {d: {s: round(float(np.mean([V[k] @ ref(k, s, d) for k in X if w[k] == s])), 2) for s in ("S0", "S1", "S2")} for d in ("raw", "clean_film")}; other = np.mean([max(V[k] @ ref(k, s, "raw") for s in ("S0", "S1", "S2") if s != w[k]) for k in X]); off = {k: heard(f, T[k])["off"] for k, f in X.items()}
        R[n] = dict(like=like, other=round(float(other), 2), one=round(float(np.mean([V[a] @ V[b] for a in X for b in X if a != b and w[a] == w[b]])), 2), apart=round(float(np.mean([V[a] @ V[b] for a in X for b in X if w[a] != w[b]])), 2), pitch=round(float(np.median([12 * np.log2(hz(f) / hz(O / f"src/{k}.wav")) for k, f in X.items()])), 1), off=off)
        print(n, "| to the actor (film as it is)", like["raw"], "(after Sidon)", like["clean_film"], "| nearest other", R[n]["other"], "| one voice", R[n]["one"], "| other characters", R[n]["apart"], "| height moved", R[n]["pitch"], "st | broken", {k: v for k, v in off.items() if v > .12}, flush=True)
    json.dump(R, open(O / "measure.json", "w"), indent=1)
