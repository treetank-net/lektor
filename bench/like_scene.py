"""Does --voice-match steer the likeness on a whole scene? One take of every line at full, half and low, the same draw and length, made by the program itself. Usage (venv/od, from bench/): like_scene.py speak BENCH | like_scene.py measure BENCH -> out/likes-moved/measure.json (half, low = samples moved by .5 and 1 semitone; the first run, out/likes, had them made with Polish lines: projects cellar-half, cellar-low)
Likeness is against the actor's other film lines (after Sidon, as ours); every pair of settings is compared on the same lines, with a 95 % range from drawing the lines anew."""
import importlib.machinery, importlib.util, json, shutil, subprocess, sys
from pathlib import Path
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); O = B / "out/likes-moved"; X = {"full": "cellar-match", "half": "cellar-near", "low": "cellar-far"}
if len(sys.argv) > 3: O = B / "out/likes-fast"; X = {"full": "cellar-match", "fast": "cellar-fast"}  # like_scene.py speak|measure BENCH fast: the sample as the line alone against balanced, both at full likeness
Q = {l: B / "projects" / n for l, n in X.items()}
if C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); (O / "raw").mkdir(parents=True, exist_ok=True)
    [m.Project(q).speak() for l, q in Q.items() if l != "full"]
    for l, q in Q.items(): [shutil.copy(f, O / f"raw/{f.name[:4]}-{l}.wav") for f in (q / "out/run_raw").glob("*-0.wav")]
    p = m.Project(list(Q.values())[1]); (p.d / "out/likes").exists() or (p.d / "out/likes").symlink_to(O / "raw"); p.gpu("likes", ["venv/xv/bin/python", "code/bench/repair_sidon.py", "$PWD", "{w}/likes", "{w}/likes_clean", "cuda"], ["out/likes"], ["out/likes_clean"], 60)
else:
    import numpy as np, soundfile as sf
    from heard import heard
    from voice_like import embed, hz
    u = lambda v: np.asarray(v) / np.linalg.norm(v); P = Q["full"]; F = json.load(open(P / "out/match/film.json")); who = {l[0]: l[1] for l in json.load(open(P / "lines.json"))}; names = {w: str(n).split(",")[0] for w, n in json.load(open(P / "project.json"))["people"].items()}; D = list(Q.values())[1] / "out/likes_clean"; R = {}
    T = {i["out"][:4]: i["text"] for q in Q.values() for i in json.load(open(q / "out/run_in/manifest.json"))["items"]}
    film = lambda w, k: u(np.mean([v["v"] for q, v in F.items() if who[q] == w and int(q) != k and (v["off"] or 0) <= .4], 0))
    for f in sorted(D.glob("*.wav")):
        k, l = f.stem.split("-"); n = int(k); w = who[str(n)]; x, r = sf.read(f, dtype="float32"); v = u(embed(x, r)); a, b = hz(f), (F.get(str(n)) or {}).get("hz"); R.setdefault(k, {})[l] = dict(v=v, who=w, him=float(v @ film(w, n)), other=max(float(v @ film(o, n)) for o in names if o != w and any(who[q] == o for q in F)), broken_=heard(f, T[k])["broken"], st=abs(12 * np.log2(a / b)) if a and b else None, s=len(x) / r)
    K = [k for k in R if len(R[k]) == len(X)]; print(len(K), "lines at all settings"); out = {}
    for l in X:
        Y = {k: R[k][l] for k in K}; same = {w: np.mean([Y[a]["v"] @ Y[b]["v"] for a in K for b in K if a != b and Y[a]["who"] == Y[b]["who"] == w]) for w in names if sum(Y[k]["who"] == w for k in K) > 1}; across = np.mean([Y[a]["v"] @ Y[b]["v"] for a in K for b in K if Y[a]["who"] != Y[b]["who"]])
        out[l] = dict(himself={names[w]: round(float(np.mean([y["him"] for y in Y.values() if y["who"] == w])), 3) for w in same}, all=round(float(np.mean([y["him"] for y in Y.values()])), 3), other=round(float(np.mean([y["other"] for y in Y.values()])), 3), nearest_wrong=[k for k, y in Y.items() if y["other"] > y["him"]], one={names[w]: round(float(v), 2) for w, v in same.items()}, across=round(float(across), 2), height=round(float(np.median([y["st"] for y in Y.values() if y["st"] is not None])), 1), broken=[k for k, y in Y.items() if y["broken_"]]); print(l, out[l])
    g = np.random.default_rng(1)
    for a, b in ((("full", "half"), ("half", "low"), ("full", "low")) if "half" in X else (("full", "fast"),)): d = np.array([R[k][a]["him"] - R[k][b]["him"] for k in K]); m = [np.mean(g.choice(d, len(d))) for _ in range(4000)]; out[f"{a}>{b}"] = [int((d > 0).sum()), len(d), round(float(d.mean()), 3), *np.round(np.percentile(m, [2.5, 97.5]), 3).tolist()]; print(a, ">", b, "in %d of %d lines, by %.3f (%.3f to %.3f)" % tuple(out[f"{a}>{b}"]))
    json.dump(out, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
