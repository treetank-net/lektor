"""How far can one take be made cheaper without hearing it? The work of X-Voice = steps x passes a step; now 16 x 3 = 48. Ways: a 16 x 3 = 48 (now, made anew: the time under the same heat), b 10 x 3 = 30, c 7 x 3 = 21, d 7 x 2 = 14 (one pull instead of two). 10 and 7 are step tables the generator brings with it (EPSS).
The same samples, draws and lengths. Four lines (the owner, 2026-12-31 21:18: no ideal measuring, fewer samples) which come out whole at 16.
Usage (venv/od, from bench/): speed_try.py make|speak|measure BENCH -> projects/cellar-match/out/speed_*, out/speed/measure.json. likeness = cosine to way a of the same line (two draws of the usual way differ by .01-.05 in likeness to the actor)."""
import importlib.machinery, importlib.util, json, re, shutil, sys
from pathlib import Path
import numpy as np
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/speed_in", B / "out/speed"; LINES = [5, 12, 27, 36]; W = dict(a=dict(steps=16), b=dict(steps=10), c=dict(steps=7), d=dict(steps=7, layered=False, cfg=2.0))
if C == "make":
    items = {i["out"][:-4]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}; (I / "ref").mkdir(parents=True, exist_ok=True); M = []
    for k in LINES: i = items[f"{k:04d}-0"]; shutil.copy(P / "out/run_in" / i["ref"], I / i["ref"]); M += [i | w | dict(out=f"{k:04d}-{n}.wav") for n, w in W.items()]
    json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(M), "takes")
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); m.Project(P).gpu("speed", ["venv/xv/bin/python", "code/bench/xvoice_run.py", "{w}/speed_in", "{w}/speed_raw"], ["out/speed_in"], ["out/speed_raw"], 90)
    import subprocess; O.mkdir(parents=True, exist_ok=True); (O / "took.txt").write_text(subprocess.run(["ssh", m.CFG["gpu_host"], f"grep took {m.CFG['gpu_dir']}/out/guard-{m.Project(P).name}_speed.out"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout)
else:
    from heard import heard
    from voice_like import voice, hz
    F = json.load(open(P / "out/match/film.json")); who = {str(l[0]): l[1] for l in json.load(open(P / "lines.json"))}; u = lambda v: np.asarray(v) / np.linalg.norm(v); T = {a: float(b) for a, b in re.findall(r"(\S+)\.wav audio.*took ([\d.]+)", (O / "took.txt").read_text())}; R = {}
    for i in json.load(open(I / "manifest.json"))["items"]:
        n = i["out"][:-4]; k = str(int(n[:4])); f = P / "out/speed_raw" / i["out"]; v = voice(f); h = heard(f, i["text"]); R[n] = dict(v=v, him=float(v @ u(np.mean([q["v"] for j, q in F.items() if who[j] == who[k] and j != k and (q["off"] or 0) <= .4], 0))), hz=hz(f), worst=h["worst"], broken=h["broken"], heard=h["heard"], took=T.get(n))
    for w, s in W.items():
        Q = {n: r for n, r in R.items() if n[-1] == w}; A = [R[n[:-1] + "a"] for n in Q]; print(w, s, "| broken", sum(r["broken"] for r in Q.values()), "of", len(Q), "| like the actor %.3f" % np.mean([r["him"] for r in Q.values()]), "| like way a %.3f" % np.mean([r["v"] @ a["v"] for r, a in zip(Q.values(), A)]), "| pitch off way a %.1f st" % np.median([abs(12 * np.log2(r["hz"] / a["hz"])) for r, a in zip(Q.values(), A) if r["hz"] and a["hz"]]), "| s a take, middle", np.median([r["took"] for r in Q.values() if r["took"]] or [0]), "| broken:", [r["heard"][:80] for r in Q.values() if r["broken"]])
    json.dump({n: {a: b for a, b in r.items() if a != "v"} for n, r in R.items()}, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
