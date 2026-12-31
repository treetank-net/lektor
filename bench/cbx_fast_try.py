"""Chatterbox as the quick way, with samples made for IT. X-Voice goes on from the END of a sample; Chatterbox takes the way of speaking from the FIRST 6 s, the timbre from the first 10 s and the voice print from all of it, and cannot be told a length. Four lines, one take each:
a  this very film line first, then other clear lines of the actor, up to 14 s (his ears on 2026-12-31 00:38: an accent sometimes, stress rather well placed)
b  the same, cfg 0 (the authors' advice for a sample in another language)
c  way of speaking from the character's own Polish lines spoken by X-Voice once per film and checked; timbre and voice print from a
Usage (venv/od, from bench/): cbx_fast_try.py make|speak|measure BENCH -> projects/cellar-match/out/cbxfast_*, out/cbxfast/measure.txt"""
import importlib.machinery, importlib.util, json, re, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/cbxfast_in", B / "out/cbxfast"; LINES = [5, 12, 27, 36]; O.mkdir(parents=True, exist_ok=True)
who = {int(l[0]): l[1] for l in json.load(open(P / "lines.json"))}; F = {int(k): v for k, v in json.load(open(P / "out/match/film.json")).items()}; text = {int(i["out"][:4]): i["text"] for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}
def join(fs, to, most):
    y, r, s = [], None, 0
    for f in fs:
        x, r = sf.read(f, dtype="float32"); x = x * .08 / (np.sqrt((x[abs(x) > .02 * abs(x).max()] ** 2).mean()) + 1e-9)
        if y and s + len(x) / r > most: continue
        y += [x, np.zeros(r // 5, "float32")]; s += len(x) / r + .2
    y = np.concatenate(y); sf.write(to, y * min(1, .9 / abs(y).max()), r); return round(s, 1)
if C == "make":
    I.mkdir(parents=True, exist_ok=True); M = []; bank = json.load(open(B / "projects/cellar-half/out/match/bank.json")); film = lambda k: P / f"out/match/clean_film/{k:04d}.wav"
    for k in LINES:
        w = who[k]; other = sorted((j for j in F if j != k and who[j] == w and (F[j]["off"] or 0) <= .15 and F[j]["s"] >= 1.2), key=lambda j: abs(np.log2((F[j]["hz"] or 1) / (F[k]["hz"] or 1)))); a = join([film(k)] + [film(j) for j in other], I / f"{k:04d}-film.wav", 14)
        pol = [q["file"] for q in sorted(bank, key=lambda q: q["k"]) if who[q["k"]] == w and q["k"] != k]; c = join(pol, I / f"{k:04d}-pol.wav", 10) if pol else None; print(k, w, "film sample", a, "s, Polish", c, "s")
        base = dict(ref=f"{k:04d}-film.wav", text=text[k], seed=1); M += [base | dict(out=f"{k:04d}-a.wav"), base | dict(out=f"{k:04d}-b.wav", cfg=0.0)] + ([base | dict(out=f"{k:04d}-c.wav", manner=f"{k:04d}-pol.wav")] if pol else [])
    json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); json.dump({i["out"][:-4]: i["text"] for i in M}, open(O / "texts.json", "w"), ensure_ascii=False); print(len(M), "takes")
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); p = m.Project(P)
    p.gpu("cbxfast", ["venv/cbx/bin/python", "code/bench/cbx_run.py", "{w}/cbxfast_in", "{w}/cbxfast_raw"], ["out/cbxfast_in"], ["out/cbxfast_raw"], 40); (O / "took.txt").write_text(subprocess.run(["ssh", m.CFG["gpu_host"], f"grep 'of sound in' {m.CFG['gpu_dir']}/out/guard-{p.name}_cbxfast.out"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout)
    subprocess.run([sys.executable, "tail_cut.py", str(P / "out/cbxfast_raw"), str(O / "cut"), str(O / "texts.json")], check=True, cwd=Path(__file__).parent)
else:
    from heard import heard
    from voice_like import voice
    u = lambda v: np.asarray(v) / np.linalg.norm(v); T = {a: float(b) for a, b in re.findall(r"(\S+)\.wav .*? of sound in ([\d.]+)", (O / "took.txt").read_text())}; R = {}; X = json.load(open(O / "texts.json")); slot = {i["out"][:4]: i["dur"] for i in json.load(open(P / "out/speed_in/manifest.json"))["items"]}
    for n, t in X.items(): f = O / f"cut/{n}.wav"; k = int(n[:4]); h = heard(f, t); R[n] = dict(him=float(voice(f) @ u(np.mean([q["v"] for j, q in F.items() if who[j] == who[k] and j != k and (q["off"] or 0) <= .4], 0))), broken=h["broken"], heard=h["heard"], took=T.get(n), length=round(sf.info(str(f)).duration / slot[n[:4]], 2)); print(n, R[n])
    for w in "abc":
        q = [r for n, r in R.items() if n[-1] == w]
        if q: print(w, "broken", sum(r["broken"] for r in q), "of", len(q), "| like the actor %.3f" % np.mean([r["him"] for r in q]), "| s a take, middle", np.median([r["took"] for r in q if r["took"]] or [0]), "| length against the wanted", [r["length"] for r in q])
    json.dump(R, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
