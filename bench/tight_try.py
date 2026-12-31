"""Does the generator lose words because it is given too much time? It speaks at its own pace (6.8 syllables/s in the middle of 68 takes, whatever was ordered: correlation .14) and leaves the rest silent; the hasty, broken takes are those with the most time to spare. The same lines, samples and draws with the ordered time x 1 (already there), .85, .7.
Usage (venv/od, from bench/): tight_try.py make|speak|measure BENCH -> projects/cellar-match/out/tight_*, out/tight/measure.json"""
import importlib.machinery, importlib.util, json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/tight_in", B / "out/tight"; LINES = [1, 6, 7, 19, 23, 31, 33, 39, 40]; W = {"85": .85, "70": .7}
items = {i["out"][:-4]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}; takes = [f"{k:04d}-{r}" for k in LINES for r in (0, 2) if f"{k:04d}-{r}" in items]
if C == "make":
    I.mkdir(parents=True, exist_ok=True); (I / "ref").exists() or (I / "ref").mkdir(); import shutil
    M = [items[t] | dict(dur=round(items[t]["dur"] * q, 2), out=f"{t}-{n}.wav") for t in takes for n, q in W.items()]; [shutil.copy(P / "out/run_in" / i["ref"], I / i["ref"]) for i in M]; json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(M), "takes")
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); m.Project(P).gpu("tight", ["venv/xv/bin/python", "code/bench/xvoice_run.py", "{w}/tight_in", "{w}/tight_raw"], ["out/tight_in"], ["out/tight_raw"], 90)
else:
    from heard import heard
    R = {}; O.mkdir(parents=True, exist_ok=True); syl = lambda t: len(re.findall(r"[aeyoóuąę]|i(?![aeoóuąę])", t.lower()))
    def net(f):  # seconds of sound, silences over .18 s left out
        x, r = sf.read(f); h = r // 100; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); v = np.flatnonzero(e > np.percentile(e, 95) - 28); g = np.diff(v); return (v[-1] - v[0] + 1 - sum(q for q in g if q > 18)) / 100
    for t in takes:
        for n in ("100", *W):
            f = P / (f"out/run_raw/{t}.wav" if n == "100" else f"out/tight_raw/{t}-{n}.wav"); h = heard(f, items[t]["text"]); s = net(f); R.setdefault(n, {})[t] = dict(pace=round(syl(items[t]["text"]) / s, 1), fills=round(s / (items[t]["dur"] * W.get(n, 1)), 2), worst=h["worst"], broken=h["broken"], heard=h["heard"])
    for n, q in R.items(): print(n, "broken", sum(x["broken"] for x in q.values()), "of", len(q), "| pace, middle", np.median([x["pace"] for x in q.values()]), "| speech fills", np.median([x["fills"] for x in q.values()]), "| broken:", [t for t, x in q.items() if x["broken"]], flush=True)
    for t in takes: print(t, " | ".join(f"{n}: {R[n][t]['pace']} {R[n][t]['worst']} {R[n][t]['heard'][:70]}" for n in R))
    json.dump(R, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
