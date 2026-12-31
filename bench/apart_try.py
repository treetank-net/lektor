"""Can two characters be told apart by changing the SAMPLE before the generator reads from it? Harry lower and larger, Tom higher and smaller (pitch and formants together, Praat's Change gender) by 1, 2, 3 semitones; the same lines, draw and lengths as the scene at full likeness (step 0 = like_scene.py's clips).
Usage (venv/od, from bench/): apart_try.py make|speak|measure BENCH -> projects/cellar-match/out/apart_*, out/apart/measure.json
Per step: Harry-Tom likeness (lower = easier to tell apart), each with himself (higher = one voice), likeness to his actor, height, words. A step is useful if the first falls and the second does not."""
import importlib.machinery, importlib.util, json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/apart_in", B / "out/apart"; LINES = {"S0": [0, 5, 21, 28, 31, 38], "S2": [2, 10, 12, 36, 37, 41]}; WAY = {"S0": -1, "S2": 1}; STEPS = (0.0, 0.5, 1, 2, 3)  # 0.0 = the same handling without a shift: what the handling alone does
items = {i["out"]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}


def shift(f, to, st):  # the whole voice moved by st semitones, the tempo kept
    import parselmouth
    from parselmouth.praat import call
    s = parselmouth.Sound(str(f)); q = s.to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"]; r = 2 ** (st / 12); y = call(s, "Change gender", 60, 500, r, float(np.median(q[q > 0])) * r, 1., 1.); sf.write(to, y.values[0] * .98 / max(abs(y.values[0]).max(), .98), int(y.sampling_frequency))


if C == "make":
    (I / "ref").mkdir(parents=True, exist_ok=True); M = []
    for w, ks in LINES.items():
        for k in ks:
            i = items[f"{k:04d}-0.wav"]
            for n in STEPS: r = f"ref/{Path(i['ref']).stem}-{n}.wav"; shift(P / "out/run_in" / i["ref"], I / r, WAY[w] * n); M.append(i | dict(ref=r, out=f"{k:04d}-{n}.wav"))
    json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(M), "takes")
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); p = m.Project(P)
    p.gpu("apart", ["venv/xv/bin/python", "code/bench/xvoice_run.py", "{w}/apart_in", "{w}/apart_raw"], ["out/apart_in"], ["out/apart_raw"], 120); p.gpu("apartclean", ["venv/xv/bin/python", "code/bench/repair_sidon.py", "$PWD", "{w}/apart_raw", "{w}/apart_clean", "cuda"], ["out/apart_raw"], ["out/apart_clean"], 40)
else:
    from heard import heard
    from voice_like import embed, hz
    F = json.load(open(P / "out/match/film.json")); who = {l[0]: l[1] for l in json.load(open(P / "lines.json"))}; u = lambda v: np.asarray(v) / np.linalg.norm(v); R = {}; O.mkdir(parents=True, exist_ok=True)
    film = lambda w, k: u(np.mean([v["v"] for q, v in F.items() if who[q] == w and int(q) != k and (v["off"] or 0) <= .4], 0))
    for n in ("asis", *STEPS):
        for w, ks in LINES.items():
            for k in ks:
                f = B / f"projects/cellar-half/out/likes_clean/{k:04d}-full.wav" if n == "asis" else P / f"out/apart_clean/{k:04d}-{n}.wav"; v = u(embed(*sf.read(f, dtype="float32"))); h = heard(f, items[f"{k:04d}-0.wav"]["text"]); R.setdefault(n, {})[k] = dict(who=w, v=v, him=float(v @ film(w, k)), hz=hz(f), off=h["off"], heard=h["heard"])
    out = {}
    for n, Y in R.items():
        a, b = ([y for y in Y.values() if y["who"] == w] for w in LINES); inn = lambda q: float(np.mean([x["v"] @ y["v"] for x in q for y in q if x is not y])); mid = lambda q: round(float(np.median([y["hz"] for y in q if y["hz"]])))
        out[n] = dict(harry_tom=round(float(np.mean([x["v"] @ y["v"] for x in a for y in b])), 3), harry=round(inn(a), 3), tom=round(inn(b), 3), harry_actor=round(float(np.mean([y["him"] for y in a])), 3), tom_actor=round(float(np.mean([y["him"] for y in b])), 3), hz=[mid(a), mid(b)], broken={k: y["heard"] for k, y in Y.items() if y["off"] > .12}); print(n, out[n], flush=True)
    json.dump(dict(steps=out, each={n: {k: {a: b for a, b in y.items() if a != "v"} for k, y in Y.items()} for n, Y in R.items()}), open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
