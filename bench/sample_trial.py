"""Which sample keeps the actor? Four ways to feed the generator, the same lines and seeds. Usage (venv/od, from bench/): sample_trial.py make BENCH | items BENCH | table BENCH
now = the sample used so far (calm: Johnny 113 Hz, in the scene 138); real = lines from the scene closest to his usual voice and height; clean = real through Sidon; hold = real with a stronger pull towards the sample (cfg 4.5 for 3)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
_a = sys.argv[:]; B = Path(_a[2]).expanduser(); sys.argv = ["x", "x", str(B)]; import scene_full
I = B / "out/sample_in"; V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; T = {t[0]: t for t in scene_full.T}
REAL = dict(S0=("33", "2"), S1=("44", "31", "35")); LINES = "12 38 54 4 18 58 17 57 10 26 40 24".split()  # none of them is in the sample


def make():
    r = sf.info(V).samplerate
    for w, L in REAL.items():
        X = []
        for k in L: x, _ = sf.read(V, start=int(max(T[k][2] - .05, 0) * r), stop=int((T[k][3] + .08) * r)); X += [x.mean(1), np.zeros(int(.12 * r))]
        x = np.concatenate(X[:-1]); sf.write(I / f"ref/{w}-real.wav", x * .9 / abs(x).max(), r); print(w, round(len(x) / r, 1), "s")


def items():
    M = {i["ref"][4:-4]: i for i in json.load(open(B / "out/night_in/manifest.json"))["items"]}; O = []; import shutil
    for w in REAL: shutil.copy(B / f"out/night_in/ref/{w}.wav", I / f"ref/{w}-now.wav")
    for k in LINES:
        t = T[k]; w = t[1]
        for n in ("now", "real", "clean", "hold"):
            f = "real" if n == "hold" else n; O.append(dict(ref=f"ref/{w}-{f}.wav", ref_text=M[w]["ref_text"] if n == "now" else " ".join(T[j][4] for j in REAL[w]), ref_lang="en", text=t[5], dur=round(max(t[3] - t[2], len(t[5]) / 16) + .4, 2), seed=8100, out=f"{k.zfill(4)}-{n}.wav", **(dict(cfg=4.5) if n == "hold" else {})))
    json.dump(dict(items=O), open(I / "manifest.json", "w"), ensure_ascii=False); print(len(O), sorted({T[k][1] for k in LINES}))


def table():
    from voice_like import like; from liveliness import live
    R = {}
    for f in sorted((B / "out/sample_out").glob("*.wav")): k, n = f.stem.split("-"); R.setdefault(n, {})[k] = dict(like(B, T[str(int(k))][1], f), live=live(f))
    both = set.intersection(*(set(v) for v in R.values()))
    for n, v in R.items(): x = [v[k] for k in sorted(both)]; print(f"{n:6} {len(x)} lines: like the actor {np.mean([q['like'] for q in x]):.2f}, {sum(q['like'] >= .38 for q in x)} reach .38, melody {np.median([q['live'] or 0 for q in x]):.1f} st, Johnny {np.median([q['hz'] or 0 for k, q in v.items() if T[str(int(k))][1] == 'S1']):.0f} Hz")


globals()[_a[1]]()
