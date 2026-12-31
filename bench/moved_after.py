"""The voice moved AFTER speaking instead of moving the sample: the same take at every level, so nothing is spoken again and every line of a character gets the same move. Usage (venv/od, from bench/): moved_after.py BENCH -> out/moved-after/NNNN-{full,half,low}.wav, measure.json
Sizes from what an ear tells apart (notes/voice-steps.md): pitch 1.95 semitones, formants 1.73 (70.7 % right, side by side); together sqrt((p/1.95)^2 + (f/1.73)^2) thresholds."""
import json, sys
from pathlib import Path
import numpy as np, parselmouth, soundfile as sf
from parselmouth.praat import call
from voice_like import embed
B = Path(sys.argv[1]).expanduser(); P = B / "projects/cellar-match"; I = B / "projects/cellar-near/out/likes_clean"; O = B / "out/moved-after"; O.mkdir(parents=True, exist_ok=True)
STEP = dict(full=(0, 0), half=(1, .5), low=(2, 1)); WAY = {w: np.sign(v) for w, v in json.load(open(B / "projects/cellar-far/out/match/ways.json")).items()}
who = {l[0]: l[1] for l in json.load(open(P / "lines.json"))}; F = json.load(open(P / "out/match/film.json")); u = lambda v: np.asarray(v) / np.linalg.norm(v); names = dict(S0="Harry", S1="Ben", S2="Tom")
hz = lambda s: (lambda h: float(np.median(h[h > 0])))(s.to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"])
film = lambda w, k: u(np.mean([v["v"] for q, v in F.items() if who[q] == w and int(q) != k and (v["off"] or 0) <= .4], 0)); R = {}
LINES = "0005 0010 0012 0013 0021 0027".split()  # six are enough (the owner, 2026-12-31 21:18)
for f in (I / f"{k}-full.wav" for k in LINES):
    k = f.name[:4]; n = int(k); w = who[str(n)]; s = parselmouth.Sound(str(f)); a = hz(s); r = int(s.sampling_frequency); R[k] = {}
    for l, (p, q) in STEP.items():
        y = s.values[0] if l == "full" else call(s, "Change gender", 60, 500, 2 ** (WAY[w] * q / 12), a * 2 ** (WAY[w] * p / 12), 1., 1.).values[0]
        y = np.asarray(y * min(1, .95 / abs(y).max()), "float32"); sf.write(O / f"{k}-{l}.wav", y, r); v = u(embed(y, r))
        R[k][l] = dict(who=w, him=float(v @ film(w, n)), other=max(float(v @ film(o, n)) for o in names if o != w), st=float(12 * np.log2(hz(parselmouth.Sound(str(O / f"{k}-{l}.wav"))) / a)), v=v)
g = np.random.default_rng(1); K = list(R); out = {}
for l in STEP:
    Y = {k: R[k][l] for k in K}; m = lambda w, h: round(float(np.mean([y[h] for y in Y.values() if y["who"] == w])), 2)
    out[l] = dict(like=round(float(np.mean([y["him"] for y in Y.values()])), 3), other=round(float(np.mean([y["other"] for y in Y.values()])), 3), men={names[w]: m(w, "him") for w in names}, pitch={names[w]: [m(w, "st"), round(float(np.std([y["st"] for y in Y.values() if y["who"] == w])), 2)] for w in names}, across=round(float(np.mean([Y[a]["v"] @ Y[b]["v"] for a in K for b in K if Y[a]["who"] != Y[b]["who"]])), 2), wrong=[k for k, y in Y.items() if y["other"] > y["him"]]); print(l, out[l])
for a, b in (("full", "half"), ("half", "low"), ("full", "low")):
    d = np.array([R[k][a]["him"] - R[k][b]["him"] for k in K]); q = np.percentile([g.choice(d, len(d)).mean() for _ in range(4000)], [2.5, 97.5]); out[f"{a}>{b}"] = [int((d > 0).sum()), len(d), round(float(d.mean()), 3), *np.round(q, 3).tolist()]; print(a, ">", b, out[f"{a}>{b}"])
json.dump(out, open(O / "measure.json", "w"), indent=1)
