"""EXPLORATORY, made after seeing score_check.py: is the word stressed by loudness and length rather than height? Usage: score_check2.py x BENCH
Each word gets height above the blue line, loudness (max, dB) and length per letter; each as a rank within the line. Baseline = an average content word of the same line, so that short function words do not help me."""
import pickle, re, sys
import numpy as np
import parselmouth
from scene_full import SR, T, VOC, rd
from score_check import SMALL, find
from score_hand import S
from waves import B
R = {}; [R.update(pickle.load(open(B / f"learn/score_check-{k}.pkl", "rb"))) for k in range(4)]
tt = {int(t[0]): t for t in T}; out = {k: [] for k in ("height", "loudness", "length", "loud+long", "all three")}
rk = lambda v: np.argsort(np.argsort(v)) / (len(v) - 1)
for i in sorted(R):
    W = R[i][0]
    if len(W) < 3: continue
    A = parselmouth.Sound(rd(VOC, tt[i][2], tt[i][3]), SR); I = A.to_intensity(70, .005); x, v = I.xs(), I.values[0]
    lo = np.array([v[(x >= p - .01) & (x <= e + .01)].max() if ((x >= p - .01) & (x <= e + .01)).any() else -99 for _, _, p, e in W])
    h = rk([w[1] for w in W]); l = rk(lo); d = rk([(w[3] - w[2]) / max(2, len(w[0])) for w in W])
    m = find(W, S[i][2].split()[0]); con = [j for j, w in enumerate(W) if w[0] not in SMALL and j != m]
    if not con: continue
    for k, q in (("height", h), ("loudness", l), ("length", d), ("loud+long", l + d), ("all three", h + l + d)):
        out[k].append(np.mean([(q[m] > q[j]) + .5 * (q[m] == q[j]) for j in con]))
rng = np.random.default_rng(0)
for k, v in out.items():
    v = np.array(v); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); print(f"{k:10s} my word beats another content word: {v.mean():.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}] (0.5 = guessing), {len(v)} lines")
