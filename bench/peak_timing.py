"""How exactly was a melody placed on the syllables? On human Polish recordings (nEMO clips already analysed by abs_loop.py):
A  where the pitch peak around a stressed (penultimate) syllable lies, as a share of its length (0 = start, 1 = end)
B  what the two-points-per-syllable model does to the speaker's OWN melody: peak moved by (ms), lowered by (st), frame error (st)
C  frame error (st) when the exact curve is only shifted in time
D  how much the syllable edges move when the same clip is aligned again with a few ms of silence in front (aligner frame = 20 ms)
  venv/od/bin/python bench/peak_timing.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import DEFAULT, NEMO, analyse, human, meta, parselmouth, pitch_target, reliable, the_set

M = meta()
ids = list(dict.fromkeys(list(the_set("train")) + list(the_set("test"))))
have = [f for f in ids if (Path.home() / f".cache/lektor-bench/learn/abs/ana/h_{f}.pkl").exists()]
pos, move, low, err, shift = [], [], [], [], {k: [] for k in (0.02, 0.05, 0.1)}
for f in have:
    H = human(f, M)
    st = np.where(H["hz"] > 0, 12 * np.log2(np.maximum(H["hz"], 1) / H["med_hz"]), np.nan)
    ok, t = np.isfinite(st) & (np.abs(st) <= 12), H["t"]
    x, y = pitch_target(H, H, {**DEFAULT, "pitch": "slope"})
    m = np.interp(t, x, y)
    err.append(np.abs(m - st)[ok].mean())
    for k in shift:
        shift[k].append(np.abs(np.interp(t - k, t[ok], st[ok]) - st)[ok].mean())
    for i, s in enumerate(H["syl"]):
        if s["from_end"] != 1 or not reliable(s):
            continue
        d = s["t1"] - s["t0"]
        w = ok & (t >= s["t0"] - 0.5 * d) & (t < s["t1"] + 0.5 * d)
        if w.sum() < 8:
            continue
        T, a, b = t[w], st[w], m[w]
        if a.max() - max(a[0], a[-1]) < 1.0:  # a real peak: at least 1 st above both ends of the window
            continue
        pos.append((T[a.argmax()] - s["t0"]) / d)
        move.append(abs(T[b.argmax()] - T[a.argmax()]) * 1000)
        low.append(a.max() - b.max())
q = lambda v: "median %.2f, middle half %.2f to %.2f, worst tenth from %.2f" % tuple(np.percentile(v, [50, 25, 75, 90]))
print(len(have), "clips,", len(pos), "stressed syllables with a clear peak")
print("A peak position (share of syllable):", q(pos), "| after the syllable's end: %.0f %%, before its start: %.0f %%" % (100 * np.mean(np.array(pos) > 1), 100 * np.mean(np.array(pos) < 0)))
print("B peak moved by, ms:", q(move), "\n  peak lowered by, st:", q(low), "\n  frame error, st: %.2f" % np.mean(err))
print("C frame error of a shifted exact curve, st:", {int(k * 1000): round(float(np.mean(v)), 2) for k, v in shift.items()})
D = []
for f in have[::max(1, len(have) // 14)][:14]:
    s0 = parselmouth.Sound(str(NEMO / "wav" / f"{f}.wav"))
    x, sr = s0.values[0], int(s0.sampling_frequency)
    base = [s["t0"] for s in analyse(s0, M[f]["normalized_text"])["syl"]]
    for p in (0.007, 0.013):
        n = int(p * sr)
        e = [s["t0"] - n / sr for s in analyse(parselmouth.Sound(np.r_[np.zeros(n), x], sr), M[f]["normalized_text"])["syl"]]
        if len(e) == len(base):
            D += list(np.abs(np.array(e) - base) * 1000)
print("D syllable start moved by, ms:", q(D), "n", len(D))
