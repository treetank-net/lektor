"""Where a listener would hear a cut: clips that start or stop in full sound, clicks inside a clip, English cut mid-sound.
(venv/od) seams.py x BENCH_DIR"""
import json, sys
import numpy as np
from scene_full import B, L, SR, T, VOC, level, rd

U = json.load(open(B / "listen/cala/use.json"))
voc = rd(VOC)
n = 0
for i, who, a, b, en, pl in T:
    x = rd(B / f"learn/one/pick/{int(i):04d}.wav" if "one" in sys.argv else B / U[i] if i in U else L / f"pick/{int(i):04d}.wav")
    if not np.any(x):  # part of the previous clip
        continue
    e, f = level(x), []
    if e[:2].max() > -28:
        f.append(f"starts in sound {e[:2].max():.0f} dB")
    if e[-6:-3].max() > -22:
        f.append(f"stops in sound {e[-6:-3].max():.0f} dB")
    d = np.abs(np.diff(x, 2))  # a click: a jump far above what surrounds it
    h = int(0.02 * SR)
    loc = np.sqrt(np.convolve(d ** 2, np.ones(h) / h, "same")) + 1e-4
    c = np.where((d > 9 * loc) & (d > 0.05))[0]
    if len(c):
        f.append("click at " + " ".join(f"{t:.2f}" for t in sorted({round(v / SR, 2) for v in c})[:4]))
    s = np.sqrt(np.mean(voc[int(a * SR):int(b * SR)] ** 2))
    for t, q in ((a - 0.2, "before"), (max(b + 0.25, a + len(x) / SR), "after")):  # where the English voice is switched off / on
        r = np.sqrt(np.mean(voc[int((t - 0.03) * SR):int((t + 0.03) * SR)] ** 2)) / s
        if r > 0.5:
            f.append(f"English cut mid-sound {q}")
    if f:
        n += 1
        print(i, pl[:38], "|", "; ".join(f))
print(n, "of", len(T), "lines flagged")
