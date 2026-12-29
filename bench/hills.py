"""Hills and dips of the melody made bigger or smaller, the shape kept (the old way of adding emotion to a pale line). One pass on the raw take, before Sidon. Usage: (venv/od) x BENCH IN.wav OUT.wav TIMES"""
import sys
ARG = sys.argv[3:]; sys.argv = sys.argv[:3] + ["none"]
import numpy as np
from repair_film import R, level, perform, pulses, swings
import parselmouth, soundfile as sf
from scipy.signal import resample_poly
if __name__ == "__main__":
    f, o, k = ARG[0], ARG[1], float(ARG[2]); x, r = sf.read(f); x = level(resample_poly(x, R, r)); p = parselmouth.Sound(x, float(R)).to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); h, t = p.selected_array["frequency"], p.xs(); v = h > 0; st = 12 * np.log2(h[v]); mid = np.median(st)
    m = np.array([np.median(st[abs(t[v] - u) < .02]) for u in t[v]]); ok = abs(st - m) < 3; T, H = t[v][ok], mid + np.clip((st[ok] - mid) * k, -12, 12); _, c, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(c, return_index=True); n = np.array([0, len(x)])
    y = level(perform(x, u, per[i], n, n, lambda s: float(2 ** (np.interp(s, T, H) / 12)), [])); sf.write(o, y, R, subtype="FLOAT"); print("range before %.1f st (10-90 %%), times %.2f" % (np.subtract(*np.percentile(st, [90, 10])), k))
