"""What did our tools do to a clip? Compares it with the raw take it was made from, so no limit depends on the voice. Usage: (venv/od) x BENCH -> the exam | from code: damage(raw, made)
The two are laid over each other by the shape of the spectrum (pitch left out). Then, only where the RAW take speaks:
stretched = the most any .08 s of the raw take was drawn out, times | hole = silence put where the raw take has voice, s | bent = biggest change of melody lasting .04 s, st, after the common shift
A silence between words does not count: there the raw take is silent, or at the quiet border of two words."""
import json, sys
from pathlib import Path
import numpy as np, voice_tools, soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly
SR, HOP = 16000, 160


def load(f):
    x, r = sf.read(f); x = x if x.ndim == 1 else x.mean(1); g = np.gcd(r, SR); return resample_poly(x, SR // g, r // g)


def feats(x):
    n = 512; P = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::HOP] * np.hanning(n))) ** 2; q = np.fft.rfftfreq(n, 1 / SR); m = lambda f: 2595 * np.log10(1 + f / 700); c = np.linspace(m(80), m(7600), 26)
    F = np.maximum(0, 1 - abs(m(q)[:, None] - c[None, 1:-1]) / (c[1] - c[0])); e = 10 * np.log10(P.sum(1) + 1e-9); e -= np.percentile(e, 95); L = 10 * np.log10(P @ F + 1e-9); L = np.maximum(L - np.percentile(L, 99), -55); C = dct(L, axis=1, norm="ortho")[:, 1:9] / 10
    p = voice_tools.Sound(x, float(SR)).to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.); h = p.selected_array["frequency"]; t = np.arange(len(e)) * .01; v = np.interp(t, p.xs(), (h > 0) * 1.) > .7; k = h > 0; st = np.where(v, np.interp(t, p.xs()[k], 12 * np.log2(h[k])), np.nan); st -= np.nanmedian(st); return np.c_[C, np.maximum(e, -45) / 12], e, st


def path(A, B_):  # the cheapest way through both clips; counted by anti-diagonals, whose cells do not depend on each other (the same numbers as cell by cell, about 40 times sooner)
    D = np.sqrt(((A[:, None] - B_[None]) ** 2).sum(2)); n, m = D.shape; G = np.full((n + 1, m + 1), 1e9); G[0, 0] = 0; W = np.zeros((n, m), int)
    for q in range(n + m - 1):
        i = np.arange(max(0, q - m + 1), min(n, q + 1)); j = q - i; d, u, l = G[i, j], G[i, j + 1] + .15, G[i + 1, j] + .15; k = np.where(u < d, 1, 0); c = np.minimum(d, u); k = np.where(l < c, 2, k); G[i + 1, j + 1] = D[i, j] + np.minimum(c, l); W[i, j] = k
    i, j, o = n - 1, m - 1, []
    while i >= 0 and j >= 0: o.append((i, j)); k = W[i, j]; i -= k != 2; j -= k != 1
    return np.array(o[::-1])


def damage(raw, made):
    (A, ea, pa), (C, eb, pb) = feats(load(raw)), feats(load(made)); P = path(A, C); i, j = P.T; n = len(ea); loud = ea > -22; first = np.array([j[i == k].min() for k in range(n)]); cnt = np.array([((i == k) & (eb[j] > -30)).sum() for k in range(n)]); out = {}
    w = 8; r = [((first[k + w] - first[k]) - (eb[first[k]:first[k + w]] < -30).sum()) / w if loud[k:k + w].all() else 0 for k in range(n - w)]; k = int(np.argmax(r)); out["stretched"] = (round(float(r[k]), 1), round(k / 100, 2))
    best = (0, 0.); u = 0
    while u < len(eb):
        z = u
        while z < len(eb) and eb[z] < -30: z += 1
        if z - u >= 4:
            s = i[(j >= u) & (j < z)]; a, b = s.min(), s.max(); near = ea[max(a - 4, 0):b + 5]; quiet = near.min()  # was the raw take quiet here too, or does it speak on?
            if quiet > -26 and u > 5 and z < len(eb) - 5: best = max(best, ((z - u) / 100, round(float(a) / 100, 2)))
        u = max(z, u + 1)
    out["hole"] = best; d = pb[j] - pa[i]; d = d - np.nanmedian(d); d[~loud[i]] = np.nan; q = np.array([np.nanmin(abs(d[k:k + 4])) if not np.isnan(d[k:k + 4]).any() else 0 for k in range(len(d) - 4)]); k = int(np.argmax(q)); out["bent"] = (round(float(q[k]), 1), round(float(i[k]) / 100, 2))
    return out


LIMITS = {"stretched": 1.4, "hole": .06, "bent": 3.}  # set on the 17 clips below, 2026-12-29: 9 of 9 where the owner heard our damage are over a limit, 0 of 7 untouched takes; the one corrected clip he praised is over it too, so "bent" means "listen here", not "bad"


if __name__ == "__main__":
    B = Path(sys.argv[2]); O, T, S, H = B / "out/repair", B / "out/repair_takes/out", B / "out/repair_said/out", B / "out/repair_said2/out"
    for heard, made, raw in (("HankaA paAnicza", "p1_sidon/0", T / "0-28"), ("HankaA paAnicza", "p2_sidon/0", T / "0-28"), ("paAnicza", "v1b_sidon/0", T / "0-28"), ("toOk", "p1_sidon/1", T / "1-27"), ("toOk", "p2_sidon/1", T / "1-27"), ("pogotowie-e", "p1_sidon/5", T / "5-21"), ("pogotowie-e", "p2_sidon/5", T / "5-21"), ("3: wrong", "q2_sidon/2", T / "2-17"), ("3: no closing", "p1_sidon/2", T / "2-17"),
                             ("-", "q1_sidon/0", H / "0-52"), ("-", "q2_sidon/0", H / "0-43"), ("-", "q1_sidon/1", S / "1-42"), ("-", "q2_sidon/1", S / "1-43"), ("-", "q3_sidon/1", S / "1-43"), ("-", "q1_sidon/2", S / "2-53"), ("-", "q1_sidon/5", T / "5-21"), ("- (gentle)", "v1b_sidon/2", T / "2-17")):
        print(f"{heard:16} {made:14}", damage(f"{raw}.wav", O / f"{made}.wav"), flush=True)
