"""Where did the cleaner (Sidon) invent something? It does not touch the wave: it writes the whole voice anew from features taken every 20 ms, so a small flaw of the raw take can come back as a robotic place (the owner, 2026-12-30 00:04).
compare(raw, clean) lays the two over each other (damage.path) and returns, per 10 ms of the clean clip: t, and where both speak:
blur = how much less one vibration repeats the one before than in the raw take, 1-3 kHz, 0 = the same, 1 = harmonics gone | tone = pitch against the raw take, st | colour = distance of the spectrum's shape, pitch left out
Exam, one line of text, worst syllable: the one place the owner called robotic .42 (whichever raw file is the reference); the same take given to Sidon 10 ms later .19, 5 ms .33, 15 ms .30, each time in another word: chance of the 20 ms grid. AP-BWE .07. The shouted clips where he named no robotic place .17 and .21, the calm one he liked .32. Limit .35, set on these same clips. Then a clip not heard before (0-42: .53, .41, .40): the owner confirmed the defects there (00:20); .35 on the short 'idź' he does not hear.
Usage: (venv/od) x BENCH RAW_DIR CLEAN_DIR TEXT K N -> part K of N, for every clip the three worst places of each, with the syllable"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
from scipy.signal import butter, sosfiltfilt
from damage import SR, feats, load, path


def repeats(x, lo, hi):  # how well one vibration repeats the one before, in a band; and the pitch
    y = sosfiltfilt(butter(4, (lo, hi), "band", fs=SR, output="sos"), x); p = parselmouth.Sound(x, float(SR)).to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=600.); t = np.arange(len(x) // 160 + 1) * .01; h, k = p.selected_array["frequency"], None; k = h > 0
    v = np.interp(t, p.xs(), k * 1.) > .7; f = np.where(v, np.interp(t, p.xs()[k], h[k]), np.nan); out = np.full(len(t), np.nan)
    for i in np.flatnonzero(v):
        c, w, T = i * 160, 120, SR / f[i]; a = y[max(c - w, 0):c + w]; best = -1
        for g in range(int(T * .94), int(T * 1.06) + 2):
            b = y[max(c - w, 0) + g:c + w + g]
            if len(b) == len(a): best = max(best, float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12)))
        out[i] = best
    return out, f


def compare(raw, clean):
    x, y = load(raw), load(clean); (A, ea, _), (C, eb, _) = feats(x), feats(y); P = path(A, C); (ra, fa), (rb, fb) = repeats(x, 1000, 3000), repeats(y, 1000, 3000); n = len(eb); D = {k: np.full(n, np.nan) for k in ("blur", "tone", "colour")}; back = np.array([int(np.median(P[P[:, 1] == j, 0])) for j in range(n)])
    for j in range(n):
        i = back[j]
        if eb[j] < -20 or ea[i] < -20: continue
        s = slice(max(i - 1, 0), i + 2); D["colour"][j] = np.sqrt(((A[s, :8] - C[j, :8]) ** 2).sum(1)).min()
        if j < len(rb) and not np.isnan(rb[j]) and not np.isnan(ra[s]).all(): D["blur"][j] = np.nanmax(ra[s]) - rb[j]; d = 12 * np.log2(fb[j] / fa[s]); D["tone"][j] = np.nanmin(abs(d))
    return D, back



def worst(raw, clean, text):  # the three most blurred syllables: [(blur, word), ...]
    import torch; torch.set_num_threads(1)
    from auto_stress import Sound, words_of
    from waves import MED
    D, back = compare(raw, clean); M = parselmouth.Sound(str(raw)); h = M.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=600.).selected_array["frequency"]; MED["X", 1] = float(np.median(h[h > 0])); W = words_of(text); S = Sound(M, "X", W); z = np.nan_to_num(D["blur"]); z = np.array([z[max(i - 1, 0):i + 2].min() for i in range(len(z))]); o = []
    for r, (a, b) in zip(S.syl, S.vow):
        m = (back >= S.t[a] * 100 - 2) & (back <= S.t[b] * 100 + 2)
        if m.any(): o.append((round(float(z[m].max()), 2), f"{W[r[0]]}: {r[2]}"))
    return sorted(o, reverse=True)[:3]


if __name__ == "__main__":
    B, I, O, text, K, N = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]); sys.argv = [*sys.argv[:3], "0", "1"]
    import torch; torch.set_num_threads(1)
    from auto_stress import Sound, words_of
    from waves import MED
    for f in sorted(I.glob("*.wav"))[K::N]:
        if not (O / f.name).exists(): print(f.stem, "no clean clip"); continue
        D, back = compare(f, O / f.name); M = parselmouth.Sound(str(f)); h = M.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=600.).selected_array["frequency"]; MED["X", 1] = float(np.median(h[h > 0])); S = Sound(M, "X", words_of(text)); vow = [(S.t[a], S.t[b], r[2]) for r, (a, b) in zip(S.syl, S.vow)]; out = {}
        for k, d in D.items():
            z = np.nan_to_num(d); z = np.array([z[max(i - 1, 0):i + 2].min() if k != "colour" else z[max(i - 1, 0):i + 2].mean() for i in range(len(z))]); w = []  # lasting 30 ms
            for a, b, s in vow:
                m = (back >= a * 100 - 2) & (back <= b * 100 + 2); w.append((round(float(z[m].max()), 2), s))
            out[k] = sorted(w, reverse=True)[:3]
        print(json.dumps(dict(clip=f.stem, **out), ensure_ascii=False), flush=True)
