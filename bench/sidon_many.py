"""One take, several cleanings by Sidon (the input shifted by 0, 5, 10, 15 ms), made into one clip. The owner, 2026-12-30 00:20: the cleanest one may be bad in another place, so consider the mean of two waves too.
mean = waves laid on each other and averaged | spec = loudness of every spectrogram cell averaged (geometric), phase from the cleanest | best = the cleanest version piece by piece, changed only where it pays, 8 ms crossfade at the lag where the two waves agree
Two takes, 2026-12-30: the four waves agree .87-.93 in loud places, so a mean is possible, but worst tenth .25-.64 and it takes 2-2.6 dB of the 4-8 kHz tones away (spec 1-2 dB, best about 0-1). Worst blur of the takes 0-65 / 0-42: single versions .18-.42 / .29-.53, mean .32 / .43, spec .18 / .29, best .15 / .29 (best is chosen by the same measure, so only an ear can confirm it).
Usage: (venv/od) x BENCH RAW.wav OUT_DIR TEXT CLEAN0.wav:0 CLEAN1.wav:5 ... (file:shift in ms) -> OUT_DIR/{mean2,mean,spec,best}.wav, prints how well the waves agree and the blur of each"""
import sys
from pathlib import Path
A = sys.argv[3:]; B = Path(sys.argv[2]); sys.argv = [*sys.argv[:3], "0", "1"]
import numpy as np, soundfile as sf
from scipy.signal import istft, stft
from sidon_check import compare, worst
R = 48000; H = 480


def lag_at(a, b, c, w=720, m=240):  # the lag of b against a around sample c, and how well they agree there
    p = a[max(c - w, 0):c + w]; best = (-1., 0)
    for g in range(-m, m + 1, 2):
        s = max(c - w, 0) + g; q = b[max(s, 0):s + len(p)]
        if s >= 0 and len(q) == len(p): best = max(best, (float(p @ q / np.sqrt((p @ p) * (q @ q) + 1e-9)), g))
    return best


def follow(a, b):  # b warped onto a: lags at 10 ms steps, smoothed, only where the two agree
    c = np.arange(0, len(a), H); z = [lag_at(a, b, int(i)) for i in c]; v = np.array([k[0] for k in z]); g = np.array([k[1] for k in z], float); g[v < .5] = np.nan; k = ~np.isnan(g); g = np.interp(c, c[k], g[k]); g = np.array([np.median(g[max(i - 2, 0):i + 3]) for i in range(len(g))]); t = np.arange(len(a)); return np.interp(t + np.interp(t, c, g), np.arange(len(b)), b), v


def best(X, D, e):  # piece by piece; D = badness, versions x frames
    n = D.shape[1]; pay = .6 * (e > -30) + .02; C = np.zeros_like(D); W = np.zeros(D.shape, int); C[:, 0] = D[:, 0]
    for j in range(1, n):
        k = int(C[:, j - 1].argmin()); go = C[k, j - 1] + pay[j]; stay = C[:, j - 1]; W[:, j] = np.where(stay <= go, np.arange(len(D)), k); C[:, j] = D[:, j] + np.minimum(stay, go)
    p = [int(C[:, -1].argmin())]
    for j in range(n - 1, 0, -1): p.append(W[p[-1], j])
    p = np.array(p[::-1]); out = X[p[0]].copy(); off = 0; f = 384
    for j in np.flatnonzero(np.diff(p)) + 1:
        c = j * H; y = X[p[j]]; g = lag_at(out, y, c)[1]; r = np.linspace(0, 1, f); src = np.interp(np.arange(c, len(out)) + g * np.clip(1 - np.arange(len(out) - c) / 4800, 0, 1), np.arange(len(y)), y); out[c:c + f] = out[c:c + f] * (1 - r[:len(out) - c]) + src[:f] * r[:len(out) - c]; out[c + f:] = src[f:]
    return out, p


if __name__ == "__main__":
    raw, O, text = Path(A[0]), Path(A[1]), A[2]; O.mkdir(parents=True, exist_ok=True); X, bad = [], []
    for s in A[3:]:
        f, ms = s.rsplit(":", 1); X.append(sf.read(f)[0][int(ms) * 48:])
    n = min(map(len, X)); X = [x[:n] for x in X]
    for i, x in enumerate(X): sf.write(O / f"one{i}.wav", x, R, subtype="FLOAT"); d = np.nan_to_num(compare(raw, O / f"one{i}.wav")[0]["blur"]); bad.append(d)
    m = min(map(len, bad)); D = np.clip(np.array([b[:m] for b in bad]), 0, 1); D = np.array([np.convolve(d, np.ones(3) / 3, "same") for d in D]); k = int(np.argmin([worst(raw, O / f"one{i}.wav", text)[0][0] for i in range(len(X))])); x = X[k]; e = np.array([10 * np.log10((x[i * H:(i + 1) * H] ** 2).mean() + 1e-12) if i * H < n else -99 for i in range(m)]); e -= e.max(); Y, V = [x], []
    for i in range(len(X)):
        if i != k: y, v = follow(x, X[i]); Y.append(y); V.append(v[:m][e[:len(v)] > -25])
    print("cleanest", k, "| agreement of the waves in loud places, median / worst tenth:", *("%.2f / %.2f" % (np.median(v), np.percentile(v, 10)) for v in V)); S = [stft(y, R, nperseg=1024, noverlap=768)[2] for y in Y]; g = np.exp(np.mean([np.log(abs(s) + 1e-7) for s in S], 0)) * np.exp(1j * np.angle(S[0])); b, p = best(X, D, e)
    print("pieces:", " ".join(f"{j / 100:.2f}s->{p[j]}" for j in [0, *(np.flatnonzero(np.diff(p)) + 1)]))
    for name, y in (("mean2", (Y[0] + Y[1]) / 2), ("mean", np.mean(Y, 0)), ("spec", istft(g, R, nperseg=1024, noverlap=768)[1][:n]), ("best", b)): sf.write(O / f"{name}.wav", y, R, subtype="FLOAT")
    for q in [f"one{i}" for i in range(len(X))] + ["mean2", "mean", "spec", "best"]: print(f"{q:6}", worst(raw, O / f"{q}.wav", text), flush=True)
