"""One take, several cleanings by Sidon (the input shifted by 0, 5, 10, 15 ms), made into one clip. The owner, 2026-12-30 00:20: the cleanest one may be bad in another place, so consider the mean of two waves too.
patch = the cleanest version; pieces from silence to silence replaced where it is flawed | spec = loudness of every spectrogram cell averaged (geometric), phase from the cleanest: only where no version is clean
Heard 2026-12-30 00:27 (takes 0-65 / 0-42): mean of the four waves "disgusting, a cyborg" / "horrible", though the waves agree .87-.93 in loud places: dropped. spec: defect in "idź" / good. Pieces changed inside sounds, with crossfades: defect at the end of "Hanka" / wobble in "taj": dropped. (The wobble is probably not the join's fault: in the "j" the RAW take 0-42 already falls from 132 to 84-95 Hz and comes back to about 160 in "u"; every cleaning keeps it. card.py names it: jump of 10 st in "u". Such a take should be rejected, not cleaned.) None of this was seen by blur, nor by blur in other bands or quick changes of loudness: the measure knows Sidon's own flaw, not flaws made by mixing. So: do not mix inside a sound.
Usage: (venv/od) x BENCH RAW.wav OUT_DIR TEXT CLEAN0.wav:0 CLEAN1.wav:5 ... (file:shift in ms) -> OUT_DIR/{one*,spec,patch}.wav, prints how well the waves agree and the blur of each"""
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


def patch(X, D, spec, d_spec):  # the cleanest version; a piece from silence to silence is replaced only when it is flawed and another version is clearly cleaner there
    n = min(D.shape[1], *(len(x) // H for x in X)); E = np.array([[10 * np.log10((x[i * H:(i + 1) * H] ** 2).mean() + 1e-12) for i in range(n)] for x in X]); E = (E - E.max(1, keepdims=True)).max(0); q = E < -30; cut = []; i = 0
    while i < n:
        j = i
        while j < n and q[j]: j += 1
        if j - i >= 2: cut.append(i + int(E[i:j].argmin()))
        i = max(j, i + 1)
    edge = sorted({0, *cut, n}); P = [(a, b) for a, b in zip(edge, edge[1:]) if E[a:b].max() > -20]; bad = np.array([[d[a:b].max() for a, b in P] for d in D]); base = int(np.lexsort((bad.sum(1), bad.max(1)))[0]); out = X[base].copy(); say = []
    for k, (a, b) in enumerate(P):
        v = int(bad[:, k].argmin()); y, how = X[v], str(v); w = bad[v, k]
        if bad[base, k] < .35 or bad[base, k] - w < .08: v = base; how = str(base); w = bad[base, k]
        if w >= .3 and d_spec[a:b].max() < w - .08: y, how, w = spec, "spec", d_spec[a:b].max()  # no single version is clean here
        if how != str(base): m = np.interp(np.arange(len(out)), [a * H, a * H + 480, b * H, b * H + 480], [0, 1, 1, 0]); out = out * (1 - m) + y[:len(out)] * m
        say.append(f"{a / 100:.2f}-{b / 100:.2f}s: {how} ({w:.2f}, base {bad[base, k]:.2f})")
    return out, base, say


if __name__ == "__main__":
    raw, O, text = Path(A[0]), Path(A[1]), A[2]; O.mkdir(parents=True, exist_ok=True); X, bad = [], []
    for s in A[3:]:
        f, ms = s.rsplit(":", 1); X.append(sf.read(f)[0][int(ms) * 48:])
    n = min(map(len, X)); X = [x[:n] for x in X]
    for i, x in enumerate(X): sf.write(O / f"one{i}.wav", x, R, subtype="FLOAT"); d = np.nan_to_num(compare(raw, O / f"one{i}.wav")[0]["blur"]); bad.append(d)
    m = min(map(len, bad)); D = np.clip(np.array([b[:m] for b in bad]), 0, 1); least = lambda d: np.array([d[max(i - 1, 0):i + 2].min() for i in range(len(d))]); D = np.array([least(d) for d in D]); k = int(np.argmin([worst(raw, O / f"one{i}.wav", text)[0][0] for i in range(len(X))])); x = X[k]; e = np.array([10 * np.log10((x[i * H:(i + 1) * H] ** 2).mean() + 1e-12) if i * H < n else -99 for i in range(m)]); e -= e.max(); Y, V = [x], []
    for i in range(len(X)):
        if i != k: y, v = follow(x, X[i]); Y.append(y); V.append(v[:m][e[:len(v)] > -25])
    print("cleanest", k, "| agreement of the waves in loud places, median / worst tenth:", *("%.2f / %.2f" % (np.median(v), np.percentile(v, 10)) for v in V)); S = [stft(y, R, nperseg=1024, noverlap=768)[2] for y in Y]; g = np.exp(np.mean([np.log(abs(s) + 1e-7) for s in S], 0)) * np.exp(1j * np.angle(S[0])); z = istft(g, R, nperseg=1024, noverlap=768)[1][:n]; z = np.pad(z, (0, n - len(z))); sf.write(O / "spec.wav", z, R, subtype="FLOAT"); dz = np.nan_to_num(compare(raw, O / "spec.wav")[0]["blur"]); dz = np.pad(dz, (0, max(m - len(dz), 0)))[:m]
    y, base, say = patch(X, D, z, least(np.clip(dz, 0, 1))); sf.write(O / "patch.wav", y, R, subtype="FLOAT"); print("base", base, "|", "; ".join(say))
    for q in [f"one{i}" for i in range(len(X))] + ["spec", "patch"]: print(f"{q:6}", worst(raw, O / f"{q}.wav", text), flush=True)
