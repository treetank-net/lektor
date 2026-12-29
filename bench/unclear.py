"""Kinds of unclear speech, one detector each (the owner's idea, 2026-12-29). Clean speech is spoiled on purpose in seven known ways, a model learns to tell the ways apart from the sound alone, then it is tried on ANOTHER recording and on real places the owner judged.
Usage: x BENCH -> corpora/play/unclear.pkl; prints how often each kind is recognised in the other play, by strength.
  muffled   everything above 1 kHz weaker by 5, 10, 15 dB per octave (pillow, teeth)       wall     only the lows left (below 900, 600, 400 Hz) plus a little room
  far       room echo stronger than the voice by 0, 5, 10 dB, plus noise                    tremble  height +-.3, .6, 1 st and loudness +-1.5, 3, 5 dB at 5 to 11 times a second
  rough     loudness of the voice shaken at random up to 70 times a second, 2, 4, 6 dB      airy     voice above 800 Hz replaced by noise of the same colour, 40, 70, 100 %
  swallowed vowels cut to .7, .5, .35 of their length
Features are taken after subtracting the median of the same character's clean pieces, so the recording and the voice do not count."""
import pickle, subprocess, sys, warnings
from multiprocessing import Pool
import numpy as np, parselmouth
from parselmouth.praat import call
from scipy.signal import butter, fftconvolve, sosfilt
from play_openers import C, F, VOW, words
warnings.simplefilter("ignore"); SR = 16000; KIND = ["clean", "muffled", "wall", "far", "tremble", "rough", "airy", "swallowed"]
SRC = {"dulska": lambda f: C.parent / f"dulska/{f}.mp3", "rozmowy": lambda f: next(C.parent.rglob(f"{f}.mp3"))}


def load(play, a): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(SRC[play](F[play][a])), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float)


def pieces(play):
    """Runs of one character's words with gaps under .5 s, 1.2 to 3.5 s long: (act, start, end, who, vowel times)."""
    X, _ = words(play); X.sort(key=lambda w: (w["act"], w["t0"])); G = [[]]
    for w in X:
        g = G[-1]
        if g and (w["act"] != g[0]["act"] or w["who"] != g[0]["who"] or w["t0"] - g[-1]["t1"] > .5 or w["t1"] - g[0]["t0"] > 3.5): G.append([]); g = G[-1]
        g.append(w)
    return [(g[0]["act"], g[0]["t0"] - .05, g[-1]["t1"] + .15, g[0]["who"], [t for w in g for c, t in zip([c for c in w["w"].lower() if c.isalpha()], w["let"]) if c in VOW], " ".join(w["w"] for w in g)) for g in G if g and g[-1]["t1"] - g[0]["t0"] > 1.2 and min(w["sc"] for w in g) > .3]


def stft(x, n=512, h=128): i = np.arange(0, max(1, len(x) - n), h)[:, None] + np.arange(n); return np.fft.rfft(x[i] * np.hanning(n), axis=1)
def istft(Z, L, n=512, h=128):
    y, s = np.zeros(L + n), np.zeros(L + n); w = np.hanning(n)
    for k, f in enumerate(np.fft.irfft(Z, axis=1)): y[k * h:k * h + n] += f * w; s[k * h:k * h + n] += w * w
    return (y / np.maximum(s, .1))[:L]


def spoil(x, kind, lv, v, r):
    """lv = strength 0, 1, 2; v = times of the vowels in the piece; r = random generator."""
    fr = np.fft.rfftfreq(512, 1 / SR); t = np.arange(len(x)) / SR; rms = np.sqrt((x ** 2).mean())
    if kind == "muffled": x = istft(stft(x) * 10 ** (-(5, 10, 15)[lv] * np.log2(np.maximum(fr, 1000) / 1000) / 20), len(x))
    if kind in ("wall", "far"):
        T = r.uniform(.25, .45) if kind == "wall" else r.uniform(.4, .9); q = np.arange(int(T * SR)) / SR; ir = r.normal(size=len(q)) * 10 ** (-3 * q / T); ir /= np.sqrt((ir ** 2).sum()); e = fftconvolve(x, ir)[:len(x)]
        x = sosfilt(butter(4, (900, 600, 400)[lv], fs=SR, output="sos"), x + .4 * e) if kind == "wall" else x + e * 10 ** ((0, 5, 10)[lv] / 20) + r.normal(size=len(x)) * rms * 10 ** (-r.uniform(28, 40) / 20)
    if kind == "tremble":
        f = r.uniform(5, 11) * (1 + .15 * np.interp(t, np.arange(0, t[-1] + .3, .15), r.normal(size=len(np.arange(0, t[-1] + .3, .15))))); ph = 2 * np.pi * np.cumsum(f) / SR + r.uniform(0, 6); d = (.3, .6, 1)[lv]; pos = np.cumsum(2 ** (d * np.sin(ph) / 12)); pos *= (len(x) - 1) / pos[-1]
        x = np.interp(pos, np.arange(len(x)), x) * 10 ** ((1.5, 3, 5)[lv] * np.sin(ph + r.uniform(0, 6)) / 20)
    if kind == "rough": n = sosfilt(butter(2, [15, 70], "band", fs=SR, output="sos"), r.normal(size=len(x) + SR))[SR:]; x = x * 10 ** ((2, 4, 6)[lv] * n / n.std() / 20)
    if kind == "airy":
        Z = stft(x); A = np.abs(Z); k = np.ones(25) / 25; S = np.sqrt(np.apply_along_axis(lambda a: np.convolve(a, k, "same"), 1, A ** 2)); N = S * (r.normal(size=Z.shape) + 1j * r.normal(size=Z.shape)) / 2 ** .5; m = np.clip((fr - 500) / 600, 0, 1) * (.4, .7, 1)[lv]; x = istft(Z * np.sqrt(1 - m) + N * np.sqrt(m), len(x))
    if kind == "swallowed" and len(v):
        s = parselmouth.Sound(x, SR); M = call(s, "To Manipulation", .01, 75, 500); D = call("Create DurationTier", "d", 0, s.xmax); q = (.7, .5, .35)[lv]; last = 0
        for a in v:
            a0, a1 = max(a - .02, last + .004), min(a + .07, s.xmax - .01)
            if a1 - a0 > .03: [call(D, "Add point", p, c) for p, c in ((a0, 1), (a0 + .003, q), (a1 - .003, q), (a1, 1))]; last = a1
        call([D, M], "Replace duration tier"); x = call(M, "Get resynthesis (overlap-add)").values[0]
    if kind == "clean" and lv == 2 and len(v):  # the resynthesis itself must not give "swallowed" away
        s = parselmouth.Sound(x, SR); x = call(call(s, "To Manipulation", .01, 75, 500), "Get resynthesis (overlap-add)").values[0]
    return x * rms / (np.sqrt((x ** 2).mean()) + 1e-9)


NAMES = [f"b{k}" for k in range(8)] + ["floor", "fall", "fallhi", "m2", "m4", "m8", "m16", "m32", "f0fast", "f0slow", "hnr", "hnrhi", "jit", "shim", "voiced", "flux", "dip"]
def feats(x):
    x = x / (np.sqrt((x ** 2).mean()) + 1e-9); x = x + np.random.default_rng(0).normal(size=len(x)) * 1e-4; s = parselmouth.Sound(x, SR); P = np.abs(stft(x, 512, 80)) ** 2; fr = np.fft.rfftfreq(512, 1 / SR); E = 10 * np.log10(P.sum(1) + 1e-6); top = np.percentile(E, 95); on = E > top - 25
    B = np.array([10 * np.log10(P[on][:, (fr >= a) & (fr < b)].sum(1).mean() + 1e-6) for a, b in zip((60, 300, 600, 1000, 1700, 2700, 4000, 5600), (300, 600, 1000, 1700, 2700, 4000, 5600, 7800))]); B -= 10 * np.log10(np.mean(10 ** (E[on] / 10)))
    hi = 10 * np.log10(P[:, fr > 1000].sum(1) + 1e-6); fall = lambda e: np.percentile(e[8:] - e[:-8], 4)
    e = np.clip(E, top - 35, None); q = e - e.mean(); W = np.abs(np.fft.rfft(q * np.hanning(len(q)), 2048)) ** 2; mf = np.fft.rfftfreq(2048, 80 / SR); m = [10 * np.log10(W[(mf >= a) & (mf < 2 * a)].sum() / (W[mf > 1].sum() + 1e-9) + 1e-6) for a in (2, 4, 8, 16, 32)]
    p = s.to_pitch_ac(.005, 75, pitch_ceiling=500).selected_array["frequency"]; st = np.where(p > 0, 12 * np.log2(np.maximum(p, 1) / 100), np.nan); fast, slow = [], []
    for g in np.split(st, np.flatnonzero(np.isnan(st) | np.r_[True, np.abs(np.diff(st)) > 3])):
        g = g[~np.isnan(g)]
        if len(g) > 24: z = np.convolve(np.pad(g, 12, "reflect"), np.hanning(27)[1:-1] / np.hanning(27).sum(), "valid"); slow += list(np.abs(np.diff(z)) * 200 / 10); fast += list(np.abs(g - z))
    H = lambda u: (lambda v: np.median(v[v > -100]) if (v > -100).any() else -10)(parselmouth.Sound(u, SR).to_harmonicity_cc(.01, 75).values[0])
    try: pp = call(s, "To PointProcess (periodic, cc)", 75, 500); j = call(pp, "Get jitter (local)", 0, 0, .0001, .02, 1.3) * 100; sh = call([s, pp], "Get shimmer (local)", 0, 0, .0001, .02, 1.3, 1.6) * 100
    except parselmouth.PraatError: j = sh = np.nan
    N = np.sqrt(P); N = N / N.sum(1, keepdims=True); fl = np.abs(N[4:] - N[:-4]).sum(1); lo = np.convolve(E, np.ones(5) / 5, "same"); big = np.array([lo[max(0, i - 20):i + 21].max() - lo[i] for i in np.flatnonzero(on)])
    v = [*B, np.percentile(E, 3) - top, fall(E), fall(hi), *m, np.log(np.mean(fast) + .02) if fast else np.nan, np.log(np.mean(slow) + .02) if slow else np.nan, H(x), H(sosfilt(butter(4, 1500, "high", fs=SR, output="sos"), x)), np.log(j + .1), np.log(sh + 1), (p > 0)[:len(on)][on[:len(p)]].mean(), np.median(fl[on[4:]]), big.mean()]; return np.array(v, float)


def job(q):
    x, g, i, seed = q; r = np.random.default_rng(seed); v = [t - g[1] for t in g[4]]; out = [("raw", 0, feats(x))]
    for k in KIND: lv = int(r.integers(3)); out.append((k, lv, feats(spoil(x, k, lv, v, r))))
    return i, out


def norm(play, who, f, MED): return f - MED.get((play, who), MED[play, None])


def data(play, n, pool, seed=0):
    G = pieces(play); W = [load(play, a) for a in range(len(F[play]))]; r = np.random.default_rng(seed); I = r.permutation(len(G))[:n]; R = pool.map(job, [(W[G[i][0]][int(G[i][1] * SR):int(G[i][2] * SR)], G[i], i, int(i) + 7) for i in I], chunksize=4); raw = {}
    for i, o in R: raw.setdefault((play, G[i][3]), []).append(o[0][2]); raw.setdefault((play, None), []).append(o[0][2])
    MED = {k: np.nanmedian(v, 0) for k, v in raw.items() if len(v) >= 12 or k[1] is None}; X, y, L = [], [], []
    for i, o in R:
        for k, lv, f in o[1:]: X.append(norm(play, G[i][3], f, MED)); y.append(KIND.index(k)); L.append(lv)
    return np.array(X), np.array(y), np.array(L), MED


if __name__ == "__main__":
    from sklearn.impute import SimpleImputer; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    with Pool(8) as p: X, y, _, M1 = data("dulska", 260, p); U, z, L, M2 = data("rozmowy", 130, p)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.3, max_iter=3000)).fit(X, y); pickle.dump(dict(model=m, med={**M1, **M2}), open(C / "unclear.pkl", "wb")); h = m.predict(U)
    print(f"learned on {len(X)} pieces of Dulska, tried on {len(U)} of the other play; right {np.mean(h == z):.2f} (chance {1 / len(KIND):.2f})\n\n{'really':10s}" + "".join(f"{k[:8]:>9s}" for k in KIND) + "    right at strength 1 2 3")
    for k, n in enumerate(KIND): q = z == k; print(f"{n:10s}" + "".join(f"{np.mean(h[q] == j):9.2f}" for j in range(len(KIND))) + "      " + " ".join(f"{np.mean(h[q & (L == l)] == k):.2f}" for l in range(3)))
