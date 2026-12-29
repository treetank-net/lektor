"""How the words are SAID (the owner: anger is heard in how words are pronounced, more than in height and loudness). Usage: x BENCH -> corpora/play/say.json; prints the owner's judged places against the rest.
Per word: clear = by how much the right letter beats the second best one, natural log, mean over letters (low = slurred, strained); jitter = change of period from cycle to cycle, %; shimmer = change of strength from cycle to cycle, %; rough = loudness swing of 20 to 70 per second inside the word, dB.
z against the same character in the same act. WORDS with fewer than 6 periods have no jitter."""
import json, subprocess, sys, unicodedata, warnings
from multiprocessing import Pool
import numpy as np, parselmouth
from parselmouth.praat import call
from play_openers import C, F, end, words
warnings.simplefilter("ignore")
K = ["clear", "jitter", "shimmer", "rough"]
ANGER = [(0, 185.2, 188.5), (0, 258.6, 265.5), (0, 291.5, 293.5), (0, 1747.5, 1762.5), (0, 2419, 2423.5), (0, 2475, 2478), (1, 2063, 2068.5), (1, 2335, 2337.5), (1, 2391.5, 2393.2), (2, 2082, 2085)]
OTHER = [(0, 243, 250), (0, 1794, 1796), (0, 1857.5, 1862.4), (0, 1900.5, 1911.5), (0, 1931.5, 1941), (0, 1949, 1963), (0, 1980, 2009), (0, 2053, 2057), (0, 2210.5, 2217), (0, 2994, 2998), (1, 1766, 1770), (1, 1986.5, 1990), (1, 1798.8, 1800), (1, 2005, 2008), (2, 139, 143), (2, 1209.5, 1213), (2, 1227.5, 1236)]
SENT = {363: "anger", 896: "other", 1640: "other", 721: "other", 1647: "other"}


def act(a):
    f = F["dulska"][a]; x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(C.parent / f"dulska/{f}.mp3"), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float); z = np.load(C / f"{f}.npz"); E = z["e"]; I = {str(c): i for i, c in enumerate(z["letters"])}; hop = float(z["hop"]); X, Z = words("dulska"); out = []
    for w in X:
        if w["act"] != a or w["sc"] < .3: continue
        s = unicodedata.normalize("NFD", w["w"].lower().replace("ł", "l")); s = "".join(c for c in s if c in I and c.isalpha()); L = w["let"]; m = []
        for k, c in enumerate(s[:len(L)]):
            i = int(round(L[k] / hop)); e = E[max(0, i - 1):i + 3].astype(float)
            if not len(e): continue
            j = e[:, I[c]].argmax(); r = e[j].copy(); p = r[I[c]]; r[I[c]] = -99; m.append(min(12, p - r.max()))
        e = end(Z[a], w); y = x[int((w["t0"] - .02) * 16000):int((e + .02) * 16000)]; o = dict(act=a, t0=w["t0"], t1=e, who=w["who"], w=w["w"], clear=float(np.mean(m)) if m else np.nan, jitter=np.nan, shimmer=np.nan, rough=np.nan)
        h = Z[a][0][int(w["t0"] * 100):int(e * 100) + 1]; h = h[h > 0]
        if len(h) > 4 and len(y) > 1200:
            f0 = float(np.median(h)); s_ = parselmouth.Sound(y, 16000)
            try:
                pp = call(s_, "To PointProcess (periodic, cc)", f0 * .7, f0 * 1.45)
                if call(pp, "Get number of points") > 6: o["jitter"] = 100 * call(pp, "Get jitter (local)", 0, 0, .0001, .03, 1.3); o["shimmer"] = 100 * call([s_, pp], "Get shimmer (local)", 0, 0, .0001, .03, 1.3, 1.6)
            except parselmouth.PraatError: pass
            n = 32; g = 10 * np.log10(np.convolve(y ** 2, np.hanning(200) / 100, "same")[::n] + 1e-9); q = g > g.max() - 15; q = g[q]
            if len(q) > 40: q = q - np.convolve(np.pad(q, 15, "edge"), np.ones(31) / 31, "valid"); fr = np.fft.rfftfreq(256, n / 16000); A = np.abs(np.fft.rfft(q * np.hanning(len(q)), 256)) / (len(q) / 4); o["rough"] = float(np.sqrt((A[(fr > 20) & (fr < 70)] ** 2).mean()))
        out.append(o)
    return out


def zs(A):
    for g in {(o["who"], o["act"]) for o in A}:
        G = [o for o in A if (o["who"], o["act"]) == g]
        for k in K:
            v = np.array([o[k] for o in G], float); v = np.log(v + .1) if k != "clear" else v; m, s = np.nanmedian(v), np.nanstd(v) + 1e-6
            for o, q in zip(G, v): o["z_" + k] = float((q - m) / s) if len(G) > 40 else np.nan
    return A


if __name__ == "__main__":
    with Pool(3) as p: A = zs(sum(p.map(act, range(3)), []))
    from play_sheet import table; T = table("dulska")
    for i, l in SENT.items(): (ANGER if l == "anger" else OTHER).append((T[i]["act"], T[i]["t0"], T[i]["t1"]))
    for o in A: o["label"] = next((l for l, S in (("anger", ANGER), ("other", OTHER)) for a, p, q in S if o["act"] == a and p <= o["t0"] < q), "")
    json.dump(A, open(C / "say.json", "w"), ensure_ascii=False, default=float)
    print(len(A), "words\n\nplaces named by the owner        " + " ".join(f"{k:>8s}" for k in K) + "   (z)")
    for a, t0, t1 in ((0, 185.2, 186.7), (0, 260.6, 261.9), (0, 264.1, 264.6)):
        for o in A:
            if o["act"] == a and t0 <= o["t0"] < t1: print(f"{o['t0']:8.2f} {o['w']:22s}  " + " ".join(f"{o['z_' + k]:+8.1f}" for k in K))
    D = lambda S: [[o for o in A if o["act"] == a and p <= o["t0"] < q] for a, p, q in S]; g, h = D(ANGER), D(OTHER); print(f"\nanger: {len(g)} places, {sum(map(len, g))} words; judged as something else: {len(h)} places, {sum(map(len, h))} words")
    for k in K:
        u, v = ([np.nanmean([o["z_" + k] for o in q]) for q in Q if q] for Q in (g, h)); u, v = (np.array([x for x in q if x == x]) for q in (u, v)); auc = np.mean([(a > b) + .5 * (a == b) for a in u for b in v]); r = np.random.default_rng(0); B_ = [np.mean([(a > b) + .5 * (a == b) for a in r.choice(u, len(u)) for b in r.choice(v, len(v))]) for _ in range(500)]
        print(f"   {k:8s} anger {u.mean():+.2f}  else {v.mean():+.2f}  AUC {auc:.2f} [{np.percentile(B_, 2.5):.2f} {np.percentile(B_, 97.5):.2f}]")
