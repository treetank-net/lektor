"""Swallowed vowels, measured vowel by vowel against what THIS vowel between THESE neighbours usually is in the same character. (unclear.py did not know the text and took a plain "y" for a swallowed vowel: 0 of 4 right.) Usage: x BENCH -> corpora/play/vowels.json; prints the places the owner judged.
len = how long the sound stays within 6 dB of the vowel's loudest point, ms; peak = how far the vowel stands out over the quietest points next to it, dB; far = distance of its spectrum from the character's usual one of that vowel, dB.
Each minus a ridge regression on vowel, kinds of both neighbours, stress place, word length, end of phrase and tempo; divided by the spread. swallow = (-len - peak + far) / 3 of the residuals; a word gets its most swallowed vowel. Shown: share of the character's words of the same number of vowels with less, %."""
import json
from multiprocessing import Pool
import numpy as np
from play_openers import C, VOW, words
from unclear import SR, load
KINDS = {**{c: "stop" for c in "pbtdkg"}, **{c: "hiss" for c in "szcśźćżfwh"}, **{c: "soft" for c in "lłrjmnń"}, **{c: "vow" for c in VOW}}
JUDGED = [(1, 0, 1755.0, "publika", "'pubwlika'"), (0, 0, 1833.3, "publika", "all syllables clear"), (1, 1, 2065.9, "chcesz", "'chcsz'"), (0, 1, 2137.2, "chcesz", "not very"), (0, 1, 2336.9, "zanadto", "not unclear"), (0, 0, 2474.3, "zanadto", "not unclear")]
MISS = [(1, 79.8, 81.4), (2, 1739.8, 1741.4), (2, 643.9, 645.4), (2, 1021.6, 1023.1), (0, 1055.1, 1056.7), (1, 1345.1, 1346.8)]


def act(a):
    x = load("dulska", a); X, _ = words("dulska"); X = [w for w in X if w["act"] == a and w["sc"] >= .3]; edges = np.geomspace(150, 6000, 19); fr = np.fft.rfftfreq(512, 1 / SR); hw = np.hanning(400); out = []
    for wi, w in enumerate(X):
        s = [c for c in w["w"].lower() if c.isalpha()][:len(w["let"])]; V = [i for i, c in enumerate(s) if c in VOW and not (c == "i" and i + 1 < len(s) and s[i + 1] in VOW)]; t0 = w["let"][0] - .08; t1 = w["let"][-1] + .16; i0 = int(t0 * SR)
        if not V or i0 < 0: continue
        y = x[i0:int(t1 * SR) + 400]; k = np.arange(0, len(y) - 400, 80); P = np.abs(np.fft.rfft(y[k[:, None] + np.arange(400)] * hw, 512)) ** 2; E = 10 * np.log10(P[:, (fr > 200) & (fr < 3500)].sum(1) + 1e-7); T = t0 + (k + 200) / SR
        for n, i in enumerate(V):
            c = w["let"][i]; lo = w["let"][i - 1] if i else c - .07; hi = w["let"][i + 1] if i + 1 < len(s) else c + .12; q = np.flatnonzero((T >= max(lo, c - .05)) & (T <= min(hi + .01, c + .1)))
            if len(q) < 3: continue
            p = q[E[q].argmax()]; l, r = p, p
            while l > 0 and E[l - 1] > E[p] - 6 and T[l - 1] > lo - .02: l -= 1
            while r < len(E) - 1 and E[r + 1] > E[p] - 6 and T[r + 1] < hi + .06: r += 1
            dl = E[max(0, p - 24):p + 1].min(); dr = E[p:p + 25].min(); z = P[max(0, p - 1):p + 2].mean(0); b = np.array([10 * np.log10(z[(fr >= u) & (fr < v)].sum() + 1e-7) for u, v in zip(edges, edges[1:])])
            out.append(dict(act=a, wi=wi, w=w["w"], who=w["who"], t0=w["t0"], t1=w["t1"], c=s[i], t=c, L=KINDS.get(s[i - 1], "soft") if i else "edge", R=KINDS.get(s[i + 1], "soft") if i + 1 < len(s) else "edge", pos=len(V) - n, nv=len(V), last=bool(w["last"] or w["mark"]), tempo=len(s) / max(.1, w["let"][-1] - w["let"][0] + .06), len=(r - l + 1) * 5, peak=float(min(12, E[p] - dl) + min(12, E[p] - dr)), b=b - b.mean()))
    return out


def resid(A):
    for w in {o["who"] for o in A}:
        G = [o for o in A if o["who"] == w]
        if len(G) < 300: continue
        m = {c: np.median([o["b"] for o in G if o["c"] == c], 0) for c in {o["c"] for o in G}}
        for o in G: o["far"] = float(np.sqrt(((o["b"] - m[o["c"]]) ** 2).mean()))
        cat = [(k, v) for k in ("c", "L", "R", "last") for v in sorted({o[k] for o in G})] + [("pos", v) for v in (1, 2, 3)] + [("nv", v) for v in (1, 2, 3, 4)]
        X = np.array([[1, np.log(o["tempo"])] + [o[k] == v for k, v in cat] + [o["c"] == c and o["R"] == r for c in m for r in ("stop", "hiss", "soft", "vow", "edge")] for o in G], float)
        for k in ("len", "peak", "far"):
            y = np.array([o[k] for o in G], float); y = np.log(y + 5) if k != "peak" else y; e = y - X @ np.linalg.solve(X.T @ X + 3 * np.eye(X.shape[1]), X.T @ y); e /= e.std()
            for o, v in zip(G, e): o["z_" + k] = float(np.clip(v, -4, 4))
        for o in G: o["swallow"] = (-o["z_len"] - o["z_peak"] + o["z_far"]) / 3
    return [o for o in A if "swallow" in o]


if __name__ == "__main__":
    with Pool(3) as p: A = resid(sum(p.map(act, range(3)), []))
    W = {}
    for o in A: W.setdefault((o["act"], o["wi"]), []).append(o)
    W = [dict(max(v, key=lambda o: o["swallow"]), all=[(o["c"], round(o["swallow"], 1)) for o in v]) for v in W.values()]
    for o in W: o["pct"] = 100 * np.mean([q["swallow"] < o["swallow"] for q in W if q["who"] == o["who"] and min(3, q["nv"]) == min(3, o["nv"])]); o.pop("b")
    json.dump(W, open(C / "vowels.json", "w"), ensure_ascii=False, default=float); print(len(A), "vowels", len(W), "words")
    show = lambda o: f"{o['w']:14s}{o['pct']:4.0f}  worst {o['c']}: len {o['z_len']:+.1f} peak {o['z_peak']:+.1f} far {o['z_far']:+.1f}   {o['all']}"
    for y, a, t, w, why in JUDGED: o = min((o for o in W if o["act"] == a and o["w"].lower().strip(".,!?") == w), key=lambda o: abs(o["t0"] - t)); print("SWALLOWED" if y else "clear    ", show(o), "|", why)
    print("\nthe six pieces the owner heard as not swallowed (highest word):")
    for a, p, q in MISS: G = [o for o in W if o["act"] == a and p <= o["t0"] < q]; print("  " + " ".join(f"{o['w']} {o['pct']:.0f}" for o in G))
