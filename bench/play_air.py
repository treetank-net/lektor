"""Breath in the vowels only, so that s and sz do not count. Usage: x BENCH -> prints per character, and for the places the owner judged.
Vowel = 60 ms around the letter's time where the voice has a pitch. hiss (4-7.5 kHz against below 4, dB, higher = more air), tilt (higher = softer), hnr (lower = more air or rougher). First number raw, in brackets the share of the same character's sentences (6+ vowels) with less, %."""
import numpy as np
from play_openers import C, F, VOW
from play_sheet import table
K = ["hiss", "tilt", "hnr"]
SAID = [("whisper", 0, 748), ("whisper", 0, 571), ("breath", 2, 368), ("breath", 2, 2334), ("breath", 0, 2752), ("breath, anger?", 1, 2336), ("anger", 0, 264.4), ("anger", 0, 187), ("anger", 0, 2420), ("anger", 0, 1073), ("low voice", 2, 1807), ("low, contrite", 2, 1623)]


def air(play="dulska"):
    import json
    V = [np.load(C / f"{f}.voice.npz") for f in F[play]]; V = [{k: v[k] for k in K} for v in V]; H = [np.load(C / f"{f}.melody.npz")["hz"] for f in F[play]]; from play_openers import words; X, _ = words(play); X.sort(key=lambda w: (w["act"], w["t0"])); T = table(play); out = []; t = np.array([w["act"] * 1e5 + w["t0"] for w in X])
    for a in T:
        g = X[np.searchsorted(t, a["act"] * 1e5 + a["t0"] - .02):np.searchsorted(t, a["act"] * 1e5 + a["t1"] - .02)]; f = []
        for w in g:
            s = [c for c in w["w"].lower() if c.isalpha()]
            for c, q in zip(s, w["let"]):
                if c in VOW: f += [i for i in range(int(q * 100) - 1, int(q * 100) + 6) if i < len(H[a["act"]]) and H[a["act"]][i] > 0]
        a = dict(a, m=len(f) // 5); a.update({k: float(np.median(V[a["act"]][k][f])) if f else np.nan for k in K}); out.append(a)
    return out


if __name__ == "__main__":
    A = [a for a in air() if a["m"] >= 4]; W = {w: [a for a in A if a["who"] == w] for w in {a["who"] for a in A}}
    for w, G in sorted(W.items(), key=lambda q: -np.median([a["hiss"] for a in q[1]])):
        if len(G) > 30: print(f"{w:18s}{len(G):4d}  " + "  ".join(f"{k} {np.median([a[k] for a in G]):6.1f}" for k in K))
    for l, ac, t in SAID:
        a = min((a for a in A if a["act"] == ac), key=lambda a: abs((a["t0"] + a["t1"]) / 2 - t - .8)); G = W[a["who"]]
        print(f"{l:15s}{a['who'][:8]:9s}{' '.join(w[0] for w in a['words'])[:30]:31s}" + "  ".join(f"{k} {a[k]:6.1f} ({100 * np.mean([b[k] < a[k] for b in G]):3.0f})" for k in K))
