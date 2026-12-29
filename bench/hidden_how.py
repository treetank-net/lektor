"""In what does Juliasiewiczowa's hidden anger differ from her other speech? Usage: x BENCH
Her sentences (4+ syllables) in the six stretches the owner called hidden anger (listen/klotnia without no. 6) against her sentences outside the quarrel. Every measure with the sentence length regressed out; number = mean shift in ranks (spread 1), so one odd sentence cannot make the result: in plain units "Ja wolę tego nie słyszeć" alone (-10.9) made the clean tone look different.
Control: the same shift for every run of as many of her neighbouring sentences of one act elsewhere. p = share of runs shifted as far, either way. "any" = share of runs whose largest shift, over all measures, is as large as here (many measures were tried)."""
import numpy as np
from play_air import air
T = [(1895, 1902), (1924, 1931), (1979, 1987), (2005, 2020), (2081, 2091), (2349, 2358)]
M = {"height": lambda a: a["h"], "range": lambda a: a["top"] - a["low"], "word heights spread": lambda a: np.nanstd([w[1] for w in a["words"]]), "fall start to end": lambda a: a["start"] - a["stop"], "tempo": lambda a: a["tempo"], "pauses inside": lambda a: a["pau"], "pause before": lambda a: min(a["before"], 2), "loudness": lambda a: a["loud"],
     "longest stressed vowel": lambda a: max(w[2] for w in a["words"]), "vowel evenness": lambda a: np.std([w[2] for w in a["words"]]), "hiss": lambda a: a["hiss"], "softness (tilt)": lambda a: a["tilt"], "clean tone (hnr)": lambda a: a["hnr"]}

if __name__ == "__main__":
    A = sorted((a for a in air() if a["who"] == "JULIASIEWICZOWA" and a["n"] >= 4 and a["m"] >= 3), key=lambda a: (a["act"], a["t0"])); act = np.array([a["act"] for a in A]); t = np.array([a["t0"] for a in A]); X = np.array([[f(a) for f in M.values()] for a in A], float); n = np.log([a["n"] for a in A]); X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    B = np.c_[np.ones(len(A)), n, n ** 2]; X = X - B @ np.linalg.lstsq(B, X, rcond=None)[0]; q = (act == 1) & (t > 1890) & (t < 2365); e = np.any([(act == 1) & (t >= a - .5) & (t < b) for a, b in T], 0); X = (X - X[~q].mean(0)) / X[~q].std(0); X = np.array([[np.mean(x < v) for v in x] for x in X.T]).T; X = (X - .5) / .289; N = e.sum(); d = X[e].mean(0)
    R = [np.arange(i, i + N) for i in range(len(A) - N) if len(set(act[i:i + N])) == 1 and not q[i:i + N].any()]; c = np.array([X[r].mean(0) for r in R]); print(len(A), "sentences of hers,", N, "in hidden anger;", len(R), "overlapping control runs")
    for k in np.argsort(-abs(d)): print(f"  {list(M)[k]:24s}{d[k]:+.2f}   p {np.mean(abs(c[:, k]) >= abs(d[k])):.2f}   same sign in {np.sum(np.sign(X[e][:, k]) == np.sign(d[k]))} of {N}")
    print(f"any: {np.mean(abs(c / c.std(0)).max(1) >= abs(d / c.std(0)).max()):.2f}")
    for i in np.flatnonzero(e): print(f"  {t[i]:.0f}", " ".join(w[0] for w in A[i]["words"])[:55], "|", " ".join(f"{list(M)[k][:9]} {X[i, k]:+.1f}" for k in np.argsort(-abs(d))[:4]))
