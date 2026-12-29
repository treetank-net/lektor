"""Do the detectors of unclear.py hear in real speech what the owner hears? Usage: x BENCH -> corpora/play/unclear.json (every piece of Dulska) and a table.
Score of a kind = its log-odds against "clean"; shown as the share of the same character's pieces with less of it, % (50 = usual, 100 = the most). The expectations were written down before the first run."""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
from unclear import C, KIND, SR, feats, load, norm, pieces
WANT = [("airy", 1, 2, 368, 370.5, "DULSKA", "on the out-breath"), ("airy", 1, 2, 2332.5, 2336, "MELA", "on the out-breath"), ("airy", 1, 0, 2751.5, 2754.5, "ZBYSZKO", "on the out-breath"), ("airy", 1, 1, 2335, 2337.4, "JULIASIEWICZOWA", "on the out-breath"),
        ("airy", 1, 0, 747, 749.5, "HESIA", "pretended whisper"), ("airy", 1, 0, 570.3, 572.5, "HESIA", "pretended whisper"), ("airy", 0, 0, 1072.8, 1075, "DULSKA", "held-back anger"), ("airy", 0, 0, 2420, 2423.3, "DULSKA", "irritation"), ("airy", 0, 2, 1809, 1811.5, "TADRACHOWA", "no more air than the rest"),
        ("tremble", 1, 0, 260.6, 262.6, "DULSKA", "trembling 'za'"), ("tremble", 1, 0, 264.1, 265.5, "DULSKA", "trembling 'a to'"), ("tremble", 1, 0, 1760.6, 1762.2, "DULSKA", "trembling 'skandalu'"), ("tremble", 0, 0, 1915.8, 1918, "DULSKA", "the other 'skandalu'"),
        ("muffled", 1, 0, 186.1, 187.1, "DULSKA", "2nd 'jak palisz' strained"), ("muffled", 0, 0, 185.2, 186.15, "DULSKA", "1st 'jak palisz'"), ("muffled", 1, 0, 1034.9, 1037.5, "DULSKA", "almost through the teeth"),
        ("swallowed", 1, 0, 1754.5, 1756, "DULSKA", "'pubwlika'"), ("swallowed", 0, 0, 1833.2, 1834.6, "DULSKA", "the other 'publika', all syllables"), ("swallowed", 1, 1, 2065.8, 2067.6, "DULSKA", "'chcsz'"), ("swallowed", 0, 1, 2136.7, 2138.5, "DULSKA", "the other 'chcesz'")]


def f(x): return feats(x)


if __name__ == "__main__":
    m = pickle.load(open(C / "unclear.pkl", "rb")); W = [load("dulska", a) for a in range(3)]; G = pieces("dulska"); cut = lambda a, p, q: W[a][int(p * SR):int(q * SR)]
    with Pool(8) as p: R = p.map(f, [cut(g[0], g[1], g[2]) for g in G] + [cut(w[2], w[3], w[4]) for w in WANT], chunksize=8)
    score = lambda who, v: (lambda d: d - d[0])(m["model"].decision_function(norm("dulska", who, v, m["med"])[None])[0]); Q = [score(g[3], v) for g, v in zip(G, R)]
    json.dump([dict(act=g[0], t0=g[1], t1=g[2], who=g[3], text=g[5], **{k: float(s) for k, s in zip(KIND[1:], q[1:])}) for g, q in zip(G, Q)], open(C / "unclear.json", "w"), ensure_ascii=False)
    print(len(G), "pieces\n" + f"{'expected':16s}{'place':36s}" + "".join(f"{k[:8]:>9s}" for k in KIND[1:]))
    for w, v in zip(WANT, R[len(G):]):
        own = np.array([q for g, q in zip(G, Q) if g[3] == w[5]]); s = 100 * (own < score(w[5], v)).mean(0); print(f"{w[0] + (' yes' if w[1] else ' no'):16s}{w[6]:36s}" + "".join(f"{x:8.0f}{'*' if k == w[0] else ' '}" for k, x in zip(KIND[1:], s[1:])))
