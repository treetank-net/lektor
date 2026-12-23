"""Owner: deliberate stress on chosen words, pauses and the tempo of chosen words are what marks acting. Same two tests as instability.py.
Each word is compared with what the same word in the same sentence normally gets (mean over all clips), so long or naturally stressed words
do not count as emphasis. Usage: emphasis.py BENCH (needs learn/repr.pkl and learn/instability.pkl)"""
import pickle, sys
from pathlib import Path
import numpy as np
B = Path(sys.argv[1]).expanduser()
R = pickle.loads((B / "learn/repr.pkl").read_bytes())
I = pickle.loads((B / "learn/instability.pkl").read_bytes())
assert [r["file_id"] for r in R] == I["id"]
sen, spk, emo = I["sen"], I["spk"], I["emo"]


def words(r):
    t, ok = r["t"], (r["hz"] > 0) & (r["w"] > .4)
    st = 12 * np.log2(np.maximum(r["hz"], 1)); st = st - np.median(st[ok]); out = []
    for i in range(r["syl"][-1]["w"] + 1):
        S = [s for s in r["syl"] if s["w"] == i]
        if not S:
            return None
        a, b = S[0]["t0"], S[-1]["t1"]; k = (t >= a) & (t <= b)
        q = k & ok
        out.append([np.log(max(b - a, .03)), r["db"][k].max(initial=-40), np.percentile(st[q], 90) if q.sum() >= 3 else np.nan, a, b])
    return np.array(out)


W = [words(r) for r in R]
names = ["one word slowed down or sped up", "one word louder", "one word higher", "ONE WORD STANDS OUT (the three together)", "tempo differs between words", "pauses, total", "longest pause"]
X = np.full((len(R), len(names)), np.nan); top = [None] * len(R)
for s in sorted(set(sen)):
    k = [i for i in np.where(sen == s)[0] if W[i] is not None]
    n = max(set(len(W[i]) for i in k), key=[len(W[i]) for i in k].count)
    k = [i for i in k if len(W[i]) == n]
    Y = np.array([W[i][:, :3] for i in k])
    Y -= np.nanmean(Y, 1, keepdims=True)      # the clip's own level out
    Y -= np.nanmean(Y, 0, keepdims=True)      # the word's usual share out
    Z = np.nan_to_num(Y / np.nanstd(Y, (0, 1), keepdims=True))
    for j, i in enumerate(k):
        c = Z[j].mean(1)
        gap = np.maximum(W[i][1:, 3] - W[i][:-1, 4], 0) if n > 1 else np.zeros(1)
        X[i] = [np.abs(Z[j, :, 0]).max(), Z[j, :, 1].max(), Z[j, :, 2].max(), c.max(), Z[j, :, 0].std(), gap.sum(), gap.max()]
        top[i] = (int(c.argmax()), float(c.max()))
G = X[:, 5].copy()
for p in set(spk):
    X[spk == p] = (X[spk == p] - np.nanmean(X[spk == p], 0)) / np.nanstd(X[spk == p], 0)
X = np.nan_to_num(X)
X = np.c_[X, I["X"][:, 0], I["X"][:, 9]]; names += ["(height)", "(melody instability)"]
ix = {k: i for i, k in enumerate(zip(sen, spk, emo))}
E = [e for e in sorted(set(emo)) if e != "neutral"]
S = sorted(set(sen)); rng = np.random.default_rng(0)
print("1. emotional clip larger than neutral\n" + " " * 44 + "  ".join(f"{e[:9]:>9s}" for e in E))
for j, n in enumerate(names):
    w = []
    for e in E:
        d = np.array([X[i, j] - X[ix[a, b, "neutral"], j] for (a, b, c), i in ix.items() if c == e and (a, b, "neutral") in ix])
        w.append(np.mean((d > 0) + .5 * (d == 0)))
    print(f"{n:44s}" + "  ".join(f"{v:9.2f}" for v in w))
print("clips with any pause between words over 0.05 s:", {e: round(float(np.mean(G[emo == e] > .05)), 2) for e in sorted(set(emo))})
print("\n2. same emotion across speakers")
for n, cols in [(n, [j]) for j, n in enumerate(names)] + [("height + one word stands out", [7, 3]), ("height + instability + one word + tempo", [7, 8, 3, 4])]:
    by = []
    for s in S:
        k = np.where(sen == s)[0]; D = np.abs(X[k][:, None][:, :, cols] - X[k][None][:, :, cols]).sum(2); w = []
        for i in range(len(k)):
            for q in np.where((spk[k] != spk[k[i]]) & (emo[k] == emo[k[i]]))[0]:
                o = D[i, (spk[k] == spk[k[q]]) & (emo[k] != emo[k[i]])]
                w += list((D[i, q] < o) + .5 * (D[i, q] == o))
        by.append(np.mean(w))
    by = np.array(by); b = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]
    print(f"{n:44s} {by.mean():.3f} [{np.percentile(b, 2.5):.3f} {np.percentile(b, 97.5):.3f}]")
same, oth = [], []  # do speakers with one emotion stress the same word more often than with different emotions?
for s in S:
    k = [i for i in np.where(sen == s)[0] if top[i]]
    for x, i in enumerate(k):
        for j in k[x + 1:]:
            if spk[i] != spk[j]:
                (same if emo[i] == emo[j] else oth).append(top[i][0] == top[j][0])
print(f"\nthe same word stands out: same emotion {np.mean(same):.3f} of {len(same)} pairs, different emotions {np.mean(oth):.3f} of {len(oth)}")
