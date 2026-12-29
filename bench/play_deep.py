"""Does a big speech model tell the owner's angry places from the others? Usage: x BENCH [dulska]; reads embed_dulska.*.npz (play_embed.py) and play_say.py's judged places.
Each letter's 1024 numbers minus what THIS letter usually is in THIS character (only characters with 20+ of it), so the text and the voice are taken away and small deviations stay; averaged over a place.
Test: each place is judged by a model which has seen neither it nor anything judged within 60 s of it. AUC .5 = chance. Shuffled = the same with labels mixed at random, 200 times: how good a result luck alone gives."""
import json, sys
import numpy as np
from play_openers import C
from play_say import ANGER, OTHER, SENT
LAY = [6, 10, 14, 18]; MORE_A = [(2, 1674.6, 1675.5), (0, 1072.8, 1075)]; MORE_O = [(1, 79.8, 81.5), (2, 1739.8, 1741.5), (2, 643.9, 645.5), (1, 1345.1, 1346.9), (0, 747, 749.5), (0, 570.3, 572.5), (2, 368, 370.5), (2, 2332.5, 2336), (0, 2751.5, 2754.5), (2, 1807, 1811.5), (2, 1623, 1625)]


def places():
    from play_sheet import table; T = table("dulska"); A, O = ANGER + MORE_A, OTHER + MORE_O
    for i, l in SENT.items(): (A if l == "anger" else O).append((T[i]["act"], T[i]["t0"], T[i]["t1"]))
    return A, O


def letters():
    Z = [np.load(C / f"embed_dulska.{i}.npz") for i in range(3) if (C / f"embed_dulska.{i}.npz").exists()]; g = lambda k: np.concatenate([z[k] for z in Z]); return g("e"), g("k"), g("c"), g("i"), g("who")


def clean(e, c, who):
    r = np.full(e.shape, np.nan, np.float32); key = np.char.add(np.char.add(who, "|"), c)
    for k in np.unique(key): q = np.flatnonzero(key == k); r[q] = e[q] - e[q].mean(0) if len(q) >= 20 else np.nan
    return r


def auc(s, y): u, v = s[y == 1], s[y == 0]; return np.mean((u[:, None] > v) + .5 * (u[:, None] == v))


def loo(X, y, near, lam):
    """Ridge on the kernel, class-balanced, each place left out together with its neighbours in time."""
    K = X @ X.T; s = np.zeros(len(y))
    for i in range(len(y)):
        t = np.flatnonzero(~near[i]); yt = np.where(y[t] == 1, 1 / max(1, (y[t] == 1).sum()), -1 / max(1, (y[t] == 0).sum())); s[i] = K[i, t] @ np.linalg.solve(K[np.ix_(t, t)] + lam * np.trace(K) / len(y) * np.eye(len(t)), yt)
    return s


if __name__ == "__main__":
    e, k, c, _, who = letters(); A, O = places(); S = A + O; y = np.r_[np.ones(len(A)), np.zeros(len(O))]; near = np.array([[a[0] == b[0] and a[1] - 60 < b[2] and b[1] - 60 < a[2] for b in S] for a in S]); print(len(A), "angry places,", len(O), "others,", len(e), "letters")
    for j, l in enumerate(LAY):
        r = clean(e[:, j].astype(np.float32), c, who); r /= np.nanstd(r, 0) + 1e-6; X = np.array([np.nanmean(r[(k[:, 0] == a) & (k[:, 1] >= p - .05) & (k[:, 1] < q)], 0) for a, p, q in S]); X = np.nan_to_num(X); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6; g = np.random.default_rng(0); a = auc(loo(X, y, near, 1), y); N = []
        for _ in range(200): z = g.permutation(y); N.append(auc(loo(X, z, near, 1), z))
        s = loo(X, y, near, 1); print(f"layer {l:2d}: AUC {a:.2f}   shuffled {np.mean(N):.2f}, best 5 % above {np.percentile(N, 95):.2f}, p {np.mean(np.array(N) >= a):.3f}")
