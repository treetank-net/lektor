"""Anger learned from English-speaking actors only (CREMA-D), tried on Polish. Usage: x BENCH -> table; reads out/heard_{crema,nemo,dulska}.npz (voices_hear.py).
Every voice against its own usual (CREMA and nEMO: the speaker's mean and spread; Dulska: the character's). Anger against ALL the other emotions and neutral together. The layer is chosen on CREMA actors left out, never on Dulska.
Then the same with the owner's judged places added (each left out in turn with everything within 60 s)."""
import json
import numpy as np
from play_deep import auc
from play_openers import C
O = C.parent.parent / "out"; unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def own(X, who): Z = np.zeros_like(X); [Z.__setitem__(who == w, (X[who == w] - X[who == w].mean(0)) / (X[who == w].std(0) + 1e-6)) for w in set(who)]; return unit(Z)
def fit(X, y, w=None, lam=.3): w = np.where(y == 1, .5 / (y == 1).mean(), .5 / (y == 0).mean()) * (1 if w is None else w); t = 2. * y - 1; m = (w[:, None] * X).sum(0) / w.sum(); A = X - m; return np.linalg.solve((A * w[:, None]).T @ A + lam * w.sum() / X.shape[1] * np.eye(X.shape[1]), (A * w[:, None]).T @ t), m


if __name__ == "__main__":
    cr, ne, du = (np.load(O / f"heard_{k}.npz") for k in ("crema", "nemo", "dulska")); yc = (cr["emo"] == "ANG").astype(int); yn = (ne["emo"] == "anger").astype(int); PL = json.load(open(C / "places.json")); n = len(PL); yd = np.array([p[3] for p in PL]); U = json.load(open(C / "unclear.json")); who = du["who"][n:]
    char = np.array([max(U, key=lambda u: (u["act"] == a) * (min(u["t1"], q) - max(u["t0"], p)) - 1e6 * (u["act"] != a))["who"] for a, p, q, _ in PL]); act = np.array([hash(w) % 5 for w in map(int, cr["who"])]); print(len(yc), "CREMA clips,", yc.sum(), "angry;", len(yn), "nEMO,", yn.sum(), "angry;", n, "places in Dulska,", yd.sum(), "angry"); best = (0, 0); R = {}
    for l in range(cr["h"].shape[1]):
        X = own(cr["h"][:, l].astype(np.float32), cr["who"]).astype(float); D = du["h"][:, l].astype(np.float32); m = {w: (D[n:][who == w].mean(0), D[n:][who == w].std(0) + 1e-6) for w in set(who)}; Z = unit(np.array([(D[i] - m[char[i]][0]) / m[char[i]][1] for i in range(n)])).astype(float)
        a = np.mean([auc((X[act == f] - q[1]) @ q[0], yc[act == f]) for f in range(5) for q in [fit(X[act != f], yc[act != f])]])
        w, m0 = fit(X, yc); N = own(ne["h"][:, l].astype(np.float32), ne["who"]).astype(float); R[l] = (a, auc((N - m0) @ w, yn), (Z - m0) @ w, Z, X); print(f"layer {l:2d}: CREMA, actors left out {a:.2f}   nEMO (check) {R[l][1]:.2f}   Dulska {auc(R[l][2], yd):.2f}"); best = max(best, (a, l))
    l = best[1]; r = R[l][2]; g = np.random.default_rng(0); I, K = np.flatnonzero(yd == 1), np.flatnonzero(yd == 0); b = [auc(r[i], yd[i]) for i in (np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000))]; print(f"\nlayer {l}, best on CREMA: Dulska AUC {auc(r, yd):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}]")
    for i in np.argsort(-r): a, p, q, y = PL[i]; t = " ".join(u["text"] for u in U if u["act"] == a and u["t0"] < q and u["t1"] > p)[:60]; print(f"  {r[i]:+.2f} {'ANGER' if y else '     '} act {int(a) + 1} {p:6.0f} {char[i][:7]:8s}{t}")
