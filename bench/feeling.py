"""Any feeling at all against neutral, learned on English-speaking actors (CREMA-D, five emotions against neutral), instead of anger alone. Usage: x BENCH
Checked on Polish actors (nEMO), then on the owner's words about the eight pieces of listen/drabinka: pairs in which they said which one carries more feeling.
Every voice against its own usual. AUC .5 = chance, higher = better."""
import json
import numpy as np
from anger_far import fit, own
from firm_all import C, O, space
from play_deep import auc
LAD = [(1, 2310), (2, 1143), (0, 3019), (0, 3116), (1, 1717), (1, 605), (0, 2971), (0, 2394)]
MORE = [(6, 3), (8, 2), (8, 4), (8, 5)] + [(a, b) for a in (2, 3, 5, 6) for b in (4, 7)] + [(8, 7)]

if __name__ == "__main__":
    H, who, U, PL = space(); n = len(PL); cr, ne, du = (np.load(O / f"heard_{k}.npz") for k in ("crema", "nemo", "dulska")); f = np.array([int(w) % 5 for w in cr["who"]]); J = np.flatnonzero(who == "DULSKA"); lad = [min((j for j in J if U[j]["act"] == a), key=lambda j: abs(U[j]["t0"] - t)) for a, t in LAD]; pc = lambda s: np.array([100 * np.mean(s[J] < s[j]) for j in lad]); best = {}
    for name, yc, yn in (("any feeling", cr["emo"] != "NEU", ne["emo"] != "neutral"), ("anger", cr["emo"] == "ANG", ne["emo"] == "anger")):
        yc, yn = yc.astype(int), yn.astype(int); R = []
        for l in range(4, 13):
            X = own(cr["h"][:, l].astype(np.float32), cr["who"]).astype(float); a = np.mean([auc((X[f == k] - q[1]) @ q[0], yc[f == k]) for k in range(5) for q in [fit(X[f != k], yc[f != k])]]); w, m = fit(X, yc); R.append((a, l, auc((own(ne["h"][:, l].astype(np.float32), ne["who"]) - m) @ w, yn), (own(du["h"][n:, l].astype(np.float32), who) - m) @ w))
        a, l, b, s = max(R, key=lambda r: r[0]); best[name] = s; dur = np.array([u["t1"] - u["t0"] for u in U]); p = pc(s); print(f"{name}: layer {l} (best on CREMA), actors left out {a:.2f}, Polish actors {b:.2f}; ladder 1-8 percentile {p.round().astype(int).tolist()}; owner's pairs kept {sum(p[i - 1] > p[j - 1] for i, j in MORE)} of {len(MORE)}; against length {np.corrcoef(s[J], dur[J])[0, 1]:.2f}")
    print("Dulska's own anger pattern kept", sum(j > i for i, j in MORE), "of", len(MORE), "(its order was 1 to 8)")
    json.dump(best["any feeling"].tolist(), open(C / "feeling.json", "w"))
