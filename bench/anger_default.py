"""Is a character angry by default, and does comparing it only with itself hide that? (The owner, 2026-12-29: the men were probably meant to sound angry by default.) Usage: x BENCH
Same detector as anger_find.py, two references: the character's own usual / the reader's usual over all characters (probably one reader plays all). Prints every character's middle score against the reader, the eight pieces of listen/gniew_model both ways, and the judged places both ways. Higher = angrier."""
import json
import numpy as np
from anger_far import fit, own, unit
from play_deep import auc
from play_openers import C, words
O = C.parent.parent / "out"
PAGE = [("szczyt mądrości", 1), ("doprowadzaj mnie do pasji", 1), ("była jak szklanka", 1), ("sam mi to godnie", 1), ("taką bezbożność", 0), ("takie rzadkie", 0), ("wtrącaj ty się", 1), ("niczego nie żałuję", 1)]

if __name__ == "__main__":
    cr, du = np.load(O / "heard_crema.npz"), np.load(O / "heard_dulska.npz"); PL = json.load(open(C / "places.json")); n = len(PL); U = json.load(open(C / "unclear.json")); X, _ = words("dulska"); who = du["who"][n:]; y = np.array([p[3] for p in PL]); g = np.random.default_rng(0)
    char = []
    for a, p, q, _ in PL: s = [x["who"] for x in X if x["act"] == a and p - .3 <= x["t0"] < q]; char.append(max(set(s), key=s.count))
    char = np.array(char); names = [k for k in set(who) if (who == k).sum() >= 15]
    for l in (6, 7, 8):
        D = du["h"][:, l].astype(np.float32); w, m0 = fit(own(cr["h"][:, l].astype(np.float32), cr["who"]).astype(float), (cr["emo"] == "ANG").astype(int)); S = D[n:]; mu = {k: S[who == k].mean(0) for k in set(who)}
        # reader's usual: every main character counts the same, so long parts do not set it
        A = np.mean([mu[k] for k in names], 0); sd = np.sqrt(np.mean([S[who == k].var(0) + (mu[k] - A) ** 2 for k in names], 0)) + 1e-6; sc = lambda V, m, s: (unit(((V - m) / s).astype(float)) - m0) @ w
        rd, rp = sc(S, A, sd), sc(D[:n], A, sd); od = np.zeros(len(S)); op = np.zeros(n)
        for k in set(who): od[who == k] = sc(S[who == k], mu[k], S[who == k].std(0) + 1e-6)
        for i in range(n): k = char[i]; op[i] = sc(D[i:i + 1], mu[k], S[who == k].std(0) + 1e-6)[0]
        print(f"\n== layer {l}")
        if l == 7:
            for k in sorted(names, key=lambda k: -np.median(rd[who == k])): print(f"  {k[:16]:17s}{(who == k).sum():4d} pieces, middle percentile among all {np.median([100 * np.mean(rd < v) for v in rd[who == k]]):3.0f}")
            print("  the page: percentile within the character / among all")
            for t, z in PAGE: j = next(j for j, u in enumerate(U) if t in u["text"]); print(f"  {'ANGER/FIRM' if z else 'ordinary  '} {who[j][:9]:10s}{100 * np.mean(od[who == who[j]] < od[j]):4.0f} /{100 * np.mean(rd < rd[j]):4.0f}  {U[j]['text'][:45]}")
        I, K = np.flatnonzero(y == 1), np.flatnonzero(y == 0); B = [np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000)]
        for name, s in (("against the character", op), ("against the reader", rp)): b = [auc(s[i], y[i]) for i in B]; print(f"  places, {name}: AUC {auc(s, y):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}]")
    for k in sorted(set(char)): print(f"  judged places {k[:14]:15s} angry {(y[char == k]).sum()} / {(char == k).sum()}")
