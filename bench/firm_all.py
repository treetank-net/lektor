"""Does the firm / angry pattern of one character carry over to the others? Usage: x BENCH
Pattern = mean of Zbyszko's seven pieces the owner called firm or angry, minus his usual (layers 6-8 of the ready emotion model, every character in units of their own usual and spread). Exam: the places judged earlier for the OTHER characters (angry or not), never used for the pattern; a place counts as the mean of its pieces.
Also Dulska's own pattern (her angry places, each left out in turn with everything within 60 s). AUC .5 = chance, higher = better."""
import json
import numpy as np
from anger_far import own
from play_deep import auc
from play_openers import C
O = C.parent.parent / "out"; FIRM = ("doprowadzaj mnie do pasji", "wtrącaj ty się", "niczego nie żałuję", "Jeżeli o Hance to nie ma", "Prawdę mówi Ja to czuję", "Idę się przespać przed", "Zresztą nie becz")


def space():
    du = np.load(O / "heard_dulska.npz"); PL = json.load(open(C / "places.json")); n = len(PL); U = json.load(open(C / "unclear.json")); who = du["who"][n:]
    return np.concatenate([own(du["h"][n:, l].astype(np.float32), who).astype(float) for l in (6, 7, 8)], 1), who, U, PL


if __name__ == "__main__":
    H, who, U, PL = space(); ex = [next(j for j, u in enumerate(U) if t in u["text"] and u["who"] == "ZBYSZKO") for t in FIRM]; pat = H[ex].mean(0); s = H @ pat; dur = np.array([u["t1"] - u["t0"] for u in U]); g = np.random.default_rng(0)
    P = []
    for a, p, q, y in PL:
        G = [j for j, u in enumerate(U) if u["act"] == a and min(u["t1"], q) - max(u["t0"], p) > .5]
        if G: k = max(set(who[G]), key=lambda c: sum(min(U[j]['t1'], q) - max(U[j]['t0'], p) for j in G if who[j] == c)); P.append((a, p, q, y, k, [j for j in G if who[j] == k]))
    y = np.array([p[3] for p in P]); k = np.array([p[4] for p in P]); r = np.array([s[p[5]].mean() for p in P]); d = np.array([dur[p[5]].mean() for p in P])
    def show(name, v, z):
        I, K = np.flatnonzero(z == 1), np.flatnonzero(z == 0); b = [auc(v[i], z[i]) for i in (np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000))]; print(f"{name}: AUC {auc(v, z):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}] ({len(I)} angry / {len(K)})")
    m = k != "ZBYSZKO"; D = k == "DULSKA"; show("Zbyszko's pattern, all other characters", r[m], y[m]); show("Zbyszko's pattern, Dulska only", r[D], y[D]); show("  short pieces alone, Dulska", -d[D], y[D])
    c = []
    for i in np.flatnonzero(D):
        far = [q for j, q in enumerate(P) if D[j] and (q[0] != P[i][0] or abs(q[1] - P[i][1]) > 60)]; A, N = ([H[q[5]].mean(0) for q in far if q[3] == v] for v in (1, 0)); c.append(H[P[i][5]].mean(0) @ (np.mean(A, 0) - np.mean(N, 0)))
    show("Dulska's own pattern, place left out", np.array(c), y[D])
    print("\nlikeness to Zbyszko's pattern against length: %.2f" % np.corrcoef(s, dur)[0, 1])
    for i in np.argsort(-r): print(f"  {r[i]:+.3f} {'ANGER' if y[i] else '     '} {k[i][:9]:10s}{' '.join(U[j]['text'] for j in P[i][5])[:60]}")
    for w in ("DULSKA", "MELA", "HESIA", "JULIASIEWICZOWA", "TADRACHOWA", "HANKA"):
        J = [j for j in np.flatnonzero(who == w) if 1.4 <= dur[j] <= 2.6 and len(U[j]["text"].split()) >= 3]; o = sorted(J, key=lambda j: -s[j]); print(w, "| most:", " / ".join(U[j]["text"][:40] for j in o[:4]), "| least:", " / ".join(U[j]["text"][:40] for j in o[-3:]))
