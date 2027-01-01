"""Does the hand-made score, written from the text, find what the actors do? Rules fixed before measuring. Usage: score_check.py x BENCH K N, then x BENCH show N
Actor's stress of a word = highest point of the melody above the blue line inside the word (+-0.03 s). Lines of 3 words or more.
1 (main). My main word is among the actor's two highest words. Against: chance (2 / words of the line), and the dumb rule "last content word". Share, higher = better.
2. My strength 1-3 against the actor's distance from the line, rank correlation, 0 = none. 3. My end (rise/fall) against the last 0.15 s of the melody."""
import pickle, re, sys
import numpy as np
import voice_tools
from scene_full import POOLT, SR, T, VOC, rd
from score_hand import S
from waves import B, MED, spans, wave
TX = {6: "Well, if it really bugged you, Johnny, you wouldn't do it.", 28: "I think you complain just to hear yourself talk.", 7: "You think I wanna blow Sunday on a scene like this?"}
SMALL = set("a an the to of on in at by for from and or but so if it its it's i you he she we they me us him my your his them there's we're they're i'm is are was were be been do does did have had has ve that this these those here there not no now just all until after when with over well yeah oh out up down back away around one what which how".split())
def find(W, x):
    w, _, n = x.partition("#"); k = [j for j, v in enumerate(W) if v[0] == w] or [j for j, v in enumerate(W) if v[0].split("'")[0] == w]; assert k, (x, [v[0] for v in W]); return k[int(n or 0)]


if __name__ == "__main__":
    if sys.argv[3] != "show":
        import torch; torch.set_num_threads(1); R = {}
        for t in T[int(sys.argv[3])::int(sys.argv[4])]:
            i = int(t[0])
            if i not in S: continue
            raw = t[4] or TX[i]; en = " ".join(re.sub(r"[^a-z' ]", " ", raw.lower()).split())
            try:
                A = voice_tools.Sound(rd(VOC, t[2], t[3]), SR); wl = spans(A, en, f"sc{i}"); q = wave(A, MED[t[1], 0], *wl, raw=raw); g, c, gap, b = q[0], q[1], q[2], q[4]; W = []
                for w, p, e in wl[0]:
                    k = (g >= p - .03) & (g <= e + .03) & (gap < .05); W.append((w, float((c - b)[k].max()) if k.any() else -99., float(p), float(e)))
                k = np.where(gap < .05)[0]; l = k[g[k] > g[k][-1] - .15]
                R[i] = W, q[5], float(np.polyfit(g[l], c[l], 1)[0] * .15) if len(l) > 5 else np.nan
            except Exception as ex: print(i, repr(ex)[:80])
        pickle.dump(R, open(B / f"learn/score_check-{sys.argv[3]}.pkl", "wb")); sys.exit()
    from scipy.stats import spearmanr
    R = {}; [R.update(pickle.load(open(B / f"learn/score_check-{k}.pkl", "rb"))) for k in range(int(sys.argv[4]))]
    H, L, C, ANY = [], [], [], []
    for i in sorted(R):
        W, off, end = R[i]
        if len(W) < 3: continue
        top = list(np.argsort([-v[1] for v in W])[:2]); m = [find(W, x) for x in S[i][2].split()]; last = max([j for j, v in enumerate(W) if v[0] not in SMALL] or [len(W) - 1])
        H.append(m[0] in top); L.append(last in top); C.append(2 / len(W)); ANY.append(len(set(m) & set(top)))
        print(f"{i:3d} me: {S[i][2]:28s} actor: {W[top[0]][0]} {W[top[0]][1]:.0f}, {W[top[1]][0]} {W[top[1]][1]:.0f}   {'HIT' if H[-1] else ''}")
    H, L, C = map(np.array, (H, L, C)); rng = np.random.default_rng(0); n = len(H); ix = rng.integers(0, n, (4000, n)); ci = lambda x: "[%.2f %.2f]" % tuple(np.percentile(x[ix].mean(1), [2.5, 97.5]))
    print(f"\n1. lines {n}: my main word {H.mean():.2f} {ci(H)} | last content word {L.mean():.2f} {ci(L)} | chance {C.mean():.2f}; me - last word {ci(H * 1. - L)}; me - chance {ci(H - C)}")
    k = sorted(R); r = spearmanr([S[i][3] for i in k], [R[i][1] for i in k]); print(f"2. strength against distance, {len(k)} lines: rho {r[0]:.2f}, p {r[1]:.3f}; median distance for 1/2/3:", [round(float(np.median([R[i][1] for i in k if S[i][3] == v])), 1) for v in (1, 2, 3)])
    e = [(S[i][5], R[i][2]) for i in k if np.isfinite(R[i][2])]; print("3. end: called rise", [round(v, 1) for a, v in e if a == "rise"], "| called fall, share really falling", round(float(np.mean([v < 0 for a, v in e if a == "fall"])), 2), "of", sum(a == "fall" for a, _ in e))
