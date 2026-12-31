"""How far can voice_same.py be trusted? Four checks on clips we already have (Ben by five ways, Harry and Tom from the last whole scene, all after Sidon). Usage (venv/od, from bench/): voice_same_check.py BENCH
1 repeat: the same way, other random draws -> how much the number moves by chance | 2 stranger: a line of another man put among Ben's -> is it found (share of pairs told apart, .5 = guessing) | 3 length and height: does the number follow them instead of the voice | 4 order of the ways with a margin (leaving out one line at a time)"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from voice_like import embed, hz
B = Path(sys.argv[1]).expanduser(); O = B / "out/reg"; P = B / "projects/cellar"; f0 = O / "embed.json"; C = json.load(open(f0)) if f0.exists() else {}


def get(f):
    k = str(f)
    if k not in C: x, r = sf.read(f, dtype="float32"); C[k] = dict(v=embed(x, r).tolist(), s=round(len(x) / r, 2), hz=hz(f))
    return np.array(C[k]["v"])


def pairs(V):  # [(line, vector)] -> mean cosine over pairs of different lines
    K = [k for k, _ in V]; E = np.array([v for _, v in V]); M = E @ E.T; o = np.array([[a != b for b in K] for a in K]); return float(M[o].mean())


def jack(V):  # margin: 1.96 x jackknife error over lines
    L = sorted({k for k, _ in V}); a = np.array([pairs([q for q in V if q[0] != l]) for l in L]); n = len(L); return 1.96 * float(np.sqrt((n - 1) / n * ((a - a.mean()) ** 2).sum()))


def mean(E): m = np.mean(E, 0); return m / np.linalg.norm(m)


W = {w: [(f.name[:4], f) for f in sorted((O / "clean").glob(f"*-{w}[01].wav"))] for w in "defhi"}; W["j"] = [(f.name[:4], f) for f in sorted((O / "four/clean").glob("*-j[01].wav"))]
own = {int(l[0]): l[1] for l in json.load(open(P / "lines.json"))}; S = {}
for f in sorted((P / "learn/run/clean").glob("*.wav")): S.setdefault(own[int(f.name[:4])], {}).setdefault(f.name[:4], f)
V = {w: [(k, get(f)) for k, f in q] for w, q in W.items()}; X = {w: [(k, get(f)) for k, f in q.items()] for w, q in S.items()}; f0.write_text(json.dumps(C))
print("1+4 way: all clips +- margin | draw 0, draw 1")
for w, q in V.items(): d = [[(k, v) for (k, v), (_, f) in zip(q, W[w]) if f.stem[-1] == n] for n in "01"]; print(f"  {w.upper()} {pairs(q):.2f} +- {jack(q):.2f} | " + ", ".join(f"{pairs(x):.2f}" for x in d), "|", len({k for k, _ in q}), "lines")
L4 = {k for k, _ in V["j"]}; print("  the lines of J only:", {w.upper(): round(pairs([q for q in v if q[0] in L4]), 2) for w, v in V.items()}); R = np.random.default_rng(0)
for a, b in (("d", "f"), ("d", "e"), ("d", "i"), ("f", "h")):  # paired: the same lines drawn for both
    K = sorted({k for k, _ in V[a]} & {k for k, _ in V[b]}); D = []
    for _ in range(1000): k = set(R.choice(K, len(K))); len(k) > 2 and D.append(pairs([q for q in V[b] if q[0] in k]) - pairs([q for q in V[a] if q[0] in k]))
    print(f"  {b.upper()} above {a.upper()} in {np.mean(np.array(D) > 0):.0%} of drawn sets of lines, by {np.percentile(D, 2.5):+.2f}..{np.percentile(D, 97.5):+.2f}")
print("2 clip against the mean of the other lines: Ben's own | Harry | Tom | told apart")
for w, q in V.items():
    a = [float(v @ mean([u for j, u in q if j != k])) for k, v in q]; m = mean([u for _, u in q]); T = {s: [float(v @ m) for _, v in X[s]] for s in ("S0", "S2")}; auc = lambda b: np.mean([[p > r for r in b] for p in a]); print(f"  {w.upper()} {np.mean(a):.2f} (lowest {min(a):.2f}) | {np.mean(T['S0']):.2f} (highest {max(T['S0']):.2f}) | {np.mean(T['S2']):.2f} ({max(T['S2']):.2f}) | {auc(T['S0']):.2f} {auc(T['S2']):.2f}")
print("   Harry within himself %.2f, Tom %.2f, Ben of the last scene %.2f" % tuple(pairs(X[s]) for s in ("S0", "S2", "S1")))
print("3 correlation of the number with length / log of height / distance from the way's middle height")
A = [[], [], [], []]
for w, q in V.items():
    a = [float(v @ mean([u for j, u in q if j != k])) for k, v in q]; h = [12 * np.log2((C[str(f)]["hz"] or 100) / 100) for _, f in W[w]]; s = [C[str(f)]["s"] for _, f in W[w]]
    for z, y in zip(A, (np.array(a) - np.mean(a), s, h, abs(np.array(h) - np.median(h)))): z.extend(y)
print("  ", [round(float(np.corrcoef(A[0], z)[0, 1]), 2) for z in A[1:]], len(A[0]), "clips")
E = np.array([v for w in V for _, v in V[w]]); H = [C[str(f)] for w in V for _, f in W[w]]; U = [C[str(f)] for s in ("S0", "S2") for _, f in S[s].items()]; print("   seconds Ben", np.percentile([q["s"] for q in H], [0, 50, 100]), "strangers", np.percentile([q["s"] for q in U], [0, 50, 100]))
m = mean(E)
for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 9)):
    a = [float(v @ m) for v, q in zip(E, H) if lo <= q["s"] < hi]; b = [float(np.array(q["v"]) @ m) for q in U if lo <= q["s"] < hi]; a and b and print(f"   {lo}-{hi} s: Ben {np.mean(a):.2f} ({len(a)}), strangers {np.mean(b):.2f} ({len(b)}), told apart {np.mean([[p > r for r in b] for p in a]):.2f}")
