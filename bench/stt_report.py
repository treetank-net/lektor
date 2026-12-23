"""Whisper word confidence vs the owner's ear. stt_report.py MODEL"""
import json, re, sys
from pathlib import Path
import numpy as np
B = Path("~/.cache/lektor-bench").expanduser()
S = json.load(open(B / f"learn/stt/{sys.argv[1]}.json"))
T = json.load(open(B / "learn/four/targets.json"))
K = B / "out/film/word-prosody-corpus"
meta = {d["file_id"]: d["raw_text"] for d in map(json.loads, open(B / "corpora/nEMO/meta.jsonl"))}
nz = lambda w: re.sub(r"\W", "", w.lower())


def conf(key, text):
    """per expected word: Whisper's probability if it wrote that word (in order), else 0"""
    h, out, j = [(nz(w), p) for w, p in S[key]["words"]], [], 0
    for w in map(nz, text.split()):
        k = next((q for q in range(j, min(j + 3, len(h))) if h[q][0] == w), None)
        out.append((w, h[k][1] if k is not None else 0.0))
        j = k + 1 if k is not None else j
    return out


def rank(x):
    x = np.array(x, float)
    return np.array([((x < a).sum() + (x <= a).sum() - 1) / 2 for a in x])


sp = lambda a, b: round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 2)
FLAG = {"48": ["strasznie", "bałaś"], "10": ["drogi"], "27": ["patrz"], "6": ["naprawdę"]}
bad, ok, bad0, ok0 = [], [], [], []
for i, fl in FLAG.items():
    for v in ("edge", "nn", "wide", "actor"):
        a, b = (conf(f"four/{d}/{i.zfill(4)}-{v}.wav", T[i]["text"]) for d in ("vc-out", "vc-in/src"))
        for (w, p), (_, q) in zip(a, b):
            (bad if w in fl else ok).append(p)
            (bad0 if w in fl else ok0).append(q)
        if v == "edge":
            print(i, "after VC", a, "\n    before", b)
f = lambda x: f"mean {np.mean(x):.2f} median {np.median(x):.2f} below 0.5: {np.mean(np.array(x) < 0.5):.0%} (n={len(x)})"
print("flagged words after VC:", f(bad), "| before:", f(bad0))
print("other words after VC:  ", f(ok), "| before:", f(ok0))
print("AUC flagged lower than others:", round(float(np.mean([(b < o) + 0.5 * (b == o) for b in bad for o in ok])), 2))
R = [l.split() for l in open(B / "learn/owner/ratings-20261223.txt")]
x, y = [], []
for g, i, r in R:
    k = f"cross/vc-out/{g.split('__')[0]}-{i}__{g.split('__')[1]}.wav" if "__" in g else f"abs/transplant/{g}/{i}.wav"
    if k not in S:
        continue
    t = meta[i] if i in meta else " ".join(w[0] for w in json.load(open(K / f"{i}-edge.json")))
    c = [p for _, p in conf(k, t)]
    x.append((np.mean(c), min(c), S[k]["logp"])); y.append((int(r), g))
if y:
    print(len(y), "of 30 ratings: spearman mean word p", sp([a[0] for a in x], [r for r, _ in y]), "min word p", sp([a[1] for a in x], [r for r, _ in y]), "avg logprob", sp([a[2] for a in x], [r for r, _ in y]))
q = [l.split() for l in open(B / "learn/owner/ratings-20261223b-four.txt")]
c = [[p for _, p in conf(f"four/vc-out/{i.zfill(4)}-{v}.wav", T[i]["text"])] for i, v, *_ in q]
print("24 ratings (four melodies): mean p", sp([np.mean(a) for a in c], [int(l[2]) for l in q]), "min p", sp([min(a) for a in c], [int(l[2]) for l in q]))
G = json.load(open(B / "learn/rfix/gop.json"))
# the pronunciation page (0 foreign .. 2 Polish), takes as bench/r_page.py picked them
E = [l.split() for l in open(B / "learn/owner/ratings-20261223c-r.txt")]
xs, ys, rs = [], [], []
for i, v, r, o in E:
    k = 0 if v == "film" else max(range(3), key=lambda k: min(x[1] for x in G[f"{i}|{v}|{k}"]["r"]))
    key = f"rfix/vc-out/{i}-{v}-{k}.wav"
    if key in S:
        c = [p for _, p in conf(key, T[i]["text"])]
        xs.append((np.mean(c), min(c))); ys.append(int(o)); rs.append(float(r))
        print(i, v, "owner", o, "stt mean", round(float(np.mean(c)), 2), "min", round(min(c), 2))
if ys:
    print("pronunciation page n", len(ys), "spearman: stt mean", sp([a for a, _ in xs], ys), "stt min", sp([a for _, a in xs], ys))
