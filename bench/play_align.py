"""Text of a play (play_text.py) laid on its recording (play_emit.py): unique strings of letters heard once and written once tie the two together, between them exact letter alignment.
Usage: play_align.py XML OUT.jsonl EMIT.npz... (acts in order) -> one line per piece: kind, who, text, cue, act, t0, t1, score, words [[word, t0, t1, score, [letter times]]]
score = mean probability of the written letters where they were put (0..1, higher = surely spoken)."""
import bisect, json, sys
from collections import Counter
import numpy as np, torch, torchaudio
from play_text import read
ROM = str.maketrans("ąćęłńóśźż", "acelnoszz"); G = 9


def main(xml, out, *npz, drop=()):
    S = [s for n, s in enumerate(read(xml)) if n not in drop]; E = [np.load(f) for f in npz]; dic = {c: i for i, c in enumerate(E[0]["letters"])}; hop = float(E[0]["hop"]); starts = np.cumsum([0] + [len(e["e"]) for e in E]); e = np.concatenate([x["e"] for x in E]).astype(np.float32); print("frames", e.shape)
    L, own = [], []  # letters of the text, (piece, word) of each
    W = [[w for w in ("".join(c if c.isalpha() else " " for c in s["text"].replace("’", "")).split())] for s in S]
    for p, ws in enumerate(W):
        for q, w in enumerate(ws):
            for c in w.lower().translate(ROM):
                if c in dic: L.append(c); own.append((p, q))
    a = e.argmax(1); k = np.where((a != 0) & (np.r_[-1, a[:-1]] != a))[0]; inv = {i: c for c, i in dic.items()}; H = "".join(inv[a[j]] for j in k); X = "".join(L); print("letters written", len(X), "heard", len(H))
    cx, ch = Counter(X[i:i + G] for i in range(len(X) - G)), Counter(H[i:i + G] for i in range(len(H) - G)); hp = {H[i:i + G]: i for i in range(len(H) - G)}
    A = [(i, hp[X[i:i + G]]) for i in range(len(X) - G) if cx[X[i:i + G]] == 1 and ch.get(X[i:i + G]) == 1]
    tail, idx, prev = [], [], [-1] * len(A)  # longest chain in which both grow
    for n, (_, h) in enumerate(A):
        j = bisect.bisect_left(tail, h)
        if j: prev[n] = idx[j - 1]
        if j == len(tail): tail.append(h); idx.append(n)
        else: tail[j] = h; idx[j] = n
    c, n = [], idx[-1]
    while n >= 0: c.append(A[n]); n = prev[n]
    c = c[::-1]; print("ties", len(A), "in order", len(c))
    cut, last = [(0, 0)], -1e9
    for i, h in c:  # a cut in the middle of a tie, at least 12 s apart
        f = int(k[h + G // 2])
        if f - cut[-1][1] > 12 / hop and i + G // 2 > cut[-1][0]: cut.append((i + G // 2, f))
    cut.append((len(L), len(e))); t0, sc = np.full(len(L), np.nan), np.zeros(len(L)); t1 = t0.copy(); bad = 0; T = torch.from_numpy(e)
    for (i0, f0), (i1, f1) in zip(cut, cut[1:]):
        y = [dic[x] for x in L[i0:i1]]; need = len(y) + sum(u == v for u, v in zip(y, y[1:]))
        if not y or need >= f1 - f0: bad += len(y); continue
        al, s = torchaudio.functional.forced_align(T[None, f0:f1], torch.tensor([y])); sp = torchaudio.functional.merge_tokens(al[0], s[0].exp()); assert len(sp) == len(y)
        for j, z in enumerate(sp): t0[i0 + j], t1[i0 + j], sc[i0 + j] = (f0 + z.start) * hop, (f0 + z.end) * hop, z.score
    print("blocks", len(cut) - 1, "longest %.0f s" % (max(b[1] - a[1] for a, b in zip(cut, cut[1:])) * hop), "letters without place", bad)
    J = {}; low = []; [J.setdefault(o, []).append(n) for n, o in enumerate(own)]
    with open(out, "w") as f:
        tot = Counter(); ok = Counter()
        for p, s in enumerate(S):
            w = [[W[p][q], *(round(float(v), 3) for v in (t0[J[p, q][0]], t1[J[p, q][-1]], sc[J[p, q]].mean())), [round(float(v), 3) for v in t0[J[p, q]]]] for q in range(len(W[p])) if (p, q) in J]
            if not w or np.isnan([v[1] for v in w]).any(): continue
            act = int(np.searchsorted(starts, w[0][1] / hop, "right")) - 1; o = starts[act] * hop
            for v in w: v[1], v[2], v[4] = round(v[1] - o, 3), round(v[2] - o, 3), [round(z - o, 3) for z in v[4]]
            m = float(np.mean([v[3] for v in w])); low += [p] if m < .5 else []; tot[s["kind"]] += 1; ok[s["kind"]] += m > .5
            f.write(json.dumps({**s, "act": act, "t0": w[0][1], "t1": w[-1][2], "score": round(m, 3), "words": w}, ensure_ascii=False) + "\n")
    print({q: f"{ok[q]} of {tot[q]} surely spoken" for q in tot}); return low


if __name__ == "__main__":
    low = main(*sys.argv[1:]); main(*sys.argv[1:], drop=set(low))  # what was not read out (most names of characters) is left out the second time
