"""Melodies of living people laid on the sentences of Piper (fast mode). Why: on the same text Piper and people agree on average; people differ from Piper in doing something else every time (3-4 st on the same place), Piper always does the same, which sounds like reading from a sheet (notes/learning/melody-level.md, 2027-01-02).
melody_lay.py build SET=ENGINE...  -> BASE/learn/level/melodies.json: one sentence = heights of its syllables against their mean, where the stresses are, the mark at the end, how high it was said against the person's usual. Kept out of the repo (some recordings are not free for every use).
pick(): the melody whose syllables and stresses fit the text, and among those the one most like the actor's own curve; not one used a moment ago. lay(): the change in st over time for Piper's pitch, held in the middles of syllables, so that consonants do not pull it."""
import json, os, sys
from pathlib import Path
import numpy as np
BASE = Path(os.environ.get("LEKTOR_BASE", "~/.cache/lektor-bench")).expanduser(); FILE = BASE / "learn/level/melodies.json"; MOST, POINTS, WIDE = 9., 12, 9.  # the most semitones away from Piper; points of the actor's curve


def build(*sets):
    import melody_pairs as M; out = []; lost = 0
    for a in sets:
        s, _, g = a.partition("="); K = {}; [K.setdefault((r["take"], r["sent"]), []).append(r) for r in M.rows(s, g)]
        for (take, sent), q in K.items():
            n = q[0]["n"]; L = M.text_syl(M.pairs(s, g)[1](take))[sent][1]; v = [[] for _ in range(n)]; [v[r["j"]].append(r["copy"]) for r in q]; have = [j for j in range(n) if v[j]]
            if len(have) < max(.75 * n, 2) or n < 2: lost += 1; continue
            c = np.interp(range(n), have, [np.mean(v[j]) for j in have])
            if abs(np.diff(c)).max() > 11: lost += 1; continue
            out.append(dict(src=f"{s} {take} {sent}", mark=q[0]["mark"], words=q[0]["words"], stress=[int(l[2]) for l in L], c=[round(float(x - c.mean()), 1) for x in c], level=round(float(np.median(c)), 1)))
    FILE.write_text(json.dumps(out)); print(len(out), "melodies,", lost, "left out ->", FILE)


def load():
    if not FILE.exists(): return []
    return [dict(m, n=len(m["c"]), nuc=last(m["stress"]), c=np.array(m["c"]), range=float(np.ptp(m["c"]))) for m in json.load(open(FILE))]


def last(stress): return max([j for j, s in enumerate(stress) if s] or [len(stress) - 1])


def curve(s):  # the actor's voiced moments of one sentence, st -> POINTS heights against their mean
    if s is None or len(s) < 20: return None
    c = np.array([np.median(p) for p in np.array_split(s, POINTS)]); return c - c.mean()


def onto(m, n, nuc):  # heights of melody m for n syllables with the last stress at nuc
    j = np.arange(n); a = j * m["nuc"] / nuc if nuc else np.full(n, float(m["nuc"])); b = m["nuc"] + (j - nuc) * (m["n"] - 1 - m["nuc"]) / max(n - 1 - nuc, 1); at = np.where(j <= nuc, a, b); return np.interp(at, range(m["n"]), m["c"]), at


def pick(Q, mark, stress, actor=None, used=()):  # -> (heights for every syllable of the text, the melody)
    n, nuc = len(stress), last(stress); best = (1e9, None, None); x = np.linspace(0, 1, n)
    for m in Q:
        k = abs(np.log(m["n"] / n)); tail = abs((m["n"] - m["nuc"]) - (n - nuc))
        if k > .55 or (m["nuc"] == 0) != (nuc == 0) or tail > 1: continue
        c, at = onto(m, n, nuc); s = [m["stress"][int(round(a))] for a, t in zip(at, stress) if t]; cost = 3 * k + .8 * tail + 1.5 * (1 - np.mean(s) if s else 0) + (0 if m["mark"] == mark else 3 if "?" in (m["mark"], mark) else .7) + 1.5 * (m["src"] in used)
        if n < 7: p = c[nuc] - c[[j for j in (nuc - 1, nuc + 1) if 0 <= j < n]]; cost += .5 * max(3.5 - max(p.max(), -p.min() * .7), 0)  # one or two words: something has to happen on the stress
        if n < 7 and nuc < n - 1 and mark[0] in ".!": cost += 1.2 * max(3 - (c[nuc] - c[-1]), 0)  # and come down after it (people: 4 to 5 st in exclamations)
        if actor is not None:
            z = np.interp(x, np.linspace(0, 1, POINTS), actor); r = np.corrcoef(c, z)[0, 1] if n > 2 and np.std(c) > .1 and np.std(z) > .1 else 0.; cost += 1.5 * (1 - r) + abs(np.log(max(np.std(c), .5) / np.clip(np.std(z), 2.5 if n < 6 else 1.2, 5)))
        if cost < best[0]: best = (cost, c, m)
    return best[1:]


def syllables(x, r, t, v):  # Piper's sentence and its pitch points (s, Hz) -> its syllables, [(time, st, dB, movement)]
    import scipy.signal as ss; from melody_level import tops
    y = ss.resample_poly(np.asarray(x, float), 320, 441) if r == 22050 else ss.resample(np.asarray(x, float), int(len(x) * 16000 / r)); y = ss.sosfiltfilt(ss.butter(4, (250, 3500), "bandpass", fs=16000, output="sos"), y); g = np.arange(.01, len(y) / 16000, .01); e = np.convolve(y ** 2, np.hanning(512) / 256, "same")[np.minimum((g * 16000).astype(int), len(y) - 1)]
    hz = np.zeros(len(g)); i = np.clip(np.round((np.asarray(t) - g[0]) / .01).astype(int), 0, len(g) - 1); hz[i] = v; return tops(g, hz, 10 * np.log10(e + 1e-12))


def choose(Q, text, pieces, used):  # the sentences of one line -> for each (stresses, heights, name of the melody) or None
    from melody_pairs import text_syl
    T = text_syl(text); out = []; twice = again(text, [(0., 0.)] * len(T))
    if not Q or len(T) != len(pieces): return [None] * len(pieces)
    for (mark, L), a, (rep, _) in zip(T, pieces, twice):
        stress = [int(l[2]) for l in L]
        if len(stress) < 2: out.append(None); continue
        c, m = pick(Q, mark, stress, a, used)
        if c is not None and len(c) < 7 and (rep or mark == "!") and 1 < np.ptp(c) < WIDE: c = c * min(WIDE / np.ptp(c), 1.8)  # an exclamation or a word said again: good copies of the actor move over 9 to 14 st there
        out.append(c is not None and (stress, [round(float(v), 1) for v in c], m["src"]) or None)
        if m: used.append(m["src"]); del used[:-40]
    return out


def again(text, each):  # a word said a second time: people do not drop it (54 places in the plays: +.5 st, by 2 st lower in 15 % only, in anger +5), so neither do we
    import re; from direction import split
    W = [re.findall(r"[^\W\d_]+", q.lower()) for q in split(text)]; out = [list(e) for e in each]
    for i in range(1, len(out) if len(W) == len(out) else 0):
        if W[i] and len(W[i]) <= 3 and W[i - 1][-len(W[i]):] == W[i]: out[i] = [max(out[i][0], out[i - 1][0] + 1), max(out[i][1], out[i - 1][1])]
    return [tuple(e) for e in out]


def lay(N, c, t):  # N = Piper's syllables [(time, st, dB, ..)], c = wanted heights of the text's syllables, t = times of the pitch points -> change in st at those times
    T = np.array([q[0] for q in N]); h = np.array([q[1] for q in N]); n = len(c)
    if len(N) < 2 or abs(len(N) - n) > max(1, .2 * n): return None  # the syllables found are not those of the text
    w = np.interp(np.arange(len(N)) * (n - 1) / (len(N) - 1), range(n), c); d = np.clip(w - w.mean() - h + np.median(h), -MOST, MOST); y = np.interp(t, T, d); return y


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
