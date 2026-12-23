"""Which description of a pitch curve carries the acting? Real people only (nEMO), no ratings.
Usage: melody_repr.py BENCH extract|test
Task: a clip (speaker A, sentence s, emotion e) against two clips of speaker B, the same sentence: one with emotion e, one with
another emotion. How often is the same-emotion clip the closer one? 0.5 = guessing, higher = better. Words are equal on both sides
and every speaker's clip is centred on its own median, so only the course of the voice is left.
Sentences are split: settings are chosen on the first half (dev), the second half (test) is reported."""
import json, pickle, sys, zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[1]).expanduser()
N, OUT = B / "corpora/nEMO", B / "learn/repr.pkl"
NS = 24  # sentences


def weight(db, t, near=0.15, fade=14.0):
    top = np.array([db[np.abs(t - x) <= near].max() for x in t])
    return np.clip(1 + (db - top) / fade, 0, 1)


def one(m):
    import parselmouth
    from pitch_track import track
    f = N / "wav" / f"{m['file_id']}.wav"
    t, hz, db = track(parselmouth.Sound(str(f)).convert_to_mono())
    return {**{k: m[k] for k in ("file_id", "emotion", "raw_text", "speaker_id")}, "t": t, "hz": hz, "db": db, "w": weight(db, t),
            "syl": [{**s, "w": i} for i, x in enumerate(m["words"]) for s in x["syl"]]}


def extract():
    by = defaultdict(list)
    for x in map(json.loads, open(N / "bank.jsonl")):
        by[x["raw_text"]].append(x)
    # sentences read by most speakers in most emotions; ties broken by a hash, not by any result
    best = sorted(by, key=lambda s: (-len({(x["speaker_id"], x["emotion"]) for x in by[s]}), zlib.crc32(s.encode())))[:NS]
    todo = [x for s in best for x in {(x["speaker_id"], x["emotion"]): x for x in by[s]}.values()]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one, todo, chunksize=8))
    OUT.write_bytes(pickle.dumps(rows))
    print(len(rows), "clips", len(best), "sentences")


G = 8  # grid points per syllable


def reprs(r):
    t, hz, w, S = r["t"], r["hz"], r["w"], r["syl"]
    ok = hz > 0
    if ok.sum() < 20:
        return None
    st = np.where(ok, 12 * np.log2(np.maximum(hz, 1)), np.nan)
    lev = lambda y, v: y - np.average(y, weights=v)
    # time in syllables: every syllable is one unit long
    kn = [S[0]["t0"]] + [s["t1"] for s in S]
    pos = np.interp(t, np.maximum.accumulate(np.array(kn) + np.arange(len(kn)) * 1e-6), np.arange(len(kn)), left=-1, right=-1)
    ok &= pos >= 0
    vow = np.zeros(len(t), bool)
    for s in S:
        vow |= (t >= s["n0"]) & (t <= s["n1"])
    if (ok & vow).sum() < 10 or (ok & ~vow).sum() < 10:
        return None
    g = (np.arange(len(S) * G) + .5) / G
    ip = lambda k, y=st: np.interp(g, pos[k], y[k])
    def smooth(k, v, sig):
        K = np.exp(-.5 * ((g[:, None] - pos[k][None]) / sig) ** 2) * (v[k][None] + 1e-6)
        return (K * st[k][None]).sum(1) / K.sum(1)
    def waves(n, v):  # n cosine waves fitted to all pitched moments, each weighted by v; no hole is filled by hand
        x = (pos[ok]) / len(S)
        A = np.cos(np.pi * np.outer(x, np.arange(n + 1)))
        q = np.sqrt(v[ok] + 1e-3)
        c = np.linalg.solve((A * q[:, None]).T @ (A * q[:, None]) + 0.05 * np.diag(np.r_[0, np.ones(n)]), (A * q[:, None]).T @ (st[ok] * q))
        return np.cos(np.pi * np.outer(g / len(S), np.arange(n + 1))) @ c
    V = ip(ok & vow)
    one_ = np.ones(len(t))
    o = {"every moment equal": ip(ok), "vowels only": V, "consonants only": ip(ok & ~vow),
         "consonants minus the vowel line": ip(ok) - V}
    for s in (.25, .5, 1.):
        o[f"smoothed {s}, equal"] = smooth(ok, one_, s)
        o[f"smoothed {s}, by loudness"] = smooth(ok, w, s)
    for n in (2, 4, 6, 9, 14):
        o[f"{n} waves, equal"] = waves(n, one_)
        o[f"{n} waves, by loudness"] = waves(n, w)
    L = np.interp(g, pos[pos >= 0], np.maximum(r["db"], -40)[pos >= 0])
    o["loudness curve"] = np.convolve(np.pad(L, 4, "edge"), np.ones(9) / 9, "valid")
    return {k: v - np.median(v) for k, v in o.items()}


def test():
    rows = pickle.loads(OUT.read_bytes())
    by = defaultdict(dict)
    for r in rows:
        q = reprs(r)
        if q:
            by[r["raw_text"]][r["speaker_id"], r["emotion"]] = q
    sents = sorted(by, key=lambda s: zlib.crc32(s.encode()))
    names = list(next(iter(by[sents[0]].values())))
    dist = ("shape + size", "shape", "size")
    res = {}
    for s in sents:
        D = by[s]
        m = max(set(len(v[names[0]]) for v in D.values()), key=[len(v[names[0]]) for v in D.values()].count)
        keys = [k for k in D if len(D[k][names[0]]) == m]
        spk, emo = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
        for n in names:
            Y = np.array([D[k][n] for k in keys])
            Z = Y - Y.mean(1, keepdims=True)
            sd = Z.std(1)
            M = {"shape + size": np.abs(Y[:, None] - Y[None]).mean(2), "shape": -(Z @ Z.T) / m / np.maximum(np.outer(sd, sd), 1e-4),
                 "size": np.abs(np.log(sd + .1)[:, None] - np.log(sd + .1)[None])}
            for dn in dist:
                win = []
                for i in range(len(keys)):
                    for j in np.where((spk != spk[i]) & (emo == emo[i]))[0]:
                        q = M[dn][i, (spk == spk[j]) & (emo != emo[i])]
                        win += list((M[dn][i, j] < q) + .5 * (M[dn][i, j] == q))
                res[n, dn, s] = np.mean(win) if win else np.nan
    half = len(sents) // 2
    dev, tst = sents[:half], sents[half:]
    rng = np.random.default_rng(0)
    B_ = [rng.integers(0, len(tst), len(tst)) for _ in range(2000)]
    print(f"{sum(len(v) for v in by.values())} clips, {len(dev)} dev and {len(tst)} test sentences. Win rate dev / test [95 % over test sentences]")
    for n in names:
        print(f"{n:34s}", "  ".join(f"{dn}: {np.nanmean([res[n, dn, s] for s in dev]):.3f} / {np.nanmean(x):.3f} [{np.percentile([np.nanmean(x[b]) for b in B_], 2.5):.3f} {np.percentile([np.nanmean(x[b]) for b in B_], 97.5):.3f}]"
                                    for dn in dist for x in [np.array([res[n, dn, s] for s in tst])]))
    base = "every moment equal"
    print("\nDifference from 'every moment equal', shape + size, test sentences")
    for n in names[1:]:
        d = np.array([res[n, "shape + size", s] - res[base, "shape + size", s] for s in tst])
        lo, hi = np.percentile([np.nanmean(d[b]) for b in B_], [2.5, 97.5])
        print(f"  {n:34s} {np.nanmean(d):+.3f} [{lo:+.3f} {hi:+.3f}]")


{"extract": extract, "test": test}[sys.argv[2]]()
