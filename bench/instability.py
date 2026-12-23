"""Is an emotional reading higher, or less stable? The owner's hypothesis: less stable. People only (nEMO), same speaker, same sentence.
Usage: instability.py BENCH     (needs learn/repr.pkl from melody_repr.py extract)
1. Emotional against neutral: how often does the emotional clip have the larger value (0.5 = no difference; far from 0.5 = informative).
2. Same emotion across speakers, as in acting_cues.py (0.5 = guessing, higher = better)."""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
B = Path(sys.argv[1]).expanduser()
NAMES = ["height", "range", "jumps between syllables", "wobble inside syllables", "uneven tempo", "uneven loudness", "jitter (cycle to cycle)", "shimmer", "noise in the voice"]


def feats(r):
    import parselmouth
    from parselmouth.praat import call
    t, w, S = r["t"], r["w"], r["syl"]
    ok = (r["hz"] > 0) & (w > .4)
    st = 12 * np.log2(np.maximum(r["hz"], 1))
    m, d, l, wob = [], [], [], []
    for s in S:
        k = ok & (t >= s["n0"]) & (t <= s["n1"])
        m.append(np.median(st[k]) if k.sum() >= 3 else np.nan)
        l.append(r["db"][(t >= s["n0"]) & (t <= s["n1"])].max(initial=-40))
        d.append(np.log(max(s["t1"] - s["t0"], .02)))
        if k.sum() >= 5:
            p = np.polyfit(t[k], st[k], 1)
            wob.append(np.std(st[k] - np.polyval(p, t[k])))
    snd = parselmouth.Sound(str(B / f"corpora/nEMO/wav/{r['file_id']}.wav")).convert_to_mono()
    pp = call(snd, "To PointProcess (periodic, cc)", 70, 500)
    m = np.array(m)
    v = m[np.isfinite(m)]
    return [np.average(st[ok], weights=w[ok]), np.percentile(st[ok], 95) - np.percentile(st[ok], 5), np.abs(np.diff(v)).mean(), np.mean(wob) if wob else np.nan,
            call(pp, "Get jitter (local)", 0, 0, .0001, .02, 1.3), call([snd, pp], "Get shimmer (local)", 0, 0, .0001, .02, 1.3, 1.6),
            -call(snd.to_harmonicity_cc(), "Get mean", 0, 0)], d, l


if __name__ == "__main__":
    R = pickle.loads((B / "learn/repr.pkl").read_bytes())
    with ProcessPoolExecutor(4) as ex:
        F = list(ex.map(feats, R, chunksize=16))
    sen, spk, emo = (np.array([r[k] for r in R]) for k in ("raw_text", "speaker_id", "emotion"))
    un = np.zeros((len(R), 2))
    for s in set(sen):  # unevenness = spread of the syllables around what this sentence normally has at each syllable
        k = [i for i in np.where(sen == s)[0]]
        n = max(set(len(F[i][1]) for i in k), key=[len(F[i][1]) for i in k].count)
        k = [i for i in k if len(F[i][1]) == n]
        for c in (0, 1):
            Y = np.array([F[i][1 + c] for i in k]); Y -= Y.mean(1, keepdims=True)
            un[k, c] = (Y - Y.mean(0)).std(1)
    un[un == 0] = np.nan
    f = np.array([x[0] for x in F])
    X = np.c_[f[:, :4], un, f[:, 4:]]
    for p in set(spk):
        k = spk == p
        X[k] = (X[k] - np.nanmean(X[k], 0)) / np.nanstd(X[k], 0)
    X = np.nan_to_num(X)
    unst = X[:, 1:].mean(1); mel = X[:, 1:4].mean(1)
    X = np.c_[X, mel, unst]; names = NAMES + ["ALL MELODY INSTABILITY (range, jumps, wobble)", "ALL INSTABILITY (8 without height)"]
    ix = {(a, b, c): i for i, (a, b, c) in enumerate(zip(sen, spk, emo))}
    E = [e for e in sorted(set(emo)) if e != "neutral"]
    print("1. share of pairs where the emotional clip is larger than the neutral one\n" + " " * 48 + "  ".join(f"{e[:9]:>9s}" for e in E) + "       mean distance from 0.5")
    S = sorted(set(sen))
    for j, n in enumerate(names):
        W = []
        for e in E:
            x = [float(X[i, j] > X[ix[a, b, "neutral"], j]) for (a, b, c), i in ix.items() if c == e and (a, b, "neutral") in ix]
            W.append(np.mean(x))
        print(f"{n:48s}" + "  ".join(f"{w:9.2f}" for w in W) + f"   {np.mean(np.abs(np.array(W) - .5)):.3f}")
    print("pairs per emotion", [sum((a, b, "neutral") in ix and c == e for a, b, c in ix) for e in E])
    print("\n2. same emotion across speakers")
    rng = np.random.default_rng(0)
    for n, cols in [(n, [j]) for j, n in enumerate(names)] + [("height + melody instability", [0, 9]), ("height + all instability", [0, 10])]:
        by = []
        for s in S:
            k = np.where(sen == s)[0]; D = np.abs(X[k][:, None][:, :, cols] - X[k][None][:, :, cols]).sum(2); w = []
            for i in range(len(k)):
                for q in np.where((spk[k] != spk[k[i]]) & (emo[k] == emo[k[i]]))[0]:
                    o = D[i, (spk[k] == spk[k[q]]) & (emo[k] != emo[k[i]])]
                    w += list((D[i, q] < o) + .5 * (D[i, q] == o))
            by.append(np.mean(w))
        by = np.array(by); b = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]
        print(f"{n:48s} {by.mean():.3f} [{np.percentile(b, 2.5):.3f} {np.percentile(b, 97.5):.3f}]")
    pickle.dump({"X": X, "names": names, "id": [r["file_id"] for r in R], "sen": sen, "spk": spk, "emo": emo}, open(B / "learn/instability.pkl", "wb"))
