"""Owner, 2026-12-25 19:54: can one read emotionality or its strength, but not single emotions? And do shape, endings, pauses tell more?
People only (nEMO, acted, single sentences). Usage: emotion_groups.py x BENCH (needs learn/repr.pkl)
Features centred on the speaker and on the sentence (no labels used); logistic regression, tested on speakers it has not seen (9 folds).
A: emotional or neutral, AUC, 0.5 = guessing. B: which of the 5 emotions, balanced accuracy, 0.20 = guessing. Higher = better."""
import pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from waves import B, stroke_stats, strokes
warnings.filterwarnings("ignore")
G = {"height": 1, "shape (strokes, range, slope, arc)": 6, "endings (pitch and loudness of the last .25 s)": 4, "pauses and tempo": 4, "loudness movement": 2}


def one(r):
    t, hz, db, w = r["t"], r["hz"], r["db"], r["w"]; k = np.where((hz > 0) & (w > .4))[0]
    if len(k) < 20: return None
    x, v, l = t[k], 12 * np.log2(hz[k]), db[k]; g = np.arange(x[0], x[-1] + .005, .01); K = np.exp(-.5 * ((g[:, None] - x[None]) / .025) ** 2); s = K.sum(1)
    c = np.interp(g, g[s > .3], ((K @ v) / np.maximum(s, 1e-9))[s > .3]); gap = np.array([np.abs(x - q).min() for q in g]); S = strokes(g, c, gap)
    if not S: return None
    z = stroke_stats(S); m = np.median(v); p = (x - x[0]) / (x[-1] - x[0]); e = x > x[-1] - .25; q = np.polyfit(p, v, 2); loud = db > np.percentile(db, 95) - 30; on = np.where(loud)[0]; a, b = t[on[0]], t[on[-1]]
    d = np.diff(x); hole = d[d > .08]
    return [m, z["bends"], z["steep"], np.ptp(np.percentile(v, [5, 95])), np.polyfit(p, v, 1)[0], q[0], p[np.argmax(v)],
            v[e].mean() - m, np.polyfit(x[e], v[e], 1)[0] if e.sum() > 4 else 0, l[e].mean() - np.median(l), t[on[-1]] - x[-1],
            len(r["syl"]) / (b - a), 1 - loud[on[0]:on[-1] + 1].mean(), hole.max() if len(hole) else 0, len(hole) / (b - a), np.std(l), np.percentile(l, 95) - np.median(l)]


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.metrics import balanced_accuracy_score as bac, confusion_matrix, roc_auc_score as auc
    from sklearn.preprocessing import StandardScaler as SS
    R = pickle.loads((B / "learn/repr.pkl").read_bytes())
    with ProcessPoolExecutor(3) as ex: F = list(ex.map(one, R, chunksize=32))
    ok = [i for i, f in enumerate(F) if f]; X = np.array([F[i] for i in ok], float); X = np.nan_to_num(X); sp, tx, em = (np.array([R[i][k] for i in ok]) for k in ("speaker_id", "raw_text", "emotion"))
    for _ in range(3):
        for q in (sp, tx):
            for u in set(q): X[q == u] -= X[q == u].mean(0)
    X /= X.std(0); print(len(ok), "clips")

    def cv(X, y, multi):
        o = np.zeros(len(y), object if multi else float)
        for s in set(sp_):
            a = sp_ != s; M = LR(C=.3, class_weight="balanced", max_iter=2000).fit(X[a], y[a]); o[~a] = M.predict(X[~a]) if multi else M.predict_proba(X[~a])[:, 1]
        return o
    n = np.cumsum([0, *G.values()]); assert n[-1] == X.shape[1]; C = {k: list(range(a, b)) for k, a, b in zip(G, n, n[1:])}
    C["all but height"] = list(range(1, n[-1])); C["all"] = list(range(n[-1])); E = sorted(set(em) - {"neutral"}); emo = em != "neutral"; sp_ = sp
    print(f"{'':50s} A: emotional?  (speakers worst-best)   B: which emotion")
    for name, c in C.items():
        sp_ = sp; o = cv(X[:, c], emo.astype(int), False); per = [auc(emo[sp == s], o[sp == s]) for s in sorted(set(sp))]
        sp_ = sp[emo]; y = em[emo]; h = cv(X[emo][:, c], y, True).astype(str); pb = [bac(y[sp_ == s], h[sp_ == s]) for s in sorted(set(sp_))]
        print(f"{name:50s} {np.mean(per):.2f} ({min(per):.2f}-{max(per):.2f})              {np.mean(pb):.2f} ({min(pb):.2f}-{max(pb):.2f})")
    print("rows = true, columns = guessed, %:", E); print((100 * confusion_matrix(y, h, labels=E, normalize="true")).round().astype(int))
    N = "height bends steep range slope arc peak-place | end-height end-slope end-loudness voice-dies-early | tempo silence longest-hole holes | loud-sd loud-peaks".replace("| ", "").split()
    print("share of pairs above neutral (same speaker and sentence), 0.5 = no difference:"); ix = {(a, b, c): i for i, (a, b, c) in enumerate(zip(sp, tx, em))}
    print(f"{'':18s}" + "".join(f"{e:>10s}" for e in E))
    for j, nm in enumerate(N): print(f"{nm:18s}" + "".join(f"{np.mean([X[i, j] > X[ix[a, b, 'neutral'], j] for (a, b, q), i in ix.items() if q == e and (a, b, 'neutral') in ix]):10.2f}" for e in E))
