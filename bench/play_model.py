"""First model of plan notes/learning/corpus-plan.md: the melody of a sentence from its text alone, learnt on two acts of one play, tried on scenes it has not seen (act III, same actress)
and on another play (two other voices). Target: height of each syllable, st from the median of its sentence. Usage: x BENCH
plain = place in the sentence, its length, end mark, stressed or not. text = also punctuation inside, word length, rarity, repeated in this speech, function words, neighbours, mark of the sentence before.
r = correlation over syllables after taking away each sentence's mean (0 = nothing, 1 = perfect). The interval resamples whole speeches."""
import re, sys
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as G
from play_openers import F, VOW, track, words
from pl_syl import pl_syllables
FUNC = set("i a o u w z ze we na do od po za przy dla bez nad pod przez że żeby to ten ta te tego tej tym się mi mu go ją jej ich im cię ci mnie by jest są jak co czy ale bo więc no tak nie już tu tam ja ty on ona my wy oni pan pani".split()); MARKS = ["", ",", ".", "...", "!", "?", "—"]


def sentences(play):
    X, Z = words(play); S, cur = [], []
    for w in X:
        cur.append(w)
        if re.search(r"[.!?…—]", w["mark"]) or w["last"]: S.append(cur); cur = []
    freq = Counter(w["w"].lower() for w in X); out = []; pm, pc = 0, None
    mk = lambda m: next((i for i, c in enumerate(MARKS) if c and m.replace("…", "...").startswith(c)), 0)
    for s in S:
        rows, seen = [], {w["w"].lower() for q in out[-3:] if q["cue"] == s[0]["cue"] for w in q["words"]}
        for j, w in enumerate(s):
            z = Z[w["act"]]; y = [q for q in pl_syllables(w["w"].lower()) if any(c in VOW for c in q)]; k = 0
            for q, sy in enumerate(pl_syllables(w["w"].lower())):
                v = [a for a, c in enumerate(sy) if c in VOW]
                if v and k + v[-1] < len(w["let"]):
                    a = w["let"][k + v[-1]]; after = w["let"][k + v[-1] + 1] if k + v[-1] + 1 < len(w["let"]) else a + .12; t, h = track(z, a - .01, min(max(after, a + .06), a + .16)); n = len(y); low = w["w"].lower()
                    rows.append([j, len(s), len(rows), q == max(n - 2, 0), n, q, low in FUNC, np.log(freq[low]), low in seen, mk(w["mark"]), mk(s[j - 1]["mark"]) if j else -1, (float(np.median(h)) if h is not None else np.nan)])
                k += len(sy)
        N = len(rows)
        if N >= 4 and np.mean([r[-1] == r[-1] for r in rows]) > .6:
            A = np.array(rows, float); e = mk(s[-1]["mark"]); m = np.nanmedian(A[:, -1]); out.append({"cue": s[0]["cue"], "act": s[0]["act"], "words": s, "y": A[:, -1] - m, "plain": np.c_[A[:, 2], N - A[:, 2], np.full(N, N), A[:, 3], np.full(N, e)],
                "text": np.c_[A[:, 2], N - A[:, 2], np.full(N, N), A[:, 3], np.full(N, e), A[:, [0, 1, 4, 5, 6, 7, 8, 9, 10]], np.r_[A[1:, 3:10], np.full((1, 7), -1)], np.r_[np.full((1, 7), -1), A[:-1, 3:10]], np.full(N, pm if pc == s[0]["cue"] else -1)], "wh": s[0]["w"].lower()})
        pm, pc = mk(s[-1]["mark"]), s[0]["cue"]
    return out


def score(T, pred):
    a, b, g = [], [], []
    for s, p in zip(T, pred):
        k = s["y"] == s["y"]; a.append(s["y"][k] - s["y"][k].mean()); b.append(p[k] - p[k].mean()); g.append(s["cue"])
    u = sorted(set(g)); ix = {c: [i for i, x in enumerate(g) if x == c] for c in u}; r = lambda I: np.corrcoef(np.concatenate([a[i] for i in I]), np.concatenate([b[i] for i in I]))[0, 1]; rng = np.random.default_rng(0)
    q = [r([i for c in rng.choice(u, len(u)) for i in ix[c]]) for _ in range(300)]; return r(range(len(a))), *np.percentile(q, [2.5, 97.5])


if __name__ == "__main__":
    D, R = sentences("dulska"), sentences("rozmowy"); tr = [s for s in D if s["act"] < 2]; te = [s for s in D if s["act"] == 2]; print("sentences: learnt on", len(tr), "act III", len(te), "other play", len(R), "| syllables", sum(len(s["y"]) for s in tr))
    print("spread of syllables inside a sentence, st:", round(float(np.nanstd(np.concatenate([s["y"] for s in tr]))), 1))
    for f in ("plain", "text"):
        X = np.concatenate([s[f] for s in tr]); y = np.concatenate([s["y"] for s in tr]); k = y == y; m = G(max_iter=300, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, loss="absolute_error", random_state=0).fit(X[k], np.clip(y[k], -10, 10))
        for n, T in (("act III", te), ("other play", R)): print(f"{f:6s}{n:11s} r = %.2f [%.2f %.2f]" % score(T, [m.predict(s[f]) for s in T]))
