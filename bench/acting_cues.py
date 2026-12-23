"""What tells two emotions of one sentence apart across speakers, besides the course of the melody? Same task as melody_repr.py
(0.5 = guessing, higher = better), one number per clip, each centred on the speaker's own average. Usage: acting_cues.py BENCH"""
import pickle, sys
from pathlib import Path
import numpy as np
R = pickle.loads((Path(sys.argv[1]).expanduser() / "learn/repr.pkl").read_bytes())
F = {}
for r in R:
    S, v = r["syl"], r["hz"] > 0
    st = 12 * np.log2(r["hz"][v])
    # loudness against the speaker needs the absolute level, which track() removes, so only its spread inside the clip is here
    F[r["raw_text"], r["speaker_id"], r["emotion"]] = [st.mean(), np.log(S[-1]["t1"] - S[0]["t0"]), np.percentile(st, 95) - np.percentile(st, 5),
                                                       np.abs(np.diff(st)).mean(), r["db"][v].std()]
names = ["height of the voice", "tempo (length of the same words)", "pitch range", "pitch movement", "loudness contrast"]
K = list(F); X = np.array([F[k] for k in K])
sen, spk, emo = (np.array([k[i] for k in K]) for i in range(3))
for s in set(spk):
    X[spk == s] -= X[spk == s].mean(0)
for t in set(sen):  # the same words for everybody, so a sentence's own length is removed too
    X[sen == t] -= X[sen == t].mean(0)
X /= X.std(0)
rng = np.random.default_rng(0)
for nm, cols in [(n, [i]) for i, n in enumerate(names)] + [("height + tempo", [0, 1]), ("all five", list(range(5)))]:
    by = []
    for t in sorted(set(sen)):
        k = np.where(sen == t)[0]; w = []
        D = np.abs(X[k][:, None][:, :, cols] - X[k][None][:, :, cols]).sum(2)
        for i in range(len(k)):
            for j in np.where((spk[k] != spk[k[i]]) & (emo[k] == emo[k[i]]))[0]:
                q = D[i, (spk[k] == spk[k[j]]) & (emo[k] != emo[k[i]])]
                w += list((D[i, j] < q) + .5 * (D[i, j] == q))
        by.append(np.mean(w))
    by = np.array(by); b = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]
    print(f"{nm:34s} {by.mean():.3f} [{np.percentile(b, 2.5):.3f} {np.percentile(b, 97.5):.3f}]")
