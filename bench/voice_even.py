"""How constant is a character's voice across a built scene? voice_even.py BENCH (venv/od). Mean cosine between all pairs of a character's clips
(1.2 s of speech or more), higher = more the same voice; old build = learn/full/pick, new = learn/one/pick. Owner's own clips are left out."""
import itertools, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.argv = ["x", "x", sys.argv[1]]
from scene_full import B, SR, T, rd  # noqa: E402
from spk_sim import Spk  # noqa: E402
K, P = Spk(B), np.load(B / "learn/spk-profile.npz")
def load(d, i):
    return rd(B / d / f"{int(i):04d}.wav")
ids = [(t[0], t[1]) for t in T if t[1] != "R" and t[0] not in ("6", "52", "54", "57") and all(len(load(d, t[0])) > 1.2 * SR for d in ("learn/full/pick", "learn/one/pick"))]
for d in ("learn/full/pick", "learn/one/pick"):
    with ThreadPoolExecutor(3) as X:
        E = list(X.map(lambda q: K.emb(load(d, q[0]), SR), ids))
    for s in ("S0", "S1"):
        e = [x for x, q in zip(E, ids) if q[1] == s]
        c = [a @ b for a, b in itertools.combinations(e, 2)]
        print(d, s, len(e), f"clips, to each other {np.mean(c):.2f} (worst tenth below {np.percentile(c, 10):.2f}), to the film's voice {np.mean([x @ P[s] for x in e]):.2f}")
