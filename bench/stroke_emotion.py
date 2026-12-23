"""Do the owner's strokes (waves.strokes) tell emotional from calm? People only (nEMO, acted readings), same speaker, same sentence.
Usage: stroke_emotion.py x BENCH      (needs learn/repr.pkl). Share of pairs where the emotional clip has the larger value; 0.5 = no difference."""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from waves import B, stroke_stats, strokes


def one(r):
    k = np.where((r["hz"] > 0) & (r["w"] > .4))[0]
    if len(k) < 20: return None
    x, u = r["t"][k], r["w"][k]; v = 12 * np.log2(r["hz"][k])
    g = np.arange(x[0], x[-1] + .005, .01); K = np.exp(-.5 * ((g[:, None] - x[None]) / .025) ** 2) * u[None]; s = K.sum(1)
    c = np.where(s > .3, (K @ v) / np.maximum(s, 1e-9), np.nan); ok = np.isfinite(c); c = np.interp(g, g[ok], c[ok])
    gap = np.array([np.abs(x - q).min() for q in g]); S = strokes(g, c, gap)
    if not S: return None
    z = stroke_stats(S); n = min(max(round((g[-1] - g[0]) / .5), 2), 4); A = np.cos(np.pi * np.outer((x - x[0]) / (x[-1] - x[0]), np.arange(n + 1)))
    q = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return [*z.values(), float(np.sqrt(np.average(q ** 2, weights=u))), float(np.average(v, weights=u)), float(np.percentile(r["hz"][k], 99))]


if __name__ == "__main__":
    R = pickle.loads((B / "learn/repr.pkl").read_bytes())
    with ProcessPoolExecutor(3) as ex: F = list(ex.map(one, R, chunksize=32))
    N = ["bends per s", "steepness", "size of 3 largest", "largest stroke", "distance from the arc", "height"]
    ix = {(r["raw_text"], r["speaker_id"], r["emotion"]): i for i, r in enumerate(R) if F[i]}
    E = sorted({k[2] for k in ix} - {"neutral"}); top = np.array([f[-1] if f else 0 for f in F])
    print("clips", len(R), "| reaching over 450 Hz (ceiling 500):", int((top > 450).sum()))
    P = {e: [(i, ix[a, b, "neutral"]) for (a, b, c), i in ix.items() if c == e and (a, b, "neutral") in ix] for e in E}
    print(f"{'':24s}" + "".join(f"{e[:9]:>17s}" for e in E) + "\npairs                   " + "".join(f"{len(P[e]):17d}" for e in E))
    spk = np.array([r["speaker_id"] for r in R])
    for j, n in enumerate(N):
        o = ""
        for e in E:
            d = np.array([(F[a][j] > F[b][j]) + .5 * (F[a][j] == F[b][j]) for a, b in P[e]]); s = spk[[a for a, _ in P[e]]]
            m = [d[s == q].mean() for q in sorted(set(s))]
            o += f"  {d.mean():.2f} ({min(m):.2f}-{max(m):.2f})"
        print(f"{n:24s}" + o)
