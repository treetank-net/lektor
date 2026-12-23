"""The owner's reading of lines 55-60: ignore consonants, take away the steady fall, and see what movement is left; and stress made by melody,
in semitones, with no forced winner. Usage: slope_moves.py x BENCH
slope = st/s of a straight line through the pitched, loud moments; moves = spread around that line after smoothing over 80 ms (st)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[2]).expanduser()


def shape(job):
    import parselmouth
    from melody_repr_weight import weight
    from pitch_track import track
    from scene_full import SR, VOC, rd
    f, a, b = job
    s = parselmouth.Sound(rd(VOC, a, b), SR) if f is None else parselmouth.Sound(str(f)).convert_to_mono()
    if s.xmax < .25:
        return [np.nan] * 3
    t, hz, db = track(s); w = weight(db, t); k = (hz > 0) & (w > .4) & (db > -25)
    if k.sum() < 15:
        return [np.nan] * 3
    x, y, w = t[k], 12 * np.log2(hz[k]), w[k]
    K = np.exp(-.5 * ((x[:, None] - x[None]) / .04) ** 2) * w[None]
    y = (K @ y) / K.sum(1)
    p = np.polyfit(x, y, 1, w=np.sqrt(w))
    r = y - np.polyval(p, x)
    return [p[0], np.percentile(r, 95) - np.percentile(r, 5), np.average(y, weights=w)]


if __name__ == "__main__":
    from scene_one import units
    U = [u for u in units() if u[0][1] in ("S0", "S1")]
    J = [(None, u[0][2], u[-1][3]) for u in U] + [(B / f"learn/one/pick/{int(u[0][0]):04d}.wav", 0, 0) for u in U]
    with ProcessPoolExecutor(3) as ex:
        V = np.array(list(ex.map(shape, J)))
    A, O = V[:len(U)], V[len(U):]
    who = np.array([u[0][1] for u in U])
    for g in ("S0", "S1"):
        for M in (A, O):
            M[who == g, 2] -= np.nanmedian(M[who == g, 2])
    for u, a, o in zip(U, A, O):
        if int(u[0][0]) >= 53:
            print(f"{u[0][0]:>3s} {u[0][5][:34]:34s} slope {a[0]:+6.1f} / {o[0]:+6.1f} st/s   moves {a[1]:4.1f} / {o[1]:4.1f} st   height {a[2]:+4.1f} / {o[2]:+4.1f}   (actor / ours)")
    k = np.isfinite(A + O).all(1)
    print(f"all {k.sum()}: median slope {np.median(A[k, 0]):+.1f} / {np.median(O[k, 0]):+.1f}; falling {np.mean(A[k, 0] < 0):.2f} / {np.mean(O[k, 0] < 0):.2f}; median moves {np.median(A[k, 1]):.1f} / {np.median(O[k, 1]):.1f}; ours moves less in {np.mean(O[k, 1] < A[k, 1]):.2f} of lines")
