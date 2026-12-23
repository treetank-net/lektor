"""Does a dubbed line sit as high in the character's voice as the actor's line? Usage: line_height.py x BENCH (run from anywhere)
Height = median pitch of the line minus the median over the character's lines, semitones; the actor against himself, ours against ours.
All speeches of the third build; the actor from the separated voice track. Lines are taken as independent in the interval."""
import re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[2]).expanduser()


def med(job):
    from melody_repr_weight import weight
    from pitch_track import track
    from scene_full import VOC, SR, rd
    import parselmouth
    f, a, b, *top = job  # top: pitch ceiling, Hz; her shouts pass 500 (line 60)
    s = parselmouth.Sound(rd(VOC, a, b), SR) if f is None else parselmouth.Sound(str(f)).convert_to_mono()
    if s.xmax < 0.25:
        return np.nan
    t, hz, db = track(s, *top)
    k = (hz > 0) & (weight(db, t) > .4)
    return 12 * np.log2(np.median(hz[k])) if k.sum() >= 15 else np.nan


if __name__ == "__main__":
    from scene_one import units
    U = [u for u in units() if u[0][1] in ("S0", "S1")]
    ids = [int(u[0][0]) for u in U]
    w = np.array([u[0][1] == "S0" for u in U])
    top = [777 if q else 500 for q in w]  # 3 times the usual height, at least 500, as in waves.py
    jobs = [(None, u[0][2], u[-1][3], h) for u, h in zip(U, top)] + [(B / f"learn/one/pick/{i:04d}.wav", 0, 0, h) for i, h in zip(ids, top)]
    with ProcessPoolExecutor(3) as ex:
        v = np.array(list(ex.map(med, jobs)))
    a, o = v[:len(U)], v[len(U):]
    ha, ho = a.copy(), o.copy()
    for g in (w, ~w):
        ha[g] -= np.nanmedian(a[g]); ho[g] -= np.nanmedian(o[g])
        print("character", "S0" if g is w else "S1", "actor median Hz", round(2 ** (np.nanmedian(a[g]) / 12)), "ours", round(2 ** (np.nanmedian(o[g]) / 12)))
    for i, x, y in zip(ids, ha, ho):
        print(f"{i:3d} actor {x:+5.1f}  ours {y:+5.1f}  difference {y - x:+5.1f}")
    k = np.isfinite(ha + ho)
    r = np.corrcoef(ha[k], ho[k])[0, 1]
    rng = np.random.default_rng(0); q = np.where(k)[0]
    b = [np.corrcoef(ha[j], ho[j])[0, 1] for j in (rng.choice(q, len(q)) for _ in range(4000))]
    print(f"n={k.sum()} r={r:.2f} [{np.nanpercentile(b, 2.5):.2f} {np.nanpercentile(b, 97.5):.2f}] spread actor {np.std(ha[k]):.1f} st, ours {np.std(ho[k]):.1f} st, mean |difference| {np.abs(ha - ho)[k].mean():.1f} st")
