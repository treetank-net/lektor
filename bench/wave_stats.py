"""Where in a line does the melody move: the actor against ours, all speeches of the third build. Usage: wave_stats.py x BENCH K N (each part), then x BENCH show N"""
import pickle, re, sys
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import words_of
from scene_full import SR, VOC, rd
from scene_one import units
from waves import B, MED, POOLED, spans, stroke_stats, strokes, wave


def turns(c, least=2.0):
    """Number of rises and falls of at least 2 st."""
    n, up, hi, lo = 0, None, c[0], c[0]
    for v in c:
        hi, lo = max(hi, v), min(lo, v)
        if up is not True and v - lo >= least: n, up, hi = n + 1, True, v
        elif up is not False and hi - v >= least: n, up, lo = n + 1, False, v
    return n


def stats(q):
    g, c, gap = q[:3]; k = gap < .1; x = (g - g[0]) / (g[-1] - g[0])
    r = lambda a, b: np.ptp(c[k & (x >= a) & (x <= b)]) if (k & (x >= a) & (x <= b)).sum() > 2 else np.nan
    h = c[k]; m = lambda a, b: np.mean(c[k & (x >= a) & (x <= b)]) if (k & (x >= a) & (x <= b)).any() else np.nan
    return dict(**stroke_stats(strokes(g, c, gap)), height=q[6], off_the_slope=q[5], sections=len(q[7]), sections_per_s=len(q[7]) / (g[-1] - g[0]), peak_at=x[k][h.argmax()], move_1st_half=r(0, .5), move_2nd_half=r(.5, 1), turns_per_s=turns(h) / (g[-1] - g[0]), whole_move=np.ptp(h),
                start_minus_end=m(0, .25) - m(.75, 1), end_rise=c[k][-1] - np.min(h[-min(len(h), 25):]))


PART = lambda k: B / f"learn/wave_stats-{k}.pkl"
if sys.argv[3] != "show":  # part K of N, run side by side
    K, N = int(sys.argv[3]), int(sys.argv[4])
    R = []
    import torch
    torch.set_num_threads(2)
    for u in units()[K::N]:
        i, who = int(u[0][0]), u[0][1]
        f = B / f"learn/one/pick/{i:04d}.wav"
        if who not in ("S0", "S1") or not f.exists() or any(not t[4] and int(t[0]) not in POOLED for t in u):
            continue
        en = " ".join(re.sub(r"[^a-z' ]", " ", " ".join(t[4] or POOLED[int(t[0])] for t in u).lower()).split()); pl = " ".join(words_of(" ".join(t[5] for t in u)))
        try:
            a = parselmouth.Sound(rd(VOC, u[0][2], u[-1][3]), SR); o = parselmouth.Sound(str(f)).convert_to_mono()
            qa, qo = wave(a, MED[who, 0], *spans(a, en, f"sa{i}"), raw=" ".join(t[4] or "" for t in u)), wave(o, MED[who, 1], *spans(o, pl, f"so{i}"), raw=" ".join(t[5] for t in u))
            if len(qa[0]) > 25 and len(qo[0]) > 25: R.append((i, stats(qa), stats(qo)))
        except Exception as ex:
            print(i, "skipped", repr(ex)[:80])
    pickle.dump(R, open(PART(K), "wb")); sys.exit()
R = [r for k in range(int(sys.argv[4])) for r in pickle.load(open(PART(k), "rb"))]
SEEN = (55, 56, 58, 60, 10, 27, 32, 38); rng = np.random.default_rng(0)
print("line: steepness actor / ours, st per s, flattest against the actor first")
print("  ".join(f"{i}: {a['steep']:.0f}/{o['steep']:.0f}" for i, a, o in sorted(R, key=lambda r: r[2]["steep"] / r[1]["steep"])))
for name, S in (("all", R), ("without the 8 lines the idea came from", [r for r in R if r[0] not in SEEN])):
    print(f"\n{name}: {len(S)} speeches; median actor / ours; mean difference ours - actor [95 %]")
    for k in R[0][1]:
        a, o = (np.array([r[j][k] for r in S], float) for j in (1, 2)); d = (o - a)[np.isfinite(o - a)]
        b = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        print(f"  {k:16s} {np.nanmedian(a):6.2f} / {np.nanmedian(o):6.2f}   {d.mean():+.2f} [{np.percentile(b, 2.5):+.2f} {np.percentile(b, 97.5):+.2f}]")
