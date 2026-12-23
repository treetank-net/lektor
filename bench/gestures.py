"""The melody of each of the 14 lines as a gesture, the actor against our takes. Usage: gestures.py BENCH EDITOR_PORT
Curve: cosine waves fitted to pitched moments weighted by loudness (melody_repr.py: 9 waves on sentences of ~15 syllables did as well
as the full curve), 0.6 wave per Polish syllable, at least 3. Rule set before looking: shape good at correlation >= 0.5 (one side may
run up to 15 % of the line ahead), size small under 0.75 of the actor's range."""
import json, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[1]).expanduser()
G = np.linspace(0, 1, 60)


def curve(a):
    import parselmouth
    from melody_repr_weight import weight
    from pitch_track import track
    f, n = a
    t, hz, db = track(parselmouth.Sound(str(f)).convert_to_mono())
    w = weight(db, t)
    ok = (hz > 0) & (db > -25)
    t, st, w = t[ok], 12 * np.log2(hz[ok]), w[ok]
    st = st - np.average(st, weights=w + 1e-6)
    x = (t - t[0]) / (t[-1] - t[0])
    A = np.cos(np.pi * np.outer(x, np.arange(n + 1)))
    W = (w + 1e-3)[:, None]
    c = np.linalg.solve(A.T @ (A * W) + .05 * np.diag(np.r_[0, np.ones(n)]), (A * W).T @ st)
    return np.cos(np.pi * np.outer(G, np.arange(n + 1))) @ c


def corr(a, b):
    """Best correlation when b's middle is moved by up to 15 % of the line, ends fixed."""
    out = []
    for d in np.linspace(-.15, .15, 13):
        y = np.interp(np.interp(G, [0, .5, 1], [0, .5 + d, 1]), G, b)
        out.append(np.corrcoef(a, y)[0, 1])
    return max(out)


rng = lambda y: np.percentile(y, 97) - np.percentile(y, 3)


def turns(y, least=2.5):
    """Turning points of the curve: (percent of the line, semitones)."""
    p, up = [0], None
    hi = lo = 0
    for i in range(1, len(y)):
        if y[i] > y[hi]: hi = i
        if y[i] < y[lo]: lo = i
        if up is not False and y[hi] - y[i] > least:
            p.append(hi); up, lo = False, i; hi = i
        elif up is not True and y[i] - y[lo] > least:
            p.append(lo); up, hi = True, i; lo = i
    p = sorted(set(p + [len(y) - 1]))
    return " ".join(f"{round(G[i] * 100)}%:{y[i]:+.0f}" for i in p)


if __name__ == "__main__":
    get = lambda u: json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[2]}/{u}"))
    jobs, info = [], []
    for x in get("lines"):
        i = x["id"]
        L = get(f"line/{i}?take=0")
        n = max(3, round(.6 * sum(bool(s["s"]) for s in L["segs"])))
        J = [B / f"listen/rezyser/{i:04d}-0-oryginal.wav", B / f"learn/owner/curves-20261223/{i:04d}-good.wav"] + [B / f"learn/{c}.wav" for c in L["takes"]]
        info.append((i, x["text"], n, len(jobs), len(J), L["takes"]))
        jobs += [(f, n) for f in J]
    with ProcessPoolExecutor(3) as ex:
        C = list(ex.map(curve, jobs, chunksize=4))
    for i, text, n, a, k, tk in info:
        act, his, T = C[a], C[a + 1], C[a + 2:a + k]
        r, s = [corr(act, y) for y in T], [rng(y) / rng(act) for y in T]
        kind = ("wrong shape" if r[0] < .5 else "good shape") + (", too small" if s[0] < .75 else "")
        print(f"\n{i} {text}  ({n} waves)  -> {kind}\n  actor        {rng(act):4.1f} st | {turns(act)}\n  first take   {rng(T[0]):4.1f} st | {turns(T[0])} | shape {r[0]:+.2f} size {s[0]:.2f}"
              f"\n  his edit     {rng(his):4.1f} st | {turns(his)} | shape {corr(act, his):+.2f} size {rng(his) / rng(act):.2f}")
        b = int(np.argmax(r))
        print(f"  {len(T)} takes: shape >= 0.5 in {sum(np.array(r) >= .5)}, also size >= 0.75 in {sum((np.array(r) >= .5) & (np.array(s) >= .75))}; best shape {tk[b]} {r[b]:+.2f} size {s[b]:.2f}")
