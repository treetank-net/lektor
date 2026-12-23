"""The melody of a line as one wave (used by wave_page.py and wave_stats.py; both take: x BENCH ...)."""
import html, json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
import pl_align
from abs_loop import _fa, words_of
from melody_repr_weight import weight
from pitch_track import track
from scene_full import SR, T, VOC, rd
B = Path(sys.argv[2]).expanduser(); O = B / "listen/fale"; TMP = O / "tmp"
(TMP / "wav").mkdir(parents=True, exist_ok=True)
LOG = []
MED = {("S0", 0): 259, ("S0", 1): 258, ("S1", 0): 143, ("S1", 1): 113}  # usual height in Hz, actor / ours, bench/line_height.py
POOLED = {27: "Oh look I already lost an hour's sleep in the time change"}
W, H, LO, HI = 1000, 250, -13, 17


def stops(raw):
    """Words followed by a comma, full stop etc., by number."""
    w = [q for q in re.findall(r"\S+", raw or "") if re.search(r"\w", q)]
    return len(w), {i for i, q in enumerate(w) if re.search(r"[.,;:?!…]\W*$", q)}


def slopes(x, v, u, g, ws, raw="", gain=.5):
    """The blue line (owner, 2026-12-24 00:07 and 00:48): one nearly straight slope per section, less fitted than the wave. A new section starts
only after a comma, full stop or question mark, and only if the voice jumps there by 2 st or more, however short the section ("huh?" in 38), or if two
    slopes halve the error. Where one word flows into the next it stays one line ("she can't make" in 10), even when it falls fast."""
    def fit(p, e):
        k = (x >= p) & (x < e)
        if k.sum() < 5: return None
        p, e = x[k][0], x[k][-1]; q = (x[k] - p) / max(e - p, .01) * 2 - 1; A = np.c_[np.ones(len(q)), q, q ** 2 - 1 / 3]
        co = np.linalg.solve(A.T @ (A * u[k][:, None]) + np.diag([0, .02 * u[k].sum() + .5, .3 * u[k].sum() + 3]), A.T @ (u[k] * v[k]))  # the bend is held back, the slope is not
        return (p, e, co), float((u[k] * (v[k] - A @ co) ** 2).sum())
    n, st = stops(raw); st = st if n == len(ws) else set(); C = []
    for i, (w0, w1) in enumerate(zip(ws, ws[1:])):
        best = None  # the voice may jump a little before or after the written border of the words
        for q in np.arange((w0[2] + w1[1]) / 2 - .12, (w0[2] + w1[1]) / 2 + .125, .01):
            l, r = x < q, x >= q
            if l.sum() >= 5 and r.sum() >= 5:
                h = abs(np.median(v[l][-5:]) - np.median(v[r][:5]))
                if best is None or h > best[2] + .01: best = q, i in st, h
        if best: C.append(best)

    def cut(p, e):
        f = fit(p, e); best = None
        for q, stop, jump in C:
            if p + .05 < q < e - .05 and stop:
                l, r = fit(p, q), fit(q, e)
                if l and r and (jump >= 2 or l[1] + r[1] < gain * f[1]) and (best is None or l[1] + r[1] < best[0]): best = l[1] + r[1], q
        return cut(p, best[1]) + cut(best[1], e) if best else [(p, e, f[0])]
    b = np.zeros(len(g)); S = cut(g[0], g[-1] + .011)
    for p, e, (p1, e1, co) in S:  # beyond the voiced part of its section the line stays level
        k = (g >= p) & (g < e); q = np.clip((g[k] - p1) / max(e1 - p1, .01) * 2 - 1, -1, 1); b[k] = np.c_[np.ones(len(q)), q, q ** 2 - 1 / 3] @ co
    return b, [int(np.searchsorted(g, p)) for p, _, _ in S]


def wave(snd, med, ws, ls=(), raw=""):
    t, hz, db = track(snd, max(500, 3 * med), jumps=True)  # her scream in 60 reaches 570 Hz; a 500 Hz ceiling turned its peak into a dip (owner, 23:48)
    said = np.zeros(len(t), bool)
    for _, p, e in ws:  # only while a word is spoken: the scene's own sounds have pitch too (owner, 23:22, line 56)
        said |= (t >= p - .03) & (t <= e + .03)
    db = np.where(said, db, -100.); db -= db.max(); w = weight(db, t)
    for ch, p, _ in ls:  # a vowel always counts, even when quieter than its neighbours ("u" in 55, owner, 23:55)
        if ch in "aeiouyąęó":
            w = np.where((np.abs(t - p) < .035) & (db > -25), np.maximum(w, .6), w)
    y = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1) / med), np.nan)
    k = np.where(said & np.isfinite(y) & (w > .4) & (db > -25))[0]
    cut = np.where((np.diff(y[k]) ** 2 > 25) | (np.diff(k) > 6))[0] + 1       # pieces between jumps and holes
    P = [p for p in np.split(k, cut) if len(p) >= 3] or [k]
    keep = []
    for i, p in enumerate(P):  # a short piece about an octave from its neighbours is a tracker's slip; any other jump is real (owner, 23:24: "they're" in 56 was lost); a loud one is kept too (23:57: the stressed "she" in 10 was lost)
        nb = [np.median(y[P[j]]) for j in (i - 1, i + 1) if 0 <= j < len(P) and len(P[j]) > len(p)]
        if not (len(p) < 10 and db[p].max() < -12 and nb and all(10.5 < abs(np.median(y[p]) - m) < 13.5 for m in nb)):
            keep.append(p)
    k = np.concatenate(keep); x, v, u = t[k], y[k], w[k]
    g = np.arange(x[0], x[-1] + .005, .01)
    K = np.exp(-.5 * ((g[:, None] - x[None]) / .025) ** 2) * u[None]; s = K.sum(1)
    c = np.where(s > .5, (K @ v) / np.maximum(s, 1e-9), np.nan)
    ok = np.isfinite(c); c = np.interp(g, g[ok], c[ok])
    gap = np.array([np.abs(x - q).min() for q in g])                          # distance to the nearest heard moment
    b, S = slopes(x, v, u, g, ws, raw)
    r = c - b; hrd = gap < .03
    a = np.polyfit(x, v, 1, w=np.sqrt(u))[0]
    return g, c, gap, a, b, float(np.percentile(r[hrd], 95) - np.percentile(r[hrd], 5)), float(np.average(v, weights=u)), S


def strokes(g, c, gap, tol=1.):
    """The melody as straight strokes up and down, as the owner draws it (23:48): the fewest corners that stay within `tol` st of the wave.
    -> [[(time, st), ...], ...], one broken line between real breaks in the voice."""
    brk = np.r_[0, np.where(np.abs(np.diff((gap > .1).astype(int))) > 0)[0] + 1, len(g)]; out = []

    def cut(i, j):
        e = np.abs(c[i:j + 1] - np.interp(g[i:j + 1], [g[i], g[j]], [c[i], c[j]])); k = int(e.argmax())
        return cut(i, i + k)[:-1] + cut(i + k, j) if e[k] > tol else [i, j]
    for i, j in zip(brk[:-1], brk[1:]):
        if gap[i:j].max() <= .1 and j - i >= 3:
            out.append([(g[k], c[k]) for k in cut(i, j - 1)])
    return out


def stroke_stats(S):
    """-> bends per second (up turns to down or back, both sides at least 2 st), steepness (st per s, weighted by time), size of a stroke (st), way travelled per s"""
    T_ = sum(p[-1][0] - p[0][0] for p in S); dt, dy, n = [], [], 0
    for p in S:
        d = np.diff(np.array(p), axis=0); dt += list(d[:, 0]); dy += list(d[:, 1])
        r = []                                              # neighbouring strokes in one direction are one move
        for v in d[:, 1]:
            if r and r[-1] * v > 0: r[-1] += v
            else: r.append(v)
        r = [v for v in r if abs(v) >= 2]
        n += sum(a * b < 0 for a, b in zip(r, r[1:]))
    dy = np.abs(dy)
    return dict(bends=n / T_, steep=dy.sum() / T_, size=float(np.sort(dy)[::-1][:3].mean()), top=float(dy.max()))


def spans(snd, text, name):
    import hashlib, pickle
    f = O / "tmp" / (hashlib.md5(snd.values.tobytes() + text.encode()).hexdigest() + ".pkl")
    if not f.exists():
        f.write_bytes(pickle.dumps(_spans(snd, text, name)))
    return pickle.loads(f.read_bytes())


def bend(snd, q, ws, qa, wa, height, cap=8., full=False, name=False):
    """Our clip with the actor's slope: our trend out, the actor's in, our own small movement kept. Position = share of the spoken time.
    height: also take the actor's height against the character's usual one (at most 5 st). -> sound, shift curve"""
    from parselmouth.praat import call
    g, b, ga, ba = q[0], q[4], qa[0], qa[4]
    if full:  # the whole wave, not only the arc
        b, ba = q[1], qa[1]
    pos = lambda t, w: (t - w[0][1]) / (w[-1][2] - w[0][1])
    tgt = np.interp(pos(g, ws), pos(ga, wa), ba)
    if name:  # the last word is a name: phrase onto phrase, name onto name
        k = [w[0][1] for w in (ws, wa)], [w[-1][1] for w in (ws, wa)], [w[-1][2] for w in (ws, wa)]
        tgt = np.interp(np.interp(g, [v[0] for v in k], [v[1] for v in k]), ga, ba)
    d = tgt - b
    d += -d.mean() + (np.clip(qa[6] - q[6], -5, 5) if height else 0)
    d = np.clip(d, -cap, cap)
    m = call(snd, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, snd.xmax)
    for k in range(1, call(pt, "Get number of points") + 1):
        t = call(pt, "Get time from index", k); call(new, "Add point", t, call(pt, "Get value at index", k) * 2 ** (np.interp(t, g, d) / 12))
    call([m, new], "Replace pitch tier")
    return call(m, "Get resynthesis (overlap-add)"), d


def _spans(snd, text, name):
    """-> words [(word, from, to)], letters [(letter, time, first of a word)]"""
    import torch, torchaudio
    snd.save(str(TMP / "wav" / f"{name}.wav"), "WAV"); F = _fa(); fs = F["b"].sample_rate
    cl = [w for w in ("".join(c for c in w if c.translate(pl_align.ROMAN) in F["dic"]) for w in text.lower().split()) if w]
    x = torchaudio.functional.resample(torch.tensor(snd.values[:1], dtype=torch.float32), int(snd.sampling_frequency), fs)
    with torch.inference_mode():
        em, _ = F["model"](x)
        sp = F["al"](em[0], F["tok"]([w.translate(pl_align.ROMAN) for w in cl]))
    fr = x.size(1) / em.size(1) / fs
    pl_align.FA_CACHE[name] = {"words": cl, "spans": [[(q.start, q.end, q.score) for q in w] for w in sp], "fr": fr}  # one pass serves both
    m = {"file_id": name, "normalized_text": text, "raw_text": text, "emotion": "", "speaker_id": "", "gender": "", "dur": snd.xmax}
    W_ = [(q["w"], q["t0"], q["t1"]) for q in pl_align.align_one(TMP, m, F["model"], F["tok"], F["al"], F["dic"], fs)["words"]]
    assert all(len(w) == len(q) for w, q in zip(cl, sp)), "letters and spans differ"
    return W_, [(c, (q.start + q.end) / 2 * fr, i == 0) for w, qs in zip(cl, sp) for i, (c, q) in enumerate(zip(w, qs))]


PX = 250  # pixels per second, the same for every line, so that equally steep looks equally steep


def svg(q, wl, dur, vowels):
    W = dur * PX + 16
    ws, ls = wl
    g, c, gap, a, b, mv, h, S = q
    X = lambda x: 8 + x / dur * (W - 16); Y = lambda v: 6 + (HI - np.clip(v, LO, HI)) / (HI - LO) * (H - 36)
    s = f'<line x1="0" x2="{W}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" class="z"/>'
    brk = np.r_[0, np.where(np.abs(np.diff((gap > .1).astype(int))) > 0)[0] + 1, len(g)]  # over 0.2 s without voice = a real break
    for i, j in zip(brk[:-1], brk[1:]):
        if gap[i:j].max() > .1 or j - i < 3:
            continue
        P = " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(g[i:j], c[i:j])); L = " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(g[i:j][::-1], b[i:j][::-1]))
        s += f'<polygon points="{P} {L}" class="f"/><polyline points="{P}" class="m"/>'
    for i, j in zip(S, S[1:] + [len(g)]):
        s += f'<polyline points="{" ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(g[i:j], b[i:j]))}" class="s"/>'
    for p in strokes(g, c, gap):
        s += f'<polyline points="{" ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in p)}" class="k"/>' + "".join(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="3" class="o"/>' for t, v in p)
    at = -99; miss = []
    for ch, p, first in ls:  # letters keep their time, but never overlap
        at = max(X(p), at + (12 if first else 9.5))
        no = ch in vowels and np.interp(p, g, gap, left=9, right=9) > .05  # a vowel whose pitch could not be measured
        miss += [ch] * int(no)
        s += f'<text x="{at:.1f}" y="{max(Y(np.interp(p, g, c)) - 11, 13):.1f}" class="{"n" if no else "v" if ch in vowels else "c"}">{html.escape(ch)}</text>'
    for w, p, e in ws:
        s += f'<line x1="{X(p):.1f}" x2="{X(e):.1f}" y1="{H - 30}" y2="{H - 30}" class="w"/>'
    last = -99
    for w, p, e in ws:
        x = (X(p) + X(e)) / 2; low = x - last < 4.2 * len(w) + 14; last = x if not low else -99
        s += f'<text x="{x:.0f}" y="{H - (4 if low else 17)}">{html.escape(w)}</text>'
    LOG.append(("  vowels without a curve:", len(miss), "of", sum(q[0] in vowels for q in ls), "".join(miss)))
    return f'<svg width="{W:.0f}" height="{H}" viewBox="0 0 {W:.0f} {H}">{s}</svg>'
