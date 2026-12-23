"""Pitch of a line only while words are spoken (the owner, 23 December, line 56: the scene's own sounds have pitch too). The rule of bench/wave_page.py:
align the words, keep frames inside a word +-0.03 s. said(sound, text, pitch ceiling) -> dict(height: median pitch in semitones over 1 Hz, slope st/s, moves st)."""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))


def english(t):
    return " ".join(re.sub(r"[^a-z' ]", " ", t.lower()).split())


def said(snd, text, top=500):
    from abs_loop import analyse
    from melody_repr_weight import weight
    from pitch_track import track
    nan = {"height": np.nan, "slope": np.nan, "moves": np.nan}
    if snd.xmax < 0.25:
        return nan
    a = analyse(snd, text)
    t, hz, db = track(snd, top)
    m = np.zeros(len(t), bool)
    for p, e in a["words"]:
        m |= (t >= p - 0.03) & (t <= e + 0.03)
    if not m.any():
        return nan
    db = np.where(m, db, -100.0)
    db = db - db.max()
    w = weight(db, t)
    k = m & (hz > 0) & (w > 0.4)
    if k.sum() < 15:
        return nan
    out = {"height": float(12 * np.log2(np.median(hz[k])))}
    k &= db > -25  # from here as in slope_moves.py
    x, y, w = t[k], 12 * np.log2(hz[k]), w[k]
    K = np.exp(-0.5 * ((x[:, None] - x[None]) / 0.04) ** 2) * w[None]
    y = (K @ y) / K.sum(1)
    p = np.polyfit(x, y, 1, w=np.sqrt(w))
    r = y - np.polyval(p, x)
    return out | {"slope": float(p[0]), "moves": float(np.percentile(r, 95) - np.percentile(r, 5))}
