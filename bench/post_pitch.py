"""Pitch correction AFTER voice conversion (owner, 13:24, director's control over intonation): Chatterbox VC pulls
line ends towards its reference (a flat monotone came out with a +2.3 st rising end in line 6), overruling the planned
end tones. VC keeps the timeline (±20 ms), so PSOLA on the VC output moves its smoothed contour back onto the planned
one (pre-VC source, relative to its own median), keeping VC's register and its micro-movement.

(venv/edge) SRC_DIR VC_DIR VARIANT OUT_DIR   SRC_DIR/NNNN-VARIANT.wav (pre-VC), VC_DIR/NNNN-c-VARIANT.wav
-> OUT_DIR/NNNN-c-VARIANTf.wav
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prosody_transfer import load, f0_track, resynth, save  # noqa: E402


def smooth_rel(snd, win=5):
    t, f = f0_track(snd)
    v = f > 0
    st = 12 * np.log2(np.where(v, f, 1.0))
    med = float(np.median(st[v]))
    ok = v & (np.abs(st - med) <= 9)  # hiss tracked an octave up
    y = np.interp(t, t[ok], st[ok]) - med
    return t, np.convolve(np.pad(y, win // 2, mode="edge"), np.ones(win) / win, mode="valid"), ok


def main():
    src, vc, var, out = sys.argv[1:5]
    flat = "--flat" in sys.argv  # target = a flat line (the monotone base), not the pre-VC contour
    # --slow (owner, 14:05: frame-by-frame correction made it robotic): correct only the slow trend (0.3 s window),
    # VC's movement within syllables stays
    win = 31 if "--slow" in sys.argv else 5
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(vc).glob(f"*-c-{var}.wav")):
        i = p.name[:4]
        a, b = load(Path(src) / f"{i}-{var}.wav"), load(p)
        ta, ya, oka = smooth_rel(a, win)
        tb, yb, okb = smooth_rel(b, win)
        corr = (0.0 if flat else np.interp(tb, ta, ya)) - yb
        near = np.interp(tb, ta, oka.astype(float)) > 0.5  # only where the plan has voice
        corr = np.clip(np.where(near & okb, corr, 0.0), -6, 6)
        if flat:  # also remove the fast end drops (creak) the 5-frame smoothing keeps
            tt, ff = f0_track(b)
            vv = ff > 0
            st = 12 * np.log2(np.where(vv, ff, 1.0))
            med = float(np.median(st[vv]))
            raw = np.where(vv & (np.abs(st - med) <= 9), med - st, 0.0)
            corr = np.clip(np.interp(tb, tt, raw), -8, 8)

        def fn(t, hz):
            return hz * 2 ** (float(np.interp(t, tb, corr)) / 12)
        save(resynth(b, fn), out / f"{i}-c-{var}f.wav")
        print(i, round(float(np.abs(corr[near & okb]).mean()), 2) if (near & okb).any() else None)


if __name__ == "__main__":
    main()
