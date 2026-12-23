"""One pitch tracker for the actor's voice, shared by the melody sketches (contours.py) and by what the director/score
LLM is shown (word_prosody.py f0_sensitive): the LLM reads the same numbers the owner sees, so both must be right.

Owner, 2026-12-22 16:58: line 52's sketch had a gap at the actor's peak ("you"), though the audio is loud there. The
actor slides ~10 st up in 0.1 s; Praat's tracker at voicing 0.25 saw nothing or an octave too high (415 Hz for 207),
and the octave filter dropped those frames. Here:
  1. pass A: voicing 0.25 (Praat default 0.45 missed quiet stretches, line 57);
  2. pass B: voicing 0.10 fills A's holes, only where it is loud (over max-25 dB), so noise stays out;
  3. where A and B disagree by about an octave, the one nearer the neighbours wins;
  4. a frame ~12 st off the median of its voiced neighbours (+-0.15 s) is folded back an octave, other jumps over
     7 st are dropped;
  5. frames over 30 dB under the loudest are dropped (noise, breath);
  6. frames without harmonics are dropped (owner, 18:46: line 38's "krzt" noise after "huh?" and line 42's sound
     effect were drawn as voice): harmonics-to-noise ratio under 2 dB (speech 2-25 dB, the noise -3..+1 dB, undefined
     in the effect), taken as the best of the frame and its two neighbours so voiced edges stay.
"""
import numpy as np


def _hz(snd, vt, top=500):
    p = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=top, voicing_threshold=vt, silence_threshold=0.02)
    return p.xs(), p.selected_array["frequency"]


def track(snd, top=500, jumps=False):
    """-> times (s), pitch (Hz, 0 = no pitch), loudness (dB under the loudest frame, 0 = loudest)."""
    t, a = _hz(snd, 0.25, top)
    _, b = _hz(snd, 0.10, top)
    n = min(len(a), len(b))
    t, a, b = t[:n], a[:n], b[:n]
    it = snd.to_intensity(minimum_pitch=100, time_step=0.01)
    db = np.nan_to_num(np.array([it.get_value(x) or -100 for x in t], dtype=float), nan=-100.0)
    db = db - db.max()
    lg = lambda f: np.where(f > 0, 12 * np.log2(np.where(f > 0, f, 1.0)), np.nan)
    sa, sb = lg(a), lg(b)
    st = np.where(np.isfinite(sa), sa, np.where(db > -25, sb, np.nan))

    def near(k):
        w = st[max(k - 15, 0):k + 16]
        return np.nanmedian(w) if np.isfinite(w).sum() >= 5 else np.nan

    for k in np.where(np.isfinite(sa) & np.isfinite(sb) & (np.abs(sa - sb) > 8))[0]:
        m = near(k)
        if np.isfinite(m) and abs(sb[k] - m) < abs(sa[k] - m):
            st[k] = sb[k]
    out = st.copy()
    for k in np.where(np.isfinite(st))[0]:
        m = near(k)
        if not np.isfinite(m):
            continue
        dv = st[k] - m
        if jumps and 7 < abs(dv) <= 10:  # a loud jump of this size is real (line 55 with hills: a fall of 8 st was folded up), a quiet one is noise of a consonant
            out[k] = st[k] if db[k] > -12 else np.nan
        elif abs(dv) > 7:
            out[k] = st[k] - 12 * np.sign(dv) if abs(abs(dv) - 12) < 4 else np.nan
    out[db < -30] = np.nan
    h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
    hn = np.array([h.get_value(x) if h.get_value(x) is not None else -200.0 for x in t], dtype=float)
    hn = np.nan_to_num(hn, nan=-200.0)
    hn = np.maximum(hn, np.maximum(np.r_[hn[1:], -200.0], np.r_[-200.0, hn[:-1]]))
    out[hn < 2] = np.nan
    hz = np.where(np.isfinite(out), 2 ** (out / 12), 0.0)
    return t, hz, db
