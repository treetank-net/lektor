"""Melody sketches for the listening page (owner, 16:13: what matters is the melody, the line he drew under the text):
the pitch of each clip as a smoothed curve in semitones relative to the clip's own median, voiced stretches only.
(venv/edge) python bench/contours.py DIR ID,ID,... COL,COL,...   DIR/NNNN-COL.wav -> DIR/contours.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import parselmouth

d = Path(sys.argv[1])
ids, cols = sys.argv[2].split(","), sys.argv[3].split(",")
out = {}
for i in ids:
    for c in cols:
        f = d / f"{int(i):04d}-{c}.wav"
        if not f.exists():
            continue
        snd = parselmouth.Sound(str(f))
        # (owner, 16:37: the quieter second half of line 57 drew no line) Praat's default voicing threshold 0.45 found
        # pitch in 55 % of its frames, 0.25 in 90 %; frames over 30 dB under the loudest are not counted (noise)
        p = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500, voicing_threshold=0.25,
                            silence_threshold=0.02)
        t, hz = p.xs(), p.selected_array["frequency"]
        it = snd.to_intensity(minimum_pitch=100, time_step=0.01)
        db = np.array([it.get_value(x) or -100 for x in t])
        v = (hz > 0) & (db > np.nanmax(db) - 30)
        hz = np.where(v, hz, 0)
        if v.sum() < 5:
            continue
        st = np.full_like(hz, np.nan)
        st[v] = 12 * np.log2(hz[v])
        med = float(np.nanmedian(st))
        st -= med
        st[np.abs(st) > 9] = np.nan  # octave jumps / hiss
        sm = st.copy()  # 5-frame median, gaps kept
        for k in range(len(st)):
            w = st[max(k - 2, 0):k + 3]
            sm[k] = np.nanmedian(w) if np.isfinite(st[k]) and np.isfinite(w).sum() >= 2 else np.nan
        out.setdefault(str(int(i)), {})[c] = [[round(float(a), 2), None if not np.isfinite(b) else round(float(b), 1)]
                                              for a, b in zip(t, sm)]
(d / "contours.json").write_text(json.dumps(out))
print(len(out), "lines")
