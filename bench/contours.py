"""Melody sketches for the listening page (owner, 16:13: what matters is the melody, the line he drew under the text):
the pitch of each clip as a smoothed curve in semitones relative to the clip's own median, voiced stretches only.
(venv/edge) python bench/contours.py DIR ID,ID,... COL,COL,...   DIR/NNNN-COL.wav -> DIR/contours.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import parselmouth

from pitch_track import track

d = Path(sys.argv[1])
ids, cols = sys.argv[2].split(","), sys.argv[3].split(",")
out = {}
for i in ids:
    for c in cols:
        f = d / f"{int(i):04d}-{c}.wav"
        if not f.exists():
            continue
        snd = parselmouth.Sound(str(f))
        # the same tracker the score LLM reads (bench/pitch_track.py: fills loud holes, folds octave errors)
        t, hz, db = track(snd)
        if (hz > 0).sum() < 5:
            continue
        st = np.where(hz > 0, 12 * np.log2(np.where(hz > 0, hz, 1.0)), np.nan)
        med = float(np.nanmedian(st))
        st -= med
        sm = st.copy()  # 5-frame median, gaps kept
        for k in range(len(st)):
            w = st[max(k - 2, 0):k + 3]
            sm[k] = np.nanmedian(w) if np.isfinite(st[k]) and np.isfinite(w).sum() >= 2 else np.nan
        # [time, semitones or None, loudness in dB under the clip's loudest (0 = loudest)]
        out.setdefault(str(int(i)), {})[c] = [[round(float(a), 2), None if not np.isfinite(b) else round(float(b), 1),
                                               round(float(max(x, -60)), 0)] for a, b, x in zip(t, sm, db)]
(d / "contours.json").write_text(json.dumps(out))
print(len(out), "lines")
