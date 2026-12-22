"""Pick, per line, the VC take whose melody is closest to the source's (VC is random; one take of line 52 flattened the
actor's climb +7 -> +5 and smeared the drop before "Barbaro").
(venv/edge) python bench/pick_take.py SRC_DIR TAKES_DIR NAME OUT_DIR
SRC_DIR/NNNN-NAME.wav (before VC), TAKES_DIR/NNNN-c-NAME-tK.wav -> OUT_DIR/NNNN-c-NAME.wav + OUT_DIR/takes.json
Distance: mean |difference| in semitones (each against its own median) over frames voiced in both, 10 ms, plus 3 st for
every 10 % of the source's voiced frames the take loses; lower is better.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import parselmouth

from pitch_track import track

src, tk, name, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)


def clean_tail(src_f, dst_f, pad=0.3, keep=0.1):
    """VC leaves a click in the silent padding at the very end (22:26: line 20 ends -32 dB after 0.25 s of silence).
    The VC input carries `pad` s of silence (profile_bank.py); keep `keep` s of it for the decay, fade 30 ms, zero
    the rest."""
    s = parselmouth.Sound(str(src_f))
    x, sr = s.values.copy(), int(s.sampling_frequency)
    end = x.shape[1] - int((pad - keep) * sr)
    f = int(0.03 * sr)
    x[:, end - f:end] *= np.linspace(1, 0, f)
    x[:, end:] = 0
    parselmouth.Sound(x, sr).save(str(dst_f), "WAV")


def st_of(f):
    t, hz, _ = track(parselmouth.Sound(str(f)))
    st = np.where(hz > 0, 12 * np.log2(np.where(hz > 0, hz, 1.0)), np.nan)
    return t, st - np.nanmedian(st)


res = {}
for f in sorted(src.glob(f"[0-9][0-9][0-9][0-9]-{name}.wav")):
    i = f.name[:4]
    ts, ss = st_of(f)
    cands = sorted(tk.glob(f"{i}-c-{name}-t*.wav"))
    if not cands:
        continue
    sc = {}
    for c in cands:
        tc, sc_ = st_of(c)
        y = sc_[np.clip(np.searchsorted(tc, ts), 0, len(tc) - 1)]  # nearest frame (both 10 ms), gaps stay gaps
        both = np.isfinite(ss) & np.isfinite(y)
        lost = 1 - both.sum() / max(np.isfinite(ss).sum(), 1)
        sc[c.name] = round(float(np.mean(np.abs(ss[both] - y[both])) + 30 * max(lost, 0)), 2) if both.any() else 99.0
    best = min(sc, key=sc.get)
    clean_tail(tk / best, out / f"{i}-c-{name}.wav")
    res[i] = {"best": best, "dist": sc}
    print(i, best, sc)  # noqa
(out / "takes.json").write_text(json.dumps(res, indent=1))
