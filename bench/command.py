"""The rule of a command, put on a raw take (the owner, 2026-12-30: the shouted take is not commanding; use the stress tools we have). Usage: (venv/od) x BENCH RAW.wav OUT.wav TEXT VERBS(comma separated) [SHIFT st]
Rule, not yet confirmed by ear on more than one line: every verb of the command starts high and falls INSIDE its stressed syllable; what follows steps down; the last syllable is the lowest and falls. Words before the first verb (the name called) are left as the generator said them. Heights in st against the clip's middle. One pass on the raw take, before Sidon; lengths untouched."""
import sys
from pathlib import Path
A = sys.argv[3:]; sys.argv = [*sys.argv[:3], "none"]
import numpy as np, parselmouth, soundfile as sf, torch
from scipy.signal import resample_poly
import scene_notes
from auto_stress import Sound, nucleus, words_of
from detect import describe, show
from director import even_cuts
from repair_film import R, level, perform, pulses, swings


def own(M, S, q):  # the heights the syllable already has, in thirds, st against the middle of the clip
    p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=600.); h, t = p.selected_array["frequency"], p.xs(); a, b = S.vow[q]; z = h[(t >= S.t[a]) & (t <= S.t[b])]; z = z[z > 0]
    return [round(float(12 * np.log2(np.median(k) / np.median(h[h > 0]))), 1) for k in np.array_split(z, 3)] if len(z) > 5 else [float("nan")]


def plan(M, S, W, verbs):
    v = [W.index(w) for w in verbs]; note = []; n = len(S.syl); first = min(v); down = 0.
    for q, r in enumerate(S.syl):
        w = r[0]; hit = r[3] == nucleus(W[w])[0]
        if w < first: note.append(own(M, S, q))
        elif q == n - 1: note.append([-4., -7.])
        elif w in v and hit: note.append([5.5, 5., 3.] if w == first and len(v) > 1 else [5., 3.5, 0.]); down = 0.
        elif w in v and q + 1 < n and S.syl[q + 1][0] == w: note.append([2.])  # before the stress
        elif w in v: note.append([-1.])
        else: down -= 1.; note.append([1.5, 0.] if hit else [min(-1.5 + down * .5, -1.5)])
    return note


if __name__ == "__main__":
    torch.set_num_threads(1); raw, out, text, verbs = A[0], Path(A[1]), A[2], A[3].split(","); shift = float(A[4]) if len(A) > 4 else 0.
    x, sr = sf.read(raw); x = level(resample_poly(x, R, sr)); M = parselmouth.Sound(x, float(R)); d = describe(M, text); W = words_of(text); S = Sound(M, "X", W); note = plan(M, S, W, verbs); fix = {(r[0], r[3]): float(S.t[a]) + .02 for r, (a, b) in zip(S.syl, S.vow)}; ends = {q: float(S.t[b]) for q, (a, b) in enumerate(S.vow)}
    scene_notes.CAP = 10.; scene_notes.call = even_cuts; out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.wav"); print("rule", " ".join(f"{r[2]}:" + ">".join(map(str, p)) for r, p in zip(S.syl, note)))
    scene_notes.play(M, "X", text, " ".join(f"{r[2]}:" + ">".join(map(str, p)) for r, p in zip(S.syl, note)), tmp, fix=fix, dur=[], ends=ends); y = level(sf.read(tmp)[0]); tmp.rename(tmp.with_suffix(".old"))
    if shift: p = parselmouth.Sound(y, float(R)).to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=600.); h, t = p.selected_array["frequency"], p.xs(); _, c, per, _ = swings(y, pulses(y)[0]); u, i = np.unique(c, return_index=True); n = np.array([0, len(y)]); y = level(perform(y, u, per[i], n, n, lambda s: float(np.interp(s, t[h > 0], h[h > 0])) * 2 ** (shift / 12), []))
    sf.write(out, y, R, subtype="FLOAT"); print("before", show(d)); print("after ", show(describe(parselmouth.Sound(y, float(R)), text)))
