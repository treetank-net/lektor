"""Choose among takes of one line of hers: how much voice (HNR of voiced frames, share of "okropny" with voice) and is the "r" Polish (F3 minimum, Hz: an English r pulls it down;
the aligner's evidence for r against l / w, higher = clearer). Usage: x BENCH TEXT FILE..."""
import sys
from pathlib import Path
import numpy as np, parselmouth
from r_check import one
from abs_loop import words_of
from scene_directed import align
text = sys.argv[3]; W = words_of(text)
for f in sys.argv[4:]:
    M = parselmouth.Sound(f).convert_to_mono(); L = align(M, W)[1]; a = L[-1][0] - .03; b = min(M.xmax, L[-1][-1] + .1); h = M.to_harmonicity_cc(.01, 120); P = M.to_pitch_ac(.005, 60.01, pitch_ceiling=516)
    t = np.arange(L[0][0], b, .01); v = np.array([P.get_value_at_time(x) for x in t]); z = np.array([h.get_value(x) for x in t]); k = v == v; o = t >= a
    r = one(("x-f", f, text))[1][-1]  # the r of the last word
    print("%-34s %.2f s HNR %4.1f dB  voiced last word %.2f | r: evidence %5.1f F3 min %s" % (f[-34:], M.xmax, np.median(z[k]), k[o].mean(), r[1], r[2] and round(r[2])), flush=True)
