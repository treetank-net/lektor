"""Where the sounds really are: letters from the aligner next to loudness, voice, harmonicity and formants every 10 ms, to read borders by eye. Usage: x BENCH line [from to]"""
import sys
import numpy as np
import parselmouth
from abs_loop import words_of
from scene_directed import align
from scene_full import T
from scene_notes import source
from waves import MED


def table(M, who, W, a, b):
    L = align(M, W)[1]; le = sorted((t, ch) for w, l in zip(W, L) for t, ch in zip(l, w)); top = (2.6 if who == "S1" else 2.) * MED[who, 1]
    p = M.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=top); I = M.to_intensity(150, .005); F = M.to_formant_burg(.005, 5, 5500, .025); sr = int(M.sampling_frequency); x = M.values[0]
    for t in np.arange(a, min(b, M.xmax - .03), .01):
        s = x[max(0, int((t - .012) * sr)):int((t + .012) * sr)]; P = np.abs(np.fft.rfft(s * np.hanning(len(s)), 4096)) ** 2; f = np.fft.rfftfreq(4096, 1 / sr); d = lambda l, h: 10 * np.log10(P[(f >= l) & (f < h)].sum() + 1e-9)
        h = p.get_value_at_time(t); print("%.2f %4s %3.0f dB low %3.0f mid %3.0f hiss %3.0f F1 %4.0f F2 %4.0f  %s" % (t, "-" if h != h else "%.0f" % h, I.get_value(t), d(60, 500), d(600, 1200), d(3500, 7500), F.get_value_at_time(1, t), F.get_value_at_time(2, t), " ".join(c for u, c in le if t - .005 <= u < t + .005)))


if __name__ == "__main__":
    i = int(sys.argv[3]); t = next(t for t in T if int(t[0]) == i); a, b = (float(v) for v in sys.argv[4:6]) if len(sys.argv) > 5 else (0, 99); table(source(i, t[5]), t[1], words_of(t[5]), a, b)
