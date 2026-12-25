"""Polish yes/no and echo questions: the stressed syllable stays low, the last one jumps up (owner, 2026-12-25: "Słucham?" does not ask at all).
Usage: x BENCH clips -> learn/hand/{ask,ask2}: the scene "mine" with questions 1, 12, 47 done this way, ask2 jumps higher. x BENCH one mix ask|ask2"""
import shutil, sys
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.interpolate import PchipInterpolator
from abs_loop import words_of
from scene_full import T
from scene_hand import D, SRC, level, mix, nucleus
from score_hand import S
from waves import MED, spans, wave
Q = {1: 0, 12: 3, 47: 0}  # line: which word carries the question
UP = {"ask": 7., "ask2": 11.}


def ask(f, who, text, j, up, out, slow=1., start=None, low=-1.):
    M = parselmouth.Sound(str(f)).convert_to_mono(); W = words_of(text); wl = spans(M, " ".join(W), "ask"); g0, c0, gap, _, b0 = wave(M, MED[who, 1], *wl, raw=text)[:5]
    L, w = [], -1
    for ch, t, first in wl[1]:
        w += first
        if first: L.append([])
        L[w].append(t)
    n, more, last = nucleus(W[j]); a, b, z = wl[0][j][1], L[j][n], L[j][last]; z1 = min(wl[0][j][2], M.xmax - .02)
    v = next(k for k in range(last, len(W[j])) if W[j][k] in "aeiouyąęó"); z = max(L[j][v] - .02, b + .05)
    f = M.to_pitch_ac(time_step=.005, pitch_floor=70, pitch_ceiling=500); x, h = f.xs(), f.selected_array["frequency"]; z1 = float(x[(h > 0) & (x >= a) & (x <= z1)].max())  # the rise ends where the voice ends, not on "sz"
    if start is not None: a = float(x[(h > 0) & (x >= a)].min()); b = min(max(b, a + .05), z - .02)  # a high start must fall on a voiced sound
    z = min(z, z1 - .06); g = np.arange(0, M.xmax, .005); c = np.interp(g, g0, c0)
    y0 = np.interp(a, g, c) if start is None else start; base = min(float(np.interp(b, g0, b0)), 1.)
    line = PchipInterpolator([a - .001, b, z, z1], [y0, base + low, base + low + 1, base + up]); k = (g >= a) & (g <= z1 + .1); y = c.copy(); y[k] = line(np.minimum(g[k], z1))
    m = call(M, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax); hz = lambda st: MED[who, 1] * 2 ** (st / 12)
    for i in range(1, call(pt, "Get number of points") + 1):
        x = call(pt, "Get time from index", i)
        if not a <= x <= z1 + .1: call(new, "Add point", x, call(pt, "Get value at index", i))
    for x in np.arange(a, z1 + .1, .01): call(new, "Add point", float(x), float(hz(np.interp(x, g, y))))
    call([m, new], "Replace pitch tier")
    if slow > 1:  # room for the rise: the last vowel longer
        d = call("Create DurationTier", "d", 0, M.xmax)
        for x, v in ((z - .01, 1), (z, slow), (z1, slow), (z1 + .01, 1)): call(d, "Add point", float(x), v)
        call([m, d], "Replace duration tier")
    s = call(m, "Get resynthesis (overlap-add)"); s.values[:] *= level(M.values[0], M.sampling_frequency) / level(s.values[0], s.sampling_frequency)
    s.save(str(out), "WAV"); print(out.parent.name, text, "len %.2f -> %.2f" % (M.xmax, s.xmax), "low %.1f end %.1f" % (base + low, base + up), "rise over %.2f s" % ((z1 - z) * slow))


if __name__ == "__main__":
    if sys.argv[3] == "clips":
        for v, up in UP.items():
            shutil.copytree(D / "mine", D / v, dirs_exist_ok=True)
            for t in T:
                i = int(t[0])
                if i in Q: ask((SRC if i != 47 else D / "mine") / f"{i:04d}.wav", t[1], t[5], Q[i], up, D / v / f"{i:04d}.wav", 1.6 if i == 1 else 1.)
    else: mix(sys.argv[5])
