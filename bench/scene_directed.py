"""Lines directed one by one after the owner's notes (2026-12-25 20:30): several accents over the whole sentence instead of one sudden one, longer stressed
vowels, pauses put in or taken out. Usage: x BENCH clips K N -> learn/hand/{dir,dir2} (rest of the scene from "ask") | x BENCH one mix dir|dir2
line: hills {word#n: st above the blue line}, stretch {word#n: factor of its stressed vowel}, gaps {word#n: new silence after it, s}, flat [words said on one note], end"""
import shutil, sys
import numpy as np
import parselmouth
from parselmouth.praat import call
from abs_loop import words_of
from scene_ask import ask
from scene_full import T
from scene_hand import CAP, D, SRC, level, mix, nucleus, quiet_ends
from waves import MED, spans, wave
P = {
 0: ({"zmiana": 2.5, "powinna": 5.5, "pierwszego": 6.5, "lata": 3}, {"powinna": 1.5, "pierwszego": 1.5}, {}, [], -4),  # lecturing, a firm statement
 2: ({"ósma": 7, "jasno": 4.5}, {"ósma": 1.4}, {"no": 0}, ["no"], -3),  # "No już ósma" in one go
 3: ({"dużo": 5, "tego": 2.5, "dodatkowego": 4, "światła": 3.5}, {"dużo": 1.35}, {}, [], -3),
 12: ({"zostały": 4.5, "jakieś": 4.5}, {}, {}, [], None),
 14: ({"patrz": 4, "to": 2, "wciąż": 3.5, "pamiętamy": 5}, {}, {}, [], -4),
 15: ({"ja": 5, "nie": 3, "nawet": 4.5, "pamiętam": 4, "wyglądał": 4}, {"ja": 1.4, "nawet": 1.35, "wyglądał": 1.25}, {"nie": .2}, [], -3),
 16: ({"dżoni": 4, "zajmie": 3, "pięć": 5.5, "minut": 2.5}, {"pięć": 1.4}, {}, [], -4),
 17: ({"tak": 3, "pięć": 4.5, "minut": 2, "położenie": 2.5, "sześć": 6, "godzin": 3, "jazdy": 2, "obie": 4}, {"sześć": 1.5, "obie": 1.25}, {}, [], -4),
 18: ({"mama": 4, "pamiętać": 3, "tłuczemy": 4, "dwieście": 5.5, "wieś": 3, "ona": 6, "domu": 4.5}, {"dwieście": 1.25, "ona": 1.4}, {"wieś": .15}, [], -4),
 44: ({"wyskoczyłem": 6, "ciebie": 3, "drzewa": 4, "dziadek": 5, "wściekł": 6}, {"wyskoczyłem": 1.3}, {"drzewa": .15}, [], None),
 45: ({"pogroził": 4, "pięścią": 3, "krzyknął": 3, "chłopcze": 7, "będziesz": 3, "smażył": 6, "piekle": 7}, {"chłopcze": 1.35, "smażył": 1.25, "piekle": 1.3}, {"krzyknął": .45}, [], -5)}
P2 = {2: ({"ósma": 6, "jasno": 4}, {"no": 2.1, "ósma": 1.3}, {"no": .06}, ["no"], -3)}  # "Nooo... już ósma": long and on one note


def find(W, x):
    w, _, n = x.partition("#"); return [j for j, y in enumerate(W) if y == w][int(n or 0)]


def align(M, W):
    ws, le = spans(M, " ".join(W), "dir")[:2]; L = []
    for ch, t, first in le:
        if first: L.append([])
        L[-1].append(t)
    assert len(L) == len(W); return ws, L


def direct(M, who, text, hills, stretch, gaps, flat, end, out):
    W = words_of(text); sr = int(M.sampling_frequency); lv = level(M.values[0], sr); room = M.xmax
    for w, s in gaps.items():
        j = find(W, w); ws, L = align(M, W); x = M.values[0]; h = int(.005 * sr); e = np.convolve(x ** 2, np.ones(4 * h) / 4 / h, "same")
        a, b = int((L[j][-1] - .02) * sr), int((L[j + 1][0] + .03) * sr); q = a + int(np.argmin(e[a:b])); lo = e[q:q + 1].max() + e.max() * 1e-3
        i0 = i1 = q  # the silence around the quietest point
        while i0 > a and e[i0] < lo * 2: i0 -= 1
        while i1 < b and e[i1] < lo * 2: i1 += 1
        if w in flat: i0 -= int(.09 * sr)  # the voice yelps up at the very end of "no"
        y, z = x[:i0 + h].copy(), x[max(i1 - h, i0 + h):].copy(); y[-3 * h:] *= np.linspace(1, 0, 3 * h); z[:h] *= np.linspace(0, 1, h); print("  gap after", w, "%.2f -> %.2f s" % ((i1 - i0) / sr, s))
        M = parselmouth.Sound(np.r_[y, np.zeros(int(s * sr)), z], sr)
    ws, L = align(M, W); g0, c0, gap, _, b0 = wave(quiet_ends(M, MED[who, 1])[0], MED[who, 1], *(spans(M, " ".join(W), "dir")), raw=text)[:5]; g = np.arange(0, M.xmax, .005)
    c, b = np.interp(g, g0, c0), np.interp(g, g0, b0); keep, add, up = np.zeros((3, len(g))); at = lambda j: L[j][min(nucleus(W[j])[0], len(L[j]) - 1)]
    for w, h in hills.items():
        t = at(find(W, w)); u = np.where(abs(g - t) < .16, .5 + .5 * np.cos(np.pi * (g - t) / .16), 0); keep = np.maximum(keep, u); add = np.maximum(add, u * (h - np.interp(t, g, c - b)) * (h > np.interp(t, g, c - b))); up = np.maximum(up, u * h / 6)
    d = -(1 - keep) * .4 * (c - b) + add
    for w in flat:
        j = find(W, w); k = (g > ws[j][1] - .03) & (g < (L[j + 1][0] + .02 if j + 1 < len(L) else ws[j][2] + .03)); d[k] = np.median(b[k]) - c[k]
    if end is not None and nucleus(W[-1])[1]:
        t0 = L[-1][min(nucleus(W[-1])[2], len(L[-1]) - 1)]; k = g >= t0; d[k] = np.minimum(d[k], np.interp(g[k], [t0, g0[-1]], [np.interp(t0, g, c + d), b[np.searchsorted(g, min(g0[-1], g[-1]))] + end]) - c[k])
    d = np.convolve(np.pad(np.clip(d, -CAP, CAP), 4, "edge"), np.ones(9) / 9, "valid"); M = M.copy(); M.values[:] *= 10 ** (np.interp(M.xs(), g, 3 * up) / 20)
    m = call(M, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax)
    for k in range(1, call(pt, "Get number of points") + 1):
        x = call(pt, "Get time from index", k); call(new, "Add point", x, call(pt, "Get value at index", k) * 2 ** (np.interp(x, g, d) / 12))
    call([m, new], "Replace pitch tier")
    if stretch:
        dt = call("Create DurationTier", "d", 0, M.xmax)
        for t, f in sorted((at(find(W, w)), 1 + 2.4 * (f - 1)) for w, f in stretch.items()):
            for x, v in ((t - .07, 1), (t - .05, f), (t + .05, f), (t + .07, 1)): call(dt, "Add point", max(float(x), 0), v)
        call([m, dt], "Replace duration tier")
    s = call(m, "Get resynthesis (overlap-add)"); s.values[:] *= lv / level(s.values[0], sr); s.values[:] = np.clip(s.values, -.99, .99); s.save(str(out), "WAV")
    print(out.parent.name, text[:40], "len %.2f -> %.2f" % (room, s.xmax), "shift %.1f %.1f" % (d.min(), d.max()), "accents at", {w: round(float(at(find(W, w))), 2) for w in hills})


def clips(k, n):
    import torch; torch.set_num_threads(1); jobs = [(v, i, p) for v in ("dir", "dir2") for i, p in (P | (P2 if v == "dir2" else {})).items()] + [("dir", 1, None), ("dir2", 1, None)]
    tt = {int(t[0]): t for t in T}
    for v, i, p in jobs[k::n]:
        t = tt[i]; o = D / v / f"{i:04d}.wav"
        if i == 1: ask(SRC / "0001.wav", t[1], t[5], 0, 9, o, 1.7, start=6, low=-3); continue
        direct(parselmouth.Sound(str(SRC / f"{i:04d}.wav")).convert_to_mono(), t[1], t[5], *p, o)
        if i == 12: ask(o, t[1], t[5], 3, 8, o, 1.3, low=-2)


if __name__ == "__main__":
    if sys.argv[3] == "prep": [shutil.copytree(D / "ask", D / v, dirs_exist_ok=True) for v in ("dir", "dir2")]
    elif sys.argv[3] == "clips": clips(int(sys.argv[4]), int(sys.argv[5]))
    else: mix(sys.argv[5])
