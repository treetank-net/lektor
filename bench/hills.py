"""Emphasis by hand (owner, 23:55, line 55): hills of pitch and loudness on chosen vowels. Usage: hills.py x BENCH -> listen/fale/gorki.html"""
import html
import numpy as np
import parselmouth
from parselmouth.praat import call
from abs_loop import words_of
from pitch_track import track
from waves import B, MED, O, spans, stroke_stats, strokes, svg, wave
TEXT = "Przestań. Zachowujesz się jak dziecko."
M = parselmouth.Sound(str(B / "learn/one/pick/0055.wav")).convert_to_mono(); med = MED["S0", 1]
wl = spans(M, " ".join(words_of(TEXT)), "55-1"); ls = wl[1]
word, W = -1, []
for ch, t, first in ls:
    word += first; W.append((word, ch, t))
at = lambda w, ch, n=0: [t for k, c, t in W if k == w and c == ch][n]
ZA, WU, DZ = at(1, "a"), at(1, "u"), at(4, "e"); print("letters", [(c, round(t, 2)) for _, c, t in W])
t, hz, db = track(M, 3 * med); h = M.to_harmonicity_cc(time_step=.01, minimum_pitch=70)
print("around the u:", [(round(x, 2), round(float(f)), round(float(d)), round(h.get_value(x) or -200)) for x, f, d in zip(t, hz, db) if abs(x - WU) < .07])


Q0 = wave(M, med, *wl)


def hills(peaks, lift, gain, half=.17):
    g = np.arange(0, M.xmax, .01); up = lambda a: np.where(abs(g - a) < half, .5 + .5 * np.cos(np.pi * (g - a) / half), 0)
    d = lift * np.clip((g - at(0, "ń")) / .1, 0, 1) + np.max([st * up(a) for a, st in peaks], 0)
    m = call(M, "To Manipulation", .01, 70, 700); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax)
    for k in range(1, call(pt, "Get number of points") + 1):
        x = call(pt, "Get time from index", k); call(new, "Add point", x, call(pt, "Get value at index", k) * 2 ** (np.interp(x, g, d) / 12))
    call([m, new], "Replace pitch tier"); s = call(m, "Get resynthesis (overlap-add)")
    e = gain * np.max([up(a) for a, _ in peaks], 0)
    s.values[:] *= 10 ** (np.interp(s.xs(), g, e) / 20)
    return s, np.interp(Q0[0], g, d)


V = [("my, bez zmian", (M, 0)), ("górki: ZA, WU, DZIEC", hills([(ZA, 3), (WU, 6), (DZ, 6)], 0, 3)),
     ("górki i wszystko po „przestań” o 3 półtony wyżej", hills([(ZA, 3), (WU, 6), (DZ, 6)], 3, 3)),
     ("mocniejsze górki", hills([(ZA, 5), (WU, 9), (DZ, 9)], 1, 5))]
c = '<div><button onclick="p(\'55-0.wav\')">▶ aktor</button></div>'
for n, (nm, (s, d)) in enumerate(V):
    y = s.values[0]; parselmouth.Sound(.8 * y / np.abs(y).max(), s.sampling_frequency).save(str(O / f"gorki-{n}.wav"), "WAV")
    g = Q0[0]; c2 = Q0[1] + d  # drawn from our own measured wave plus the hills added: measuring the creaky "-ko" again gave false octaves
    A = np.cos(np.pi * np.outer((g - g[0]) / (g[-1] - g[0]), np.arange(5))); q = (g, c2, Q0[2], 0, A @ np.linalg.lstsq(A, c2, rcond=None)[0], 0, Q0[6] + float(np.mean(d)))
    z = stroke_stats(strokes(*q[:3])); print(nm, {k: round(float(v), 1) for k, v in z.items()}, "height", round(q[6], 1))
    c += f"<div><button onclick=\"p('gorki-{n}.wav')\">▶ {html.escape(nm)}</button>{svg(q, wl, wl[0][-1][2] + .12, 'aeiouyąęó')}<small>{f'załamania: {z['bends']:.1f}/s · stromość: {z['steep']:.0f} półtonów/s'.replace('.', ',')}</small></div>"
P = (O / "index.html").read_text(); head = P[:P.index("<h1>")].replace("Fale melodii", "Górki")
(O / "gorki.html").write_text(head + f"<h1>Górki: PRZEstań. ZAchoWUjesz się jak DZIECko.</h1><div class='g'>{c}</div>" + P[P.index("<script>"):])
