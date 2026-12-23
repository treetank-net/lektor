"""Emphasis by hand (owner, 2026-12-23 23:55 and 24th 00:07): hills of pitch and loudness on chosen vowels, a fall on the last syllable.
Usage: hills.py x BENCH -> listen/fale/gorki.html"""
import html
import numpy as np
import parselmouth
from parselmouth.praat import call
from abs_loop import words_of
from waves import B, MED, O, slopes, spans, stroke_stats, strokes, svg, wave
own = lambda i: B / f"learn/owner/curves-20261223/{i:04d}-good.wav"
# hill = (word, letter, which one, st); version = (name, lift st, hills, loudness dB, (word, letter) where the last fall starts, st at the end)
H55 = [(1, "a", 0, 3), (1, "u", 0, 6), (4, "e", 0, 6)]; H56 = [(0, "i", 0, 3), (2, "e", 0, 6)]; H10 = [(0, "o", 0, 4), (2, "e", 0, 6), (4, "o", 0, 4)]
take = lambda n: B / f"learn/{n}.wav"  # 56: the old clip only slid down, the owner asked for one that is easier to shape (00:27)
# owner, 00:32: IDĄ is the only hill, then falling; a small one on CIE at most. Points = (word, letter, which, st), the last one is the end of the line
# 00:33: a smaller fall. 00:34: that fall is good but not dramatic: the stress on "i", a few hills above the straight line
ida = lambda i, a, po, c, cie, end=0: [(0, "i", 0, i), (0, "ą", 0, a), (1, "o", 0, po), (2, "c", 0, c), (2, "e", 0, cie), end]
IDA = [("sam zjazd (poprzednia)", "points", ida(8, 8.5, 4.5, 4, 3), 3, None, 0), ("górki: duża na „i”, mniejsza na „cie”", "points", ida(11, 5, 3.5, 3, 6), 4, None, 0),
       ("trzy górki: „i”, „po”, „cie”", "points", ida(11, 4.5, 6.5, 2.5, 6), 4, None, 0), ("trzy górki, bardziej dramatycznie", "points", ida(14, 4.5, 7.5, 2, 8.5), 5, None, 0)]
L = [("56a", "S1", take("one/vc-out/0056-one-0"), "Idą po ciebie.", "IDĄ po ciebie: ujęcie spokojne i wolniejsze", .15, IDA),
     ("56b", "S1", take("full/vc-out/0056-mix-3"), "Idą po ciebie.", "IDĄ po ciebie: ujęcie wysokie", .12, IDA),
     ("56c", "S1", take("full/vc-out/0056-mix-2"), "Idą po ciebie.", "IDĄ po ciebie: trzecie ujęcie", .13, IDA + [("mniejszy zjazd i mała górka na „cie” (ta prawie idealna)", "points", ida(8, 8.5, 4, 4.4, 5), 3, None, 0)]),
     (55, "S0", None, "Przestań. Zachowujesz się jak dziecko.", "PRZEstań. ZAchoWUjesz się jak DZIECko.", .17, [
        ("o 3 półtony wyżej (ta, której słuchałeś)", 3, H55, 3, None, 0), ("to samo, „-ko” opada tak, jak narysowałeś", 3, H55, 3, (4, "k"), -2),
        ("to samo, „-ko” opada jeszcze niżej", 3, H55, 3, (4, "k"), -5)]),
     (60, "S0", None, "Dżoni!", "Twój rysunek: w górę i w dół", .17, [("poprzednia", "draw", (5, 11, 4), 0, None, 0), ("stromsza, jak u aktora", "draw", (6, 14, 1), 0, None, 0), ("najbardziej stroma", "draw", (3, 15, -2), 0, None, 0)]),
     (10, "S0", own(10), "Ona nie zniesie takiej drogi.", "Ona nie ZNIEsie takiej DROgi: górki na „o”, „znie”, „dro”", .16, [
         ("górki", 0, H10, 3, (4, "g"), -7), ("mocniejsze górki", 1, [(a, b, c, 1.5 * d) for a, b, c, d in H10], 4, (4, "g"), -7)])]
out = ""


def breathy(s, much):
    """Mixes in the same speech whispered: noise shaped by the voice's own spectrum. much = whisper against voice, 1 = equal in level."""
    x = s.resample(24000); lpc = call(x, "To LPC (burg)", 26, .025, .005, 50)
    nz = parselmouth.Sound(np.random.default_rng(0).normal(0, .1, x.values.shape), 24000, x.x1 - .5 * x.dx); w = call([lpc, nz], "Filter", "yes")
    w = call(w, "Filter (stop Hann band)", 0, 300, 100); n = min(w.values.shape[1], x.values.shape[1]); w, v = w.values[0, :n], x.values[0, :n]
    k = np.ones(480) / 480; lv = lambda a: np.sqrt(np.convolve(a ** 2, k, "same") + 1e-10); w = w / lv(w) * lv(v)
    return parselmouth.Sound((v + much * w) / (1 + much), 24000)


def hnr(s, w):  # voice against noise in dB, median over loud voiced moments; lower = more breath
    h = s.to_harmonicity_cc(.01, 75); i = s.to_intensity(100, .01); t = h.xs(); a = np.array([i.get_value(x) or 0 for x in t]); k = (t > w[0][1]) & (t < w[-1][2]); a = np.nan_to_num(a)
    k &= (a > a[k].max() - 15) & (h.values[0] > -100); return float(np.median(h.values[0][k]))


for i, who, f, text, title, half, V in L:
    M = parselmouth.Sound(str(f or B / f"learn/one/pick/{i:04d}.wav")).convert_to_mono(); wl = spans(M, " ".join(words_of(text)), f"{i}-1")
    Q0 = wave(M, MED[who, 1], *wl, raw=text); g0, c0 = Q0[:2]; g = np.arange(0, M.xmax, .01); word, W = -1, []
    for ch, t, first in wl[1]:
        word += first; W.append((word, ch, t))
    at = lambda w, ch, n=0: [t for k, c, t in W if k == w and c == ch][n]
    c = f'<div><button onclick="p(\'{str(i)[:2]}-0.wav\')">▶ aktor</button></div>'
    for n, (nm, lift, hl, gain, end, low, *br) in enumerate([("to ujęcie bez zmian" if "56" in str(i) else "my teraz", 0, [], 0, None, 0)] + V):
        up = np.zeros(len(g)); w0, w1 = wl[0][0], wl[0][-1]
        if lift == "draw":
            d = np.interp(g, g0, np.interp(g0, [g0[0], (g0[0] + g0[-1]) / 2, g0[-1]], hl) - c0)
        elif lift == "points":
            from scipy.interpolate import PchipInterpolator
            T_ = [at(a, b, k) for a, b, k, _ in hl[:-1]] + [g0[-1]]; Y = [v[3] for v in hl[:-1]] + [hl[-1]]
            d = np.interp(g, g0, PchipInterpolator([g0[0] - .02] + T_, [Y[0] - 1] + Y)(g0) - c0)
            hi = np.interp(g, g0, c0) + d - np.interp(g, [g0[0], g0[-1]], [6, Y[-1]]); up = np.clip(hi / max(hi.max(), .1), 0, 1)  # louder where it stands above the line
        else:
            soft = np.clip((g - at(0, "ń")) / .1, 0, 1) if i == 55 else 1  # the first word of 55 has its own good hill already
            U = [(np.where(abs(g - at(a, b, k)) < half, .5 + .5 * np.cos(np.pi * (g - at(a, b, k)) / half), 0), st) for a, b, k, st in hl]
            d = lift * soft * np.ones(len(g)) + (np.max([u * st for u, st in U], 0) if U else 0); up = np.max([u for u, _ in U], 0) if U else up
            if end:  # the last syllable goes down to `low` in a straight line
                t0 = at(*end); y0 = np.interp(t0, g0, c0) + np.interp(t0, g, d); k = g >= t0
                d[k] = np.interp(g[k], [t0, g0[-1]], [y0, low]) - np.interp(g[k], g0, c0)
        s = M
        if n:
            m = call(M, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax)
            for k in range(1, call(pt, "Get number of points") + 1):
                x = call(pt, "Get time from index", k); hz = call(pt, "Get value at index", k)
                if end and x >= at(*end) or lift in ("draw", "points"): hz = MED[who, 1] * 2 ** (np.interp(x, g0, c0) / 12)  # creaky ends: from the smooth wave, not from the raw slips
                call(new, "Add point", x, hz * 2 ** (np.interp(x, g, d) / 12))
            call([m, new], "Replace pitch tier"); s = call(m, "Get resynthesis (overlap-add)"); s.values[:] *= 10 ** (np.interp(s.xs(), g, gain * up) / 20)
        if br: s = breathy(s, br[0])
        y = s.values[0]; fn = f"gorki-{i}-{n}.wav"; parselmouth.Sound(.8 * y / np.abs(y).max(), s.sampling_frequency).save(str(O / fn), "WAV")
        c1 = c0 + np.interp(g0, g, d); k = Q0[2] < .03; b, S = slopes(g0[k], c1[k], np.ones(k.sum()), g0, wl[0], text)  # the hills are drawn from what was added, not measured again
        q = (g0, c1, Q0[2], 0, b, float(np.ptp(np.percentile((c1 - b)[k], [5, 95]))), 0, S); z = stroke_stats(strokes(*q[:3]))
        print(i, nm, "voice/noise dB", round(hnr(s, wl[0]), 1), {a: round(float(v), 1) for a, v in z.items()}, "off", round(q[5], 1), "shift", round(d.min(), 1), round(d.max(), 1))
        cap = f"załamania: {z['bends']:.1f}/s · stromość: {z['steep']:.0f} półtonów/s · odchylenie od niebieskiej: {q[5]:.0f}".replace(".", ",")
        c += f"<div><button onclick=\"p('{fn}')\">▶ {html.escape(nm)}</button>{svg(q, wl, wl[0][-1][2] + .12, 'aeiouyąęó')}<small>{cap}</small></div>"
    out += f"<section><h2>{i}. {html.escape(title)}</h2><div class='g'>{c}</div></section>"
P = (O / "index.html").read_text(); head = P[:P.index("<h1>")].replace("Fale melodii", "Górki")
(O / "gorki.html").write_text(head + f"<h1>Górki</h1>{out}" + P[P.index("<script>"):])
