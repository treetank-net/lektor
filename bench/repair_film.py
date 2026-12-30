"""The film's method in full (the owner, 2026-12-29 21:05: repair_notes.py had no lengthening and hardly any melody). Usage: (venv/od) x BENCH make 0|1|2|4 -> out/repair/{film,film14}/N.wav | x BENCH page -> listen/film
Melody: up to three heights in every vowel (start, middle, end), against her own middle, put on the clip's own middle; film14 = 1.4 times her movement; at most 9 st.
Rhythm: every vowel as long as hers (.6 to 1.8 of its own length), consonants untouched, her pauses put in between words. Cuts at the same point of every vibration.
Printed, clip before -> after, at the vowels: likeness of the melody to hers (correlation), its size against hers (1 = the same), likeness of the vowel lengths."""
from psola_marks import *
from scipy.interpolate import PchipInterpolator
V = "aąeęioóuy"; Q3 = (.15, .5, .85)


def notes(x24, text):
    """per vowel: start, end, three heights (st, nan = no voice), last letter of a word?; and the gaps between words"""
    T, F = pitch(x24); st = 12 * np.log2(F); out = []; L = letters(x24, text)
    for w, t in zip(["".join(c for c in q.lower() if c.isalpha()) for q in text.split()], L):
        for i, c in enumerate(w):
            if c in V and not (c == "i" and i + 1 < len(w) and w[i + 1] in V):
                a, b = t[i], max(t[i + 1], t[i] + .04); h = [(lambda k: np.median(st[k]) if k.any() else np.nan)(abs(T - (a + p * (b - a))) < max(.2 * (b - a), .012)) for p in Q3]; out.append((a, b, h, w[:i] + c.upper() + w[i + 1:]))
    return out, [(p[-1], q[0]) for p, q in zip(L, L[1:])]


def hiss(x, back, plain):
    """The voiceless sound where it is played slower: by short grains, so that "s" keeps its height (read slowly it would sink); elsewhere the plain copy."""
    N = len(back); slow = np.gradient(back) < .97
    if not slow.any(): return plain
    L = int(.012 * R); h = L // 2; win = np.hanning(L + 2)[1:-1]; y, w = np.zeros(N + L), np.zeros(N + L); r = np.random.default_rng(1)
    for o in range(0, N - 1, h):
        if not slow[max(o - L, 0):o + L].any(): continue
        c = int(np.clip(back[o] - h + r.integers(-L // 6, L // 6 + 1), 0, len(x) - L)); y[o:o + L] += x[c:c + L] * win; w[o:o + L] += win ** 2
    m = np.convolve(slow, np.hanning(97) / np.hanning(97).sum(), "same").clip(0, 1); return m * y[:N] / np.sqrt(np.maximum(w[:N], .3)) + (1 - m) * plain


def perform(x, marks, per, src, dst, f, mute):
    """x played along the map src -> dst (samples), voice by whole vibrations at the pitch f(output time), the rest copied; mute = output stretches of silence"""
    N = int(dst[-1]); g = np.arange(N); back = np.interp(g, dst, src); out, w, v = np.zeros(N), np.zeros(N), np.zeros(len(x))
    for m, p in zip(marks, per): v[max(int((m - p) * R), 0):int((m + p) * R)] = 1
    v = fftconvolve(v, np.hanning(241) / np.hanning(241).sum(), "same").clip(0, 1); cuts = np.flatnonzero(np.diff(marks) > .0165) + 1
    for M, Q in zip(np.split(marks, cuts), np.split(per, cuts)):
        if len(M) < 3: continue
        o, stop = np.interp(M[0] * R, src, dst), np.interp((M[-1] + Q[-1] * .5) * R, src, dst)
        while o <= stop:
            i = int(np.argmin(abs(M * R - back[min(int(o), N - 1)]))); h = int(Q[i] * R); c = int(round(M[i] * R)); a = np.arange(-h, h + 1); k = (c + a >= 0) & (c + a < len(x)) & (int(o) + a >= 0) & (int(o) + a < N); q = np.hanning(2 * h + 3)[1:-1][k]; out[int(o) + a[k]] += x[c + a[k]] * q; w[int(o) + a[k]] += q; o += R / f(o / R)
    vv = v[np.minimum(back.astype(int), len(x) - 1)]; y = out / np.maximum(w, .35) * vv + hiss(x, back, x[np.minimum(np.round(back).astype(int), len(x) - 1)]) * (1 - vv); e = np.ones(N)
    for a, b in mute: e[a:b] = 0
    return y * fftconvolve(e, np.hanning(481) / np.hanning(481).sum(), "same").clip(0, 1)


def like(a, b):
    H = [np.array([v[2] for v in q]).ravel() for q in (a, b)]; k = ~np.isnan(H[0]) & ~np.isnan(H[1]); p, q = (h[k] - np.median(h[k]) for h in H); D = [np.log([v[1] - v[0] for v in z]) for z in (a, b)]; return "melody %.2f size %.2f length %.2f" % (np.corrcoef(p, q)[0, 1], np.std(p) / np.std(q), np.corrcoef(*D)[0, 1])


if __name__ == "__main__" and sys.argv[3] == "make":
    torch.set_num_threads(1); n = int(sys.argv[4]); s = LINES[n][2]; x = sf.read(O / f"best/{n}.wav")[0]; y = resample_poly(sf.read(O / f"her/{n}.wav")[0], 1, 2); q = resample_poly(x, 1, 2); (a, ga), (b, gb) = notes(q, s), notes(y, s); A, H = np.array([v[2] for v in a]), np.array([v[2] for v in b]); ma, mh = np.nanmedian(A), np.nanmedian(H)
    P2 = [(0, 1.)]; ev = [("v", v[0], v[1], float(np.clip((u[1] - u[0]) / (v[1] - v[0]), .6, 1.8))) for u, v in zip(b, a)] + [("p", g[1], g[1], max((h[1] - h[0]) - max(g[1] - g[0], 0), 0)) for g, h in zip(ga, gb) if (h[1] - h[0]) - max(g[1] - g[0], 0) > .05]; src, dst, mute = [0], [0], []
    for kind, u, v, r in sorted(ev, key=lambda e: (e[1], e[0] == "v")):
        u, v = max(int(u * R), src[-1] + 1), int(v * R); dst.append(dst[-1] + u - src[-1]); src.append(u)
        if kind == "p": m = int(r * R); mute.append((dst[-1], dst[-1] + m)); src.append(u + 1); dst.append(dst[-1] + m)
        elif v > u: src.append(v); dst.append(dst[-1] + int((v - u) * r))
    dst.append(dst[-1] + len(x) - src[-1]); src.append(len(x)); T, F = pitch(q); base = 12 * np.log2(F); ok, m, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(m, return_index=True); per = per[i]; go = lambda t: float(np.interp(t * R, src, dst)) / R; back = lambda t: float(np.interp(t * R, dst, src)) / R
    print(n + 1, "before:", like(a, b), "| pauses put in", [round((q - p) / R, 2) for p, q in mute], "| vowel lengths x", " ".join(f"{v[3]}{e[3]:.1f}" for v, e in zip(a, [e for e in ev if e[0] == "v"])))
    for name, g in (("film", 1.), ("film14", 1.4)):
        X, D = [], []
        for v, hh in zip(a, H):
            for p, h in zip(Q3, hh):
                t = v[0] + p * (v[1] - v[0])
                if not np.isnan(h): X.append(t); D.append(float(np.clip(ma + g * (h - mh) - np.interp(t, T, base), -9, 9)))
        X = np.maximum.accumulate(np.array(X) + np.arange(len(X)) * 1e-4); f = PchipInterpolator(np.r_[-.01, X, max(len(x) / R, X[-1]) + .01], np.r_[D[0], D, D[-1]]); z = perform(x, u, per, np.array(src), np.array(dst), lambda t: 2 ** ((np.interp(back(t), T, base) + float(f(min(back(t), len(x) / R)))) / 12), mute); (O / name).mkdir(exist_ok=True); z = level(z); sf.write(O / name / f"{n}.wav", z, R, subtype="FLOAT"); print(n + 1, name, "after:", like(notes(resample_poly(z, 1, 2), s)[0], b), "%.2f s, hers %.2f" % (len(z) / R, len(y) / SR))
if __name__ == "__main__" and sys.argv[3] == "page":
    L = B / "listen/film"; L.mkdir(parents=True, exist_ok=True); h = ""; W = (("her", "aktorka"), ("best_sidon", "generator z własną melodią"), ("film_sidon", "jej melodia, wydłużenia i pauzy"), ("film14_sidon", "to samo, melodia 1,4 raza mocniejsza"))
    for i, n in enumerate([0, 1, 2, 4], 1):
        h += f"<h2>{i}. {LINES[n][2]}</h2>"
        for k, t in W: x = level(sf.read(O / k / f"{n}.wav")[0]); assert abs(x).max() < 1; sf.write(L / f"{i}-{k}.wav", x, R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Pełna metoda z filmu</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Pełna metoda z filmu: melodia, wydłużenia, pauzy</h1><p>Czy słychać teraz jej sposób mówienia i czy głos jest przy tym czysty?</p>{h}""")
