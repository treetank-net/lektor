"""The clone given the actress's own timing and melody, and what still differs. Usage: (venv/od) x BENCH -> adds a third version to listen/robot_aktorka and prints the comparison
Clone and actress are matched in time by the sound (DTW on 26 bands, 10 ms); the clone is then stretched and its pitch replaced by hers with PSOLA (Praat). PSOLA leaves marks of its own: the control is the actress put through it with her own pitch.
Comparison on the matched frames, clone against actress, both at equal loudness: level per band (mean of dB, + = the clone has more; pulls everything down where the clone is quieter in dips, use robot_bands.py for levels); how much each band moves from frame to frame (ratio, under 1 = smoother than she is); clean tone (hnr, dB)."""
import sys
from pathlib import Path
import numpy as np, parselmouth as P, soundfile as sf
from parselmouth.praat import call
from anger_ref import SR, level
from robot_actress import B, L, LINES, W, cut
BANDS = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000), (8000, 11000)]


def spec(x, n=720, h=240): w = np.hanning(n); x = np.r_[np.zeros(n // 2), x, np.zeros(n // 2)]; return np.abs(np.array([np.fft.rfft(x[i:i + n] * w) for i in range(0, len(x) - n, h)])) ** 2
def bands(S, edges): q = np.linspace(0, SR / 2, S.shape[1]); return 10 * np.log10(np.array([S[:, (q >= a) & (q < b)].mean(1) for a, b in edges]).T + 1e-9)


def dtw(X, Y):
    """For every frame of X the frame of Y; steps (1,1), (1,2), (2,1), so no stretch over two times."""
    D = ((X[:, None] - Y[None]) ** 2).mean(2); n, m = D.shape; A = np.full((n + 2, m + 2), np.inf); A[2, 2] = D[0, 0]; T = np.zeros((n + 2, m + 2), int); S = ((1, 1), (1, 2), (2, 1))
    for f in range(12): A[2 + f, 2] = D[f, 0]; A[2, 2 + f] = D[0, f]  # either may start a little later
    for i in range(1, n):
        for j in range(1, m):
            c = [A[i + 2 - a, j + 2 - b] + D[i, j] * (a + b) / 2 for a, b in S]; k = int(np.argmin(c))
            if c[k] < A[i + 2, j + 2]: A[i + 2, j + 2] = c[k]; T[i + 2, j + 2] = k + 1
    e = [(A[i + 2, m + 1] / (i + m), i, m - 1) for i in range(n - 12, n)] + [(A[n + 1, j + 2] / (n + j), n - 1, j) for j in range(m - 12, m)]; _, i, j = min(e); path = []
    while True:
        path.append((i, j)); k = T[i + 2, j + 2]
        if not k: break
        i, j = i - S[k - 1][0], j - S[k - 1][1]
    return np.array(path[::-1])


def pitch(x):
    p = P.Sound(x, float(SR)).to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=600.); f = p.selected_array["frequency"]; t = p.xs(); k = f > 0; k &= abs(12 * np.log2(np.maximum(f, 1) / np.median(f[k]))) < 9; return t[k], f[k]


def put(x, path, y):
    """x with the timing and pitch of y; path = matched frames (x, y)."""
    a = np.arange(path[0][0], path[-1][0] + 1, 8); b = np.interp(a, path[:, 0], path[:, 1]); a, b = a * .01, b * .01; m = call(P.Sound(x, float(SR)), "To Manipulation", .01, 75, 600); T, F = pitch(y); d = call("Create DurationTier", "d", 0, len(x) / SR); tier = call("Create PitchTier", "p", 0, len(x) / SR)
    for u, v, p, q in zip(a, a[1:], b, b[1:]): r = float(np.clip((q - p) / (v - u), .4, 2.5)); call(d, "Add point", float(u + .001), r); call(d, "Add point", float(v - .001), r)
    for t in np.arange(a[0], a[-1], .01): call(tier, "Add point", float(t), float(np.interp(np.interp(t, a, b), T, F)))
    call([tier, m], "Replace pitch tier"); call([d, m], "Replace duration tier"); return call(m, "Get resynthesis (overlap-add)").values[0]


hnr = lambda x: (lambda h: float(np.median(h[h > -100])))(P.Sound(x, float(SR)).to_harmonicity_cc(time_step=.01, minimum_pitch=75.).values[0])
E40 = [(a, a * 1.19) for a in 120 * 1.19 ** np.arange(25)]
if __name__ == "__main__":
    R, M, Hn = [], [], []; h = ""
    for n, (a, t, s) in enumerate(LINES):
        y, x = level(cut(a, t)[1]), level(sf.read(W / f"out/{n}.wav")[0]); f = lambda v: (lambda Z: (Z - Z.mean(0)) / (Z.std(0) + 1e-6))(np.maximum(bands(spec(v), E40), -60)); p = dtw(f(x), f(y)); z = level(put(x, p, y)); c = level(put(y, np.c_[np.arange(len(y) // 240)] * [1, 1], y))
        sf.write(L / f"{n + 1}-melodia.wav", z, SR); sf.write(L / f"{n + 1}-kontrola.wav", c, SR); X, Y = bands(spec(x), BANDS)[p[:, 0]], bands(spec(y), BANDS)[p[:, 1]]; loud = Y.max(1) > Y.max() - 35; R.append((X - Y)[loud].mean(0)); mv = lambda Z: np.abs(np.diff(bands(spec(Z), BANDS), axis=0))[10:-10].mean(0); M.append(mv(x) / mv(y)); Hn.append((hnr(x), hnr(y)))
        T1, F1 = pitch(z); T2, F2 = pitch(y); g = np.abs(12 * np.log2(np.interp(T1 + 0, T2, F2) / F1)); print(f"{n + 1} matched {len(p)} frames; pitch of the third version against hers: middle error {np.median(g):.1f} st; hnr clone {Hn[-1][0]:.1f} actress {Hn[-1][1]:.1f}")
        h += f"<h2>{n + 1}. {s}</h2>" + "".join(f"<p>{name}</p><audio controls preload='none' src='{n + 1}-{k}.wav'></audio>" for k, name in (("aktorka", "aktorka"), ("robot", "robot"), ("melodia", "robot z melodią i tempem aktorki")))
    print("band kHz        " + "  ".join(f"{a / 1000:g}-{b / 1000:g}" for a, b in BANDS)); print("level, dB       ", np.round(np.mean(R, 0), 1), "\n  each line     ", *[np.round(r, 0).astype(int).tolist() for r in R]); print("movement, ratio ", np.round(np.mean(M, 0), 2)); print("hnr clone / actress", np.round(np.mean(Hn, 0), 1))
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot i aktorka</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Robot i aktorka</h1><p>Ta sama kwestia i głośność. Trzecia wersja to robot, któremu nałożyłem melodię i tempo aktorki.</p>{h}<h2>Kontrola</h2><p>Aktorka przepuszczona przez to samo narzędzie, którym nakładam melodię (kwestia 1). Jeśli tu coś słychać, to wina narzędzia, nie robota.</p><audio controls preload='none' src='1-kontrola.wav'></audio>""")
