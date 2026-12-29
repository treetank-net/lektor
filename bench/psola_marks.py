"""Does the melody tool cut the voice at the same point of every vibration? (the owner, 2026-12-29 20:35). Usage: (venv/od) x BENCH 0|1|2|4 -> out/repair/marks/N.wav, 48 kHz
Praat's cuts against the nearest strongest swing of the same vibration: spread of the distance in % of one period (0 = always the same point).
Then our own cutting: every cut moved to that swing, with the side (up or down) fixed for the whole clip, windows of two periods, sum of windows evened out. Melody = the actress's, as in repair_melody.py, on the chosen take."""
from repair_melody import *


def swings(x, t):
    """cut moments moved to the strongest swing within 40 % of a period; one side for the whole clip"""
    y = band(x, 60, 1200); per = np.minimum(np.r_[np.diff(t), .02], np.r_[.02, np.diff(t)]); seg = lambda i, s: (lambda a: a + int(np.argmax(s * y[a:int((t[i] + .4 * per[i]) * R) + 1])))(max(int((t[i] - .4 * per[i]) * R), 0)); ok = [i for i in range(len(t)) if per[i] < .0165]
    side = max((1, -1), key=lambda s: np.sum([s * y[seg(i, s)] for i in ok])); return np.array(ok), np.array([seg(i, side) for i in ok]) / R, per[ok], side
def spread(d): return float(np.percentile(d, 84) - np.percentile(d, 16)) / 2


def glue(x, marks, per, f):
    """overlap-add at the new spacing; f(t) = wanted pitch. Moments without voice are copied as they are."""
    n = len(x); out, w = np.zeros(n), np.zeros(n); voiced = np.zeros(n); lone = np.array(per)
    for m, p in zip(marks, lone): voiced[max(int((m - p) * R), 0):int((m + p) * R)] = 1
    voiced = fftconvolve(voiced, np.hanning(241) / np.hanning(241).sum(), "same").clip(0, 1)
    cuts = np.flatnonzero(np.diff(marks) > .0165) + 1
    for M, Q in zip(np.split(marks, cuts), np.split(lone, cuts)):
        if len(M) < 3: continue
        t = M[0]
        while t <= M[-1] + Q[-1] * .5:
            i = int(np.argmin(abs(M - t))); h = int(Q[i] * R); c, o = int(M[i] * R), int(t * R); a = np.arange(-h, h + 1); k = (c + a >= 0) & (c + a < n) & (o + a >= 0) & (o + a < n); q = np.hanning(2 * h + 3)[1:-1][k]; out[o + a[k]] += x[c + a[k]] * q; w[o + a[k]] += q; t += 1 / f(t)
    return out / np.maximum(w, .35) * voiced + x * (1 - voiced)


if __name__ == "__main__":
    torch.set_num_threads(1); n = int(sys.argv[3]); s = LINES[n][2]; x = sf.read(O / f"best/{n}.wav")[0]; y = resample_poly(sf.read(O / f"her/{n}.wav")[0], 1, 2); q = resample_poly(x, 1, 2); t = pulses(x)[0]; ok, m, per, side = swings(x, t); d = 100 * (m - t[ok]) / per; print(n + 1, "side", side, "cuts", len(ok), "| Praat's cuts off the swing: middle %.0f %%, spread %.0f %%; more than 15 %% off the middle: %.0f %% of cuts" % (np.median(d), spread(d), 100 * np.mean(abs(d - np.median(d)) > 15)))
    A, Z = np.concatenate(letters(q, s)), np.concatenate(letters(y, s)); a, b = np.r_[0, A, len(x) / R], np.r_[0, Z, len(y) / SR]; k = np.r_[True, np.diff(a) > .01]; a, b = a[k], np.maximum.accumulate(b[k]); T, F = pitch(y); u, i = np.unique(m, return_index=True); (O / "marks").mkdir(exist_ok=True); z = glue(x, u, per[i], lambda v: np.interp(np.interp(v, a, b), T, F)); sf.write(O / f"marks/{n}.wav", level(z), R, subtype="FLOAT"); print(n + 1, "pitch from hers %.1f st" % away(resample_poly(z, 1, 2), y, s))
