"""Can the agent notice an audio defect without the owner's ear? (the owner, 2026-12-29 23:04: "you do not seem to hear the trills, the glitches, the loss of high tones; on another voice we may meet glitches you will not notice")
measure(file, text) -> numbers, each the worst place in the clip, with the syllable. Usage: (venv/od) x BENCH K N -> part K of N of the exam, one JSON line per clip.
jump  = biggest change of pitch in 20 ms inside a loud voiced stretch, st | climb = biggest rise of pitch inside one vowel, st | long = longest vowel against the clip's middle one, times (last syllable of the clip left out)
hole  = longest near-silence inside a word, s (a "t" or "k" has .05-.09) | cut = loudness of the last 40 ms against the loudest, dB | rough = how badly one vibration repeats the one before, worst vowel (repair_breaks.py) | top = 8-16 kHz against 1-4 kHz, dB
EXAM: the clips of the evening (one voice) set the limits; the clips from the film (other voices, verdicts of 24-28 December) are only the test."""
import json, re, sys
from pathlib import Path
B = Path(sys.argv[2]); K, N = int(sys.argv[3]), int(sys.argv[4]); sys.argv = sys.argv[:3] + ["none"]
import numpy as np, parselmouth, soundfile as sf, torch
from scipy.signal import resample_poly
from auto_stress import Sound, T, words_of
from repair_breaks import R, level, uneven
from robot_actress import LINES
from waves import MED
L = B / "listen"; V = B / "learn/verdicts"
# 1 = the owner heard a defect of the sound or of the melody inside a word (what he wrote), 0 = praised or no such defect named
TUNE = [("pauzy/1-p1_sidon", 0, "HankaA, paAnicza"), ("pauzy/1-p2_sidon", 0, "HankaA, paAnicza"), ("pauzy/1-v1b_sidon", 0, "paAnicza"), ("pauzy/2-p1_sidon", 1, "toOk"), ("pauzy/2-p2_sidon", 1, "toOk"), ("pauzy/4-p1_sidon", 5, "pogotowie-e"), ("pauzy/4-p2_sidon", 5, "pogotowie-e"),
        ("wersja1/2-v0_sidon", 1, "cut off"), ("wersja1/2-v1b_sidon", 1, "cut off"), ("film/3-film_sidon", 2, "toOo"), ("film/1-film_sidon", 0, "breaks"),
        ("pauzy2/1-q1_sidon", 0, ""), ("pauzy2/2-q1_sidon", 1, ""), ("pauzy2/2-q2_sidon", 1, ""), ("pauzy2/3-q1_sidon", 2, ""), ("pauzy2/4-q1_sidon", 5, ""), ("wersja1/3-v1b_sidon", 2, ""), ("pauzy2/1-her", 0, ""), ("pauzy2/2-her", 1, ""), ("pauzy2/3-her", 2, ""), ("pauzy2/4-her", 5, "")]
TEST = [("0028-auto-round1", "siuebie"), ("0031-auto-round1", "wydajemy rough"), ("0041-auto-round1", "sensuuu"), ("0053-53-auto-as-heard", "jhestes okhropny"), ("0026-auto", "bylo buzzes")] + [(v, "") for v in ("0000-gold", "0002-gold", "0012-gold", "0015-gold", "0044-gold", "0045-gold", "0028-auto-round4", "0031-auto-round4", "0037-auto-round4", "0041-auto-round4", "0004-auto", "0023-auto", "0039-auto", "0040-auto")]


def measure(f, text):
    x, r = sf.read(f); x = x if x.ndim == 1 else x.mean(1); M = parselmouth.Sound(x, float(r)); p = M.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.); h, st, t = p.selected_array["frequency"], p.selected_array["strength"], p.xs(); MED["X", 1] = float(np.median(h[h > 0])); W = words_of(text); S = Sound(M, "X", W)
    n = r // 100; m = len(x) // n; e = 10 * np.log10((x[:m * n].reshape(m, n) ** 2).mean(1) + 1e-12); e -= np.percentile(e, 95); lo = np.interp(t, (np.arange(m) + .5) / 100, e); H = np.where((h > 0) & (lo > -20), 12 * np.log2(np.maximum(h, 1)), np.nan)
    vow = [(S.t[a], S.t[b], W[r_[0]] + ":" + r_[2]) for r_, (a, b) in zip(S.syl, S.vow)]; near = lambda u: min(vow, key=lambda v: abs((v[0] + v[1]) / 2 - u))[2]; out = {}
    d = abs(H[2:] - H[:-2]); d[np.isnan(d) | np.isnan(H[1:-1])] = 0; k = int(d.argmax()); out["jump"] = (round(float(d[k]), 1), near(t[k + 1]))
    c = []
    for a, b, w in vow:
        z = H[(t >= a) & (t <= b)]; z = z[~np.isnan(z)]; c.append((round(float((z - np.minimum.accumulate(z)).max()), 1) if len(z) > 4 else 0., w))
    out["climb"] = max(c); D = np.array([b - a for a, b, _ in vow]); k = int(D[:-1].argmax()) if len(D) > 1 else 0; out["long"] = (round(float(D[k] / np.median(D)), 1), vow[k][2], round(float(D[k]), 2)); q = []
    for (s0, s1), (v0, v1) in zip(zip(S.syl, S.syl[1:]), zip(vow, vow[1:])):
        if s0[0] != s1[0]: continue
        i, j = int(v0[0] * 100), int(v1[1] * 100); run = best = 0
        for v in e[i:j] < -30: run = run + 1 if v else 0; best = max(best, run)
        q.append((best / 100, v0[2]))
    out["hole"] = max(q) if q else (0., ""); g = e[-4:]; out["cut"] = round(float(g.max() - e.max())); y = level(resample_poly(x, R, r)); u, l = uneven(y); w = []
    for a, b, s in vow:
        z = u[int(a * 200):int(b * 200) + 1][l[int(a * 200):int(b * 200) + 1] > l.max() - 22]
        if len(z) > 5: w.append((round(float(np.convolve(z, np.ones(6) / 6, "valid").max())), s))
    out["rough"] = max(w); P = np.abs(np.fft.rfft(y)) ** 2; f_ = np.fft.rfftfreq(len(y), 1 / R); z = lambda a, b: 10 * np.log10(P[(f_ >= a) & (f_ < b)].sum() + 1e-9); out["top"] = round(float(z(8000, 16000) - z(1000, 4000))); return out


if __name__ == "__main__":
    torch.set_num_threads(1); J = [("tune", L / f"{f}.wav", LINES[n][2], h) for f, n, h in TUNE] + [("test", V / f"{f}.wav", next(t[5] for t in T if int(t[0]) == int(f[:4])), h) for f, h in TEST]
    for s, f, text, h in J[K::N]:
        try: print(json.dumps(dict(set=s, clip=f.parent.name + "/" + f.stem, heard=h, **measure(f, text)), ensure_ascii=False), flush=True)
        except Exception as e: print("FAILED", f.name, repr(e)[:200], flush=True)
