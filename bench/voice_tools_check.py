"""Our own voice_tools.py against parselmouth on real clips: how far apart are the numbers, does the ordered melody come out, is the sound as clean.
Usage (venv/od, from bench/): voice_tools_check.py WAV... [--out DIR]   --out = also write both resynthesised versions there, to listen to.

OPTIONAL, for developers only: this script alone needs praat-parselmouth, which is GPL-3 and not a part of lektor (`pip install praat-parselmouth`). The program never imports this file.
It uses the installed package as a black box. Differences are ours minus Praat's; `usual` = the median over clips, `worst` = the worst clip. Lower = closer, 0 = the same number."""
import sys, time
from pathlib import Path
import numpy as np
import parselmouth
from parselmouth.praat import call as praat
import voice_tools

ROWS, CLOCK = {}, dict(praat=0., ours=0.)
def note(k, v): ROWS.setdefault(k, []).append(float(v))
def timed(who, f, *a, **k): t = time.time(); r = f(*a, **k); CLOCK[who] += time.time() - t; return r
def st(a, b): return 12 * np.log2(a / b)


def numbers(f):
    a, b = parselmouth.Sound(str(f)).convert_to_mono(), voice_tools.Sound(str(f)).convert_to_mono(); both = lambda g: (timed("praat", g, a), timed("ours", g, b))
    for name, k in (("pitch 75-500, 10 ms", dict(time_step=.01, pitch_floor=75., pitch_ceiling=500.)), ("pitch 60-600, 5 ms", dict(time_step=.005, pitch_floor=60., pitch_ceiling=600.)), ("pitch of pitch_track (voicing .10)", dict(time_step=.01, pitch_floor=70., pitch_ceiling=500., voicing_threshold=.1, silence_threshold=.02))):
        p, q = both(lambda s: s.to_pitch_ac(**k)); note(name + ": other number of frames", p.nx != q.nx)
        if p.nx != q.nx: continue
        x, y = p.selected_array["frequency"], q.selected_array["frequency"]; v = (x > 0) & (y > 0); d = abs(st(y[v], x[v])) if v.any() else np.zeros(1)
        note(name + ": frames which disagree on voice, %", 100 * np.mean((x > 0) != (y > 0))); note(name + ": median difference, st", np.median(d)); note(name + ": 95th percentile, st", np.percentile(d, 95)); note(name + ": octave slips, % of frames", 100 * np.mean(d > 6))
    for name, g in (("harmonicity cc", lambda s: s.to_harmonicity_cc(time_step=.01, minimum_pitch=75.)), ("harmonicity cc, 3 periods", lambda s: s.to_harmonicity_cc(.01, 75., .1, 3.)), ("harmonicity ac", lambda s: s.to_harmonicity_ac(time_step=.01, minimum_pitch=65.))):
        x, y = (h.values[0] for h in both(g)); v = (x > -100) & (y > -100); note(name + ": frames which disagree on voice, %", 100 * np.mean((x > -100) != (y > -100)))
        if v.any(): note(name + ": median difference, dB", np.median(abs(x - y)[v])); note(name + ": 95th percentile, dB", np.percentile(abs(x - y)[v], 95)); note(name + ": median of the clip, dB", np.median(y[y > -100]) - np.median(x[x > -100]))
    x, y = (i.values[0] for i in both(lambda s: s.to_intensity(minimum_pitch=100., time_step=.01))); v = x > x.max() - 50; note("intensity: median difference, dB", np.median(abs(x - y)[v])); note("intensity: largest in frames up to 50 dB under the top, dB", abs(x - y)[v].max())
    p = a.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.); T = p.xs()[p.selected_array["frequency"] > 0]; F, G = both(lambda s: s.to_formant_burg(time_step=.005, max_number_of_formants=5, maximum_formant=5000., window_length=.025))
    for j in (1, 2, 3):
        d = np.array([abs(F.get_value_at_time(j, t) - G.get_value_at_time(j, t)) for t in T]); d = d[d == d]
        if len(d): note(f"formant F{j} in the voiced: median difference, Hz", np.median(d)); note(f"formant F{j} in the voiced: 95th percentile, Hz", np.percentile(d, 95))
    P = timed("praat", praat, a, "To PointProcess (periodic, cc)", 65, 500); Q = timed("ours", voice_tools.call, b, "To PointProcess (periodic, cc)", 65, 500); t = np.array([praat(P, "Get time from index", i + 1) for i in range(praat(P, "Get number of points"))])
    if len(t) > 9 and len(Q.t) > 9:
        note("pulses: number of them, %", 100 * (len(Q.t) / len(t) - 1)); d = np.array([abs(Q.t - u).min() for u in t]); note("pulses: farther than .5 ms from Praat's, %", 100 * np.mean(d > 5e-4)); j = ("Get jitter (local)", 0, 0, .0001, .02, 1.3); s = ("Get shimmer (local)", 0, 0, .0001, .02, 1.3, 1.6)
        note("jitter: difference, points of %", 100 * (voice_tools.call(Q, *j) - praat(P, *j))); note("shimmer: difference, points of %", 100 * (voice_tools.call([b, Q], *s) - praat([a, P], *s)))
    x, y = (s.values[0] for s in both(lambda s: s.resample(16000))); note("resampling to 16 kHz: error against the sound, %", 100 * np.sqrt(np.mean((x - y) ** 2) / np.mean(x ** 2)) if len(x) == len(y) else 100)


ORDERS = dict(same=(lambda t, h: h, None), wave=(lambda t, h: h * 2 ** (4 * np.sin(2 * np.pi * t / .6) / 12), None), up=(lambda t, h: h * 2 ** .25, None), down=(lambda t, h: h * 2 ** (-4 / 12), None), slower=(lambda t, h: h, ((0, 1), (.3, 1), (.301, 1.35), (.7, 1.35), (.701, 1))), faster=(lambda t, h: h, ((0, .8),)))


def resynth(lib, call, f, order):  # -> sound, times and pitches ordered
    s = lib.Sound(str(f)).convert_to_mono(); m = call(s, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, s.xmax); T, H = [], []; melody, tempo = ORDERS[order]
    for k in range(1, call(pt, "Get number of points") + 1): t, h = call(pt, "Get time from index", k), call(pt, "Get value at index", k); T.append(t); H.append(float(melody(t, h))); call(new, "Add point", t, H[-1])
    call([m, new], "Replace pitch tier")
    if tempo: d = call("Create DurationTier", "d", 0, s.xmax); [call(d, "Add point", float(a), float(b)) for a, b in tempo]; call([m, d], "Replace duration tier")
    return call(m, "Get resynthesis (overlap-add)"), np.array(T), np.array(H), s.xmax


def judge(z, T, H, dur, tempo):  # every result is measured by parselmouth, ours too: melody against the order, and how clean the voice is
    s = parselmouth.Sound(z.values[0], z.sampling_frequency); p = s.to_pitch_ac(time_step=.005, pitch_floor=60., pitch_ceiling=600.); h, t = p.selected_array["frequency"], p.xs(); u = np.linspace(0, dur, 20001); v = np.interp(u, *zip(*tempo)) if tempo else np.ones(len(u)); U = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(u))]; t = np.interp(t, U, u)
    near = np.array([abs(T - q).min() for q in t]) < .006; k = near & (h > 0); d = abs(st(h[k], np.interp(t[k], T, H))); n = s.to_harmonicity_cc(.01, 75.).values[0]; q = praat(s, "To PointProcess (periodic, cc)", 65, 500)
    return [np.median(d), np.percentile(d, 95), 100 * np.mean(d > 6), 100 * np.mean(h[near] > 0), np.median(n[n > -100]), 100 * praat(q, "Get jitter (local)", 0, 0, .0001, .02, 1.3), 100 * praat([s, q], "Get shimmer (local)", 0, 0, .0001, .02, 1.3, 1.6), 1000 * abs(z.xmax - U[-1])]


def gender(lib, call, f, timbre, pitch):  # Change gender as voice_match.shift does it -> sound, wanted middle pitch
    s = lib.Sound(str(f)).convert_to_mono(); q = s.to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"]; m = float(np.median(q[q > 0])) * 2 ** (pitch / 12); return call(s, "Change gender", 60, 500, 2 ** (timbre / 12), m, 1., 1.), m


def main(F, out):
    F = [f for f in F if (parselmouth.Sound(str(f)).to_pitch_ac(pitch_floor=75.).selected_array["frequency"] > 0).sum() > 15]; print(len(F), "clips with enough voice")
    for f in F: numbers(f)
    print(f"\n{'':66}usual    worst")
    for k, v in ROWS.items(): print(f"{k:62}{np.median(np.abs(v)):9.4f}{np.max(np.abs(v)):9.4f}")
    print("measuring time, s: Praat %.1f, ours %.1f" % (CLOCK["praat"], CLOCK["ours"])); head = ("off st", "95% st", "octave%", "voiced%", "HNR dB", "jitter%", "shimm.%", "length ms"); print("\nresynthesis, means over clips (off = measured pitch against the ordered one; HNR higher = cleaner, jitter and shimmer lower = cleaner)\n" + " " * 22 + "".join(f"{h:>10}" for h in head) + "   time s")
    for o in ORDERS:
        for who, lib, call in (("praat", parselmouth, praat), ("ours", voice_tools, voice_tools.call)):
            R = []; w = 0
            for f in F:
                t = time.time(); z, T, H, dur = resynth(lib, call, f, o); w += time.time() - t; R.append(judge(z, T, H, dur, ORDERS[o][1])); out and z.save(str(out / f"{f.parent.parent.name[:8]}-{f.stem}-{o}-{who}.wav"), "WAV")
            print(f"{o:12}{who:10}" + "".join(f"{x:10.3f}" for x in np.nanmean(R, 0)) + f"{w:9.1f}")
    print("\nchange gender, means over clips: middle pitch off the wanted one (st), F1-F3 moved by (st, wanted in brackets), HNR dB, shimmer %, length ms")
    for timbre, pitch in ((0, 0), (1, 2), (-1, -2)):
        for who, lib, call in (("praat", parselmouth, praat), ("ours", voice_tools, voice_tools.call)):
            R = []
            for f in F:
                z, m = gender(lib, call, f, timbre, pitch); s = parselmouth.Sound(z.values[0], z.sampling_frequency); x = parselmouth.Sound(str(f)).convert_to_mono(); q = s.to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"]; n = s.to_harmonicity_cc(.01, 75.).values[0]; u = praat(s, "To PointProcess (periodic, cc)", 65, 500); v = []
                A, B = (g.to_formant_burg(time_step=.01, maximum_formant=5000.) for g in (x, s)); p = x.to_pitch_ac(time_step=.01, pitch_floor=60., pitch_ceiling=500.); T = p.xs()[p.selected_array["frequency"] > 0]
                for j in (1, 2, 3): v.append(12 * np.log2(np.nanmedian([B.get_value_at_time(j, t) for t in T]) / np.nanmedian([A.get_value_at_time(j, t) for t in T])))
                R.append([abs(st(np.median(q[q > 0]), m)), np.mean(v), np.median(n[n > -100]), 100 * praat([s, u], "Get shimmer (local)", 0, 0, .0001, .02, 1.3, 1.6), 1000 * abs(s.xmax - x.xmax)])
            r = np.nanmean(R, 0); print(f"pitch {pitch:+d}, timbre {timbre:+d}  {who:8}{r[0]:8.3f}{r[1]:8.2f} ({timbre:+d}){r[2]:8.2f}{r[3]:8.2f}{r[4]:8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]; o = None
    if "--out" in a: i = a.index("--out"); o = Path(a[i + 1]); o.mkdir(parents=True, exist_ok=True); del a[i:i + 2]
    main([Path(x) for x in a], o) if a else print(__doc__)
