"""The rule of a command, put on a raw take (the owner, 2026-12-30: the shouted take is not commanding; use the stress tools we have). Usage: (venv/od) x BENCH RAW.wav OUT.wav TEXT VERBS(comma separated) [shift=-3 loud=5 long=1.3 call=keep|fall]
Rule: the first verb is the highest; the next verb falls INSIDE its stressed syllable; what follows steps down; the LAST word gets an accent of its own: up again on its opening, then down through the stressed syllable to the lowest point at the very end. The name called before the verbs stays as the generator said it (keep) or falls (fall).
shift = all of it higher or lower, st | loud = dB on the first verb | long = its length, times. Everything in ONE pass, before Sidon.
Heard 01:00 on the first version (scene_notes heights): "cza" kept the generator's own RISE (189 -> 256 Hz) because the heights were tied to a detected vowel shorter than the sounding syllable; shifting in a second pass brought defects in "Hanka". So here a syllable reaches from its vowel to the end of its voice."""
import sys
from pathlib import Path
A = sys.argv[3:]; sys.argv = [*sys.argv[:3], "none"]
import numpy as np, parselmouth, soundfile as sf, torch
from scipy.interpolate import PchipInterpolator
from scipy.signal import resample_poly
from auto_stress import Sound, nucleus, words_of
from detect import describe
from repair_film import R, level, perform, pulses, swings


def track(x):
    p = parselmouth.Sound(x, float(R)).to_pitch_ac(time_step=.005, pitch_floor=65., pitch_ceiling=600.); h = p.selected_array["frequency"].copy(); m = np.median(h[h > 0]); h[(h > m * 1.8) | (h < m / 2.6)] = 0; return p.xs(), h  # noise of "sz" passes for a very high tone


def reach(S, t, h):  # every syllable: from its vowel to the end of its voice (gaps up to 15 ms allowed), at most to the next vowel
    o = []
    for q, (a, b) in enumerate(S.vow):
        stop = S.t[S.vow[q + 1][0]] if q + 1 < len(S.vow) else t[-1]; k = np.flatnonzero((t >= S.t[a] - .01) & (t < stop) & (h > 0))
        if not len(k): o.append((S.t[a], S.t[b])); continue
        j = 0
        while j + 1 < len(k) and k[j + 1] - k[j] <= 4: j += 1
        o.append((t[k[0]], t[k[j]]))
    return o


def plan(S, W, verbs, call):
    v = [W.index(w) for w in verbs]; first, last = min(v), len(W) - 1; note = []; hit = lambda r: r[3] == nucleus(W[r[0]])[0]; seen = {}
    for r in S.syl:
        w = r[0]; before = not hit(r) and not seen.get(w); seen[w] = seen.get(w) or hit(r)
        if w < first: note.append(None if call == "keep" else [4., 5., 3.5] if hit(r) else [1., -1.5, -4.])
        elif w == first: note.append([5.5, 6., 4.] if hit(r) else [3.])
        elif w in v: note.append([5., 3., 0.] if hit(r) else [2.] if before else [-1., -1.5])
        elif w == last: note.append([1.5, 1., -2.5] if hit(r) else [2., 2.5] if before else [-5., -7., -9.])
        else: note.append([-1.])
    return note


if __name__ == "__main__":
    torch.set_num_threads(1); raw, out, text, verbs = A[0], Path(A[1]), A[2], A[3].split(","); opt = dict(shift="0", loud="0", long="1", call="keep") | dict(a.split("=") for a in A[4:]); shift, loud, long = (float(opt[k]) for k in ("shift", "loud", "long"))
    x, sr = sf.read(raw); x = level(resample_poly(x, R, sr)); M = parselmouth.Sound(x, float(R)); describe(M, text); W = words_of(text); S = Sound(M, "X", W); t, h = track(x); st = 12 * np.log2(np.maximum(h, 1)); mid = float(np.median(st[h > 0])); E = reach(S, t, h); note = plan(S, W, verbs, opt["call"]); X, Y = [], []
    for (a, b), n in zip(E, note):
        if n is None: k = (t >= a) & (t <= b) & (h > 0); X += list(t[k]); Y += list(st[k] - mid); continue
        p = [.5] if len(n) == 1 else np.linspace(0, 1, len(n)); X += [a + (b - a) * u for u in p]; Y += n
    keep = [i for i in range(len(X)) if X[i] > max(X[:i], default=-1) + .002]; X, Y = np.array(X)[keep], np.array(Y)[keep]; F = PchipInterpolator(X, Y); f = lambda s: 2 ** ((mid + shift + float(F(np.clip(s, X[0], X[-1])))) / 12)
    a, b = E[next(q for q, r in enumerate(S.syl) if r[0] == W.index(verbs[0]))]; g = np.arange(len(x)) / R; x = x * 10 ** (np.interp(g, [a - .03, a, b, b + .03], [0, 1, 1, 0]) * loud / 20)
    s0, s1 = int(a * R), int(b * R); src = np.array([0, s0, s1, len(x)]); dst = np.array([0, s0, s0 + int((s1 - s0) * long), len(x) + int((s1 - s0) * (long - 1))]); _, c, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(c, return_index=True)
    y = level(perform(x, u, per[i], src, dst, lambda s: f(np.interp(s * R, dst, src) / R), [])); out.parent.mkdir(parents=True, exist_ok=True); sf.write(out, y, R, subtype="FLOAT"); T, H = track(y); new = lambda s: float(np.interp(s * R, src, dst)) / R; say = []
    for r, (a, b), n in zip(S.syl, E, note):  # what really came out, start > end of every sounding syllable
        for q, T_, H_ in ((0, t, h), (1, T, H)):
            c, d = (new(a), new(b)) if q else (a, b); z = H_[(T_ >= c) & (T_ <= d)]; z = z[z > 0]; k = max(len(z) // 4, 1); say.append(f"{r[2]} {np.median(z[:k]):.0f}>{np.median(z[-k:]):.0f}" if len(z) and not q else f"-> {np.median(z[:k]):.0f}>{np.median(z[-k:]):.0f} |" if len(z) else "? |")
    print(out.stem, " ".join(say))
