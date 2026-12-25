"""Lines written out like notes, syllable by syllable, as ONE flowing line (owner, 2026-12-25 21:07: the hills jumped, tones were too high; stress also by
slowing down, by a pause, by the fall AFTER the stressed syllable). Usage: x BENCH clips -> learn/hand/{note,note2} (the rest from "dir") | x BENCH one mix note|note2
Notation: syllable:height in st from the character's usual voice; a>b>c = moves inside the syllable; *1.3 = that much longer; /0.25 = pause of 0.25 s after the word,
/0.25@1.48 = the same, cut at 1.48 s of the clip (words that run together), /0.27~0.64 = join 0.27 s straight to 0.64 s.
The clip keeps its own fine movement: only its course from syllable to syllable is replaced."""
import json, shutil, sys
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.interpolate import PchipInterpolator
from abs_loop import words_of
from pl_syl import pl_syllables
import scene_full
from scene_directed import align
from scene_full import B, T
from scene_hand import D, SRC, level
from waves import MED
VOW, CAP = "aeiouyąęó", 7.
N = {
 0: "zmia:3 na:2 cza:2.5 su:1 po:1.5 win:4.5*1.2 na:-3 być:-1*1.15 pier:.5 wsze:2.5*1.15 go:-1 dnia:-.5 la:-1.5*1.2 ta:-5",
 2: "no:0 /.27~.645 już:1*1.7 ó:2.5 sma:.5*1.5 a:-1 wciąż:2 jest:0 ja:-1*1.15 sno:-5",
 12: "zo:1 sta:4.5*1.15 ły:3 je:2 szcze:1 ja:0 kieś:-2 cu:-1 kier:.5 ki:5",
 14: "patrz:3 na:1 to:-2 /.25 wciąż:2 pa:0 mię:-1 ta:-2*1.25 my:-5",
 15: "ja:3*1.4 nie:1>-5*1.6 /.35@.385 ja:1 na:3.5*1.2 wet:1 nie:1 pa:1 mię:2 tam:0 jak:-.5 on:-.5 wy:-1 glą:0*1.15 dał:-4",
 16: "dżo:5 ni:5 to:1 zaj:2 mie:.5 pięć:2.5 mi:2*1.35 nut:-4*1.35",
 17: "tak:4 pięć:3 mi:3.5*1.2 nut:1*1.2 na:0 po:0 ło:1 że:2 nie:1 wień:2 ca:-1 i:0 sześć:2 go:2.5*1.35 dzin:0*1.35 ja:1 zdy:-.5 o:1 bie:0 stro:-1 ny:-4",
 44: "wy:1 sko:3 czy:6.5*1.2 łem:2 na:0 cie:4 bie:0 zza:0 drze:4*1.15 wa:-3*1.3 /.3@1.48 a:1*1.9 dzia:4.5*1.25 dek:0 się:1 wściekł:5>-4*1.7",
 45: "po:0 gro:3 ził:1 mi:0 pię:2.5 ścią:0 i:0 krzy:2 knął:-1 /.4 chło:6*1.3 pcze:-2 bę:1>4.5*1.35 dziesz:-1 się:0 sma:0 żył:0 pie:1>5*1.5 kle:-4"}
N2 = {2: "no:1.5>-1>-2.5>-2>0*2.6 /.27~.645 już:1.5*1.7 ó:4 sma:-1.5*1.3 a:-2 wciąż:1 jest:-.5 ja:-1*1.15 sno:-5"}
AT = {"15": 49.0, "44": 222.25, "45": 226.3, "47": 230.85}  # later starts, so the pauses fit


def parse(s):
    """-> [[syllable, [heights], stretch, pause after or None]]"""
    out = []
    for x in s.split():
        if x[0] == "/": out[-1][3] = x[1:]; continue
        y, v = x.split(":"); v, _, f = v.partition("*"); out.append([y, [float(q) for q in v.split(">")], float(f or 1), None])
    return out


def cut(M, s):
    """Cut or join at times given by hand."""
    sr = int(M.sampling_frequency); x = M.values[0]
    if "~" in s:
        a, b = (int(float(v) * sr) for v in s.split("~")); h = int(.03 * sr); w = np.linspace(0, 1, h); return parselmouth.Sound(np.r_[x[:a - h], x[a - h:a] * np.sqrt(1 - w) + x[b:b + h] * np.sqrt(w), x[b + h:]], sr)
    n, a = s.split("@"); a, h = int(float(a) * sr), int(.012 * sr); y, z = x[:a].copy(), x[a:].copy(); y[-2 * h:] *= np.linspace(1, 0, 2 * h); z[:h] *= np.linspace(0, 1, h); return parselmouth.Sound(np.r_[y, np.zeros(int(float(n) * sr)), z], sr)


def pause(M, L, j, s, trim):
    """Silence of s seconds between word j and the next one, cut at the quietest point between them."""
    sr = int(M.sampling_frequency); x = M.values[0]; h = int(.005 * sr); e = np.convolve(x ** 2, np.ones(4 * h) / 4 / h, "same")
    a, b = int((L[j][-1] - .01) * sr), int((L[j + 1][0] + .03) * sr); q = a + int(np.argmin(e[a:b])); lo = e[q] + e.max() * 1e-3; i0 = i1 = q
    while i0 > a and e[i0] < 2 * lo: i0 -= 1
    while i1 < b and e[i1] < 2 * lo: i1 += 1
    if trim: i0 -= int(.09 * sr)
    y, z = x[:i0 + h].copy(), x[max(i1 - h, i0 + h):].copy(); y[-3 * h:] *= np.linspace(1, 0, 3 * h); z[:h] *= np.linspace(0, 1, h)
    return parselmouth.Sound(np.r_[y, np.zeros(int(s * sr)), z], sr)


def play(M, who, text, notes, out, fix=None, dur=(), ends=None, slow=1., ceil=None, ref=None):
    """fix = {(word, letter): time} corrects the aligner by hand; dur = [(from, to, stretch)] on top of the notes, for single sounds, in the clip's own time;
    ends = {syllable number: time} where its melody ends, if earlier than the syllable; slow = the whole line that much longer;
    ceil = highest pitch of this clip, times its median: a "d" read an octave up makes the voice rough."""
    W, R, med, sr = words_of(text), parse(notes), MED[who, 1], int(M.sampling_frequency); lv = level(M.values[0], sr)
    P = []  # word, letter of the vowel, first letter
    for j, w in enumerate(W):
        k = 0
        for y in pl_syllables(w):
            v = [a for a, ch in enumerate(y) if ch in VOW]
            if v: P.append((j, k + v[-1], k, y))
            k += len(y)
    assert [p[3] for p in P] == [r[0] for r in R], ([p[3] for p in P], [r[0] for r in R])
    for p, r in reversed(list(zip(P, R))):
        if r[3] is not None: M = cut(M, r[3]) if set(r[3]) & set("@~") else pause(M, align(M, W)[1], p[0], float(r[3]), False)
    ws, L = align(M, W); [L[j].__setitem__(n, t) for (j, n), t in (fix or {}).items()]; top = (2.6 if who == "S1" else 2.) * med  # noise in "ści", "pie" was read as 470-575 Hz and came out as a shriek
    if ceil: q = M.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=top).selected_array["frequency"]; top = min(top, ceil * float(np.median(q[q > 0])))
    f0 = M.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=top); t0, h0 = f0.xs(), f0.selected_array["frequency"]; k = h0 > 0; t0, h0 = t0[k], 12 * np.log2(h0[k] / med)
    h1 = np.array([np.median(h0[np.abs(t0 - t) < .05]) for t in t0]); k = np.abs(h0 - h1) < 4; g = np.arange(0, M.xmax, .005); c = np.interp(g, t0[k], np.array([h0[k][np.abs(t0[k] - t) < .025].mean() for t in t0[k]]))
    tv = [L[j][n] for j, n, _, _ in P]; ts = [L[j][n] for j, _, n, _ in P]; e = [min(b, a + .45) for a, b in zip(ts, ts[1:] + [max(t0[-1], tv[-1] + .08)])]
    X, Y, e0 = [], [], e; e = [(ends or {}).get(i, v) for i, v in enumerate(e)]
    for t, a, b, r in zip(tv, ts, e, R):
        X += [t] if len(r[1]) == 1 else list(np.linspace(max(t - .05, a), max(b - .02, t + .04), len(r[1]))); Y += r[1]
    for i in range(1, len(X)): X[i] = max(X[i], X[i - 1] + .02)
    X, Y = np.array(X), np.array(Y); own = np.array([np.median(c[np.abs(g - x) < .03]) if (np.abs(g - x) < .03).any() else np.interp(x, g, c) for x in X])
    if np.isnan(Y).any():  # the note "nan": the melody stays as it was, in this clip or in `ref`, another version of it with the same timing
        q = (ref or M).to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=top if who == "S1" else 2.6 * med); a, b = q.xs(), q.selected_array["frequency"]; a, b = a[b > 0], 12 * np.log2(b[b > 0] / med)
        Y = np.where(np.isnan(Y), [np.median(b[np.abs(a - x) < .03]) if (np.abs(a - x) < .03).any() else np.interp(x, a, b) for x in X], Y)
    x = np.arange(0, M.xmax, .005); f = lambda V: PchipInterpolator(np.r_[-.01, X, max(M.xmax, X[-1] + .01) + .01], np.r_[V[0], V, V[-1]])(x); d = np.clip(f(Y) - f(own), -CAP, CAP)
    m = call(M, "To Manipulation", .005, 60, top)
    pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax); lost = 0
    for k in range(1, call(pt, "Get number of points") + 1):
        t, hz = call(pt, "Get time from index", k), call(pt, "Get value at index", k); st = 12 * np.log2(hz / med); s0 = np.interp(t, g, c)
        if abs(st - s0) > 4: st = s0; lost += 1  # a slip of the tracker: take the smooth melody
        call(new, "Add point", t, med * 2 ** ((st + np.interp(t, x, d)) / 12))
    call([m, new], "Replace pitch tier"); dt = call("Create DurationTier", "d", 0, M.xmax); n = 0
    for a, b, r in zip(ts, e0, R):
        if r[2] != 1:
            for q, v in ((a, 1), (a + .015, r[2]), (b - .015, r[2]), (b, 1)): call(dt, "Add point", max(float(q), 1e-4), v * slow); n += 1
    for a, b, v in dur:
        for q, u in ((a, 1), (a + .004, v), (b - .004, v), (b, 1)): call(dt, "Add point", float(q), u * slow); n += 1
    if slow != 1: call(dt, "Add point", 1e-5, slow); call(dt, "Add point", M.xmax, slow); n += 1
    if n: call([m, dt], "Replace duration tier")
    s = call(m, "Get resynthesis (overlap-add)"); s.values[:] = np.clip(s.values * lv / level(s.values[0], sr), -.99, .99); s.save(str(out), "WAV")
    print(out.parent.name, text[:34], "%.2f s" % s.xmax, "shift %.1f %.1f" % (d.min(), d.max()), "slips", lost, "| own->new", " ".join(f"{p[3]}{o:+.0f}>{y:+.0f}" for p, o, y in zip(P, own, Y)) if len(X) == len(P) else "")
    return lost


def source(i, text):
    """The clip to start from. 44: another take of the same speech, because "wściekł" has almost no voice in the chosen one, only noise."""
    M = parselmouth.Sound(str(SRC / f"{i:04d}.wav")).convert_to_mono()
    if i != 44: return M
    N_ = parselmouth.Sound(str(B / "learn/one/vc-out/0043-one-2.wav")).convert_to_mono(); W = words_of("Dokładnie stamtąd. " + text); last = len(W) - 1; W += words_of(next(t[5] for t in T if t[0] == "45")); _, L = align(N_, W); sr = int(N_.sampling_frequency); x = N_.values[0]; h = int(.005 * sr)
    e = np.convolve(x ** 2, np.ones(2 * h) / 2 / h, "same"); a = int(L[1][-1] * sr); a += int(np.argmin(e[a:int(L[2][0] * sr)])) if L[2][0] > L[1][-1] else 0
    f = N_.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=294); t0 = f.xs()[f.selected_array["frequency"] > 0]; t1 = L[last][W[last].index("e")]
    b = int((t0[(t0 > t1 - .05) & (t0 < t1 + .2)].max() + .14) * sr)  # room for "kł", not for the breath after it
    y = x[a:b].copy(); y[:2 * h] *= np.linspace(0, 1, 2 * h); y[-4 * h:] *= np.linspace(1, 0, 4 * h)
    print("44 cut from", round(a / sr, 2), "to", round(b / sr, 2), "level at the cuts, dB", [round(float(10 * np.log10(e[q] / e.max() + 1e-9))) for q in (a, b)])
    return parselmouth.Sound(y * level(M.values[0], int(M.sampling_frequency)) / level(y, sr), sr)


def clips():
    import torch; torch.set_num_threads(4); tt = {int(t[0]): t for t in T}
    for v in ("note", "note2"):
        shutil.copytree(D / "dir", D / v, dirs_exist_ok=True)
        if v == "note2": [shutil.copy(D / "note" / f"{i:04d}.wav", D / v / f"{i:04d}.wav") for i in N]
        for i, s in (N if v == "note" else N2).items():
            play(source(i, tt[i][5]), tt[i][1], tt[i][5], s, D / v / f"{i:04d}.wav")
        for f in (D / "gold").glob("*.wav"): shutil.copy(f, D / v / f.name)  # clips the owner called golden (0: made by stress_means.py) win over the notes


def mix(v):
    w = json.load(open(SRC / "times.json"))
    for i, a in AT.items(): w[i]["at"] = a
    json.dump(w, open(D / v / "times.json", "w")); scene_full.OUT, scene_full.ONE = f"learn/hand/mix/{v}", f"learn/hand/{v}"
    (B / scene_full.OUT).mkdir(parents=True, exist_ok=True); shutil.copy(B / "listen/cala/obraz.mp4", B / scene_full.OUT / "obraz.mp4"); scene_full.mix()


if __name__ == "__main__":
    clips() if sys.argv[3] == "clips" else mix(sys.argv[5])
