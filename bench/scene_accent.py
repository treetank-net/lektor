"""The way "powinna" was stressed (line 0, golden), tried on other lines (owner, 2026-12-25 22:49): the consonants around the stressed vowel longer and, if quiet, louder;
the vowel at its own tempo, starting low and rising; the syllable before it lower; the last syllable long and falling. Borders of sounds read by eye from phones.py.
Usage: x BENCH clips [k n] -> learn/hand/{acc,acc2,acc3} (the rest from note, note2) | x BENCH one mix acc|acc2 | x BENCH phones LINE (the clip after its cuts)
Times below are in the clip AFTER its cuts and pauses. A line: notes without cut marks; dur = [(from, to, stretch)]; gain = [(from, to, dB)]; gaps = [(at, silence in s)];
ends = {syllable number: time its voice ends}, when silence follows it."""
import shutil, sys
import numpy as np
import parselmouth
import scene_notes
from abs_loop import words_of
from scene_directed import align
from scene_full import B, T
from scene_hand import D, level
from scene_notes import N, N2, cut, parse, pause, play, source
A = {
 44: dict(cuts=N[44], notes="wy:0 sko:-1.5 czy:1>6 łem:2>-2 na:0 cie:2 bie:0 zza:-1 drze:1>4 wa:-1>-4*1.3 a:-1*1.9 dzia:0>5.5 dek:1>-3.5 się:-1.5 wściekł:4>-5",
          dur=[(.325, .372, 1.8), (.425, .457, 2.2), (1.238, 1.285, 1.7), (1.82, 1.862, 1.8), (1.868, 1.898, 2.), (2.012, 2.04, 2.2), (2.05, 2.1, 1.5), (2.39, 2.48, 1.3), (2.61, 2.69, 1.9)],
          gain=[(.325, .372, 3), (1.238, 1.285, 4), (1.82, 1.862, 5), (1.868, 1.898, 4), (2.012, 2.04, 4), (2.60, 2.69, 2)]),
 45: dict(cuts=N[45], fix={(10, 2): 3.62}, ends={8: 1.74, 9: 2.32, 16: 3.67}, notes="po:-1 gro:0>3 ził:1>-1 mi:-1 pię:0>3.5 ścią:1>-1.5 i:-1 krzy:0>3 knął:0>-4 chło:1>6.5 pcze:-1>-4 bę:0>5 dziesz:1>-2 się:0 sma:0 żył:0 pie:1>6 kle:-1>-6",
          dur=[(.955, .995, 1.5), (1.622, 1.65, 1.8), (2.233, 2.255, 2.6), (2.423, 2.453, 1.6), (2.468, 2.52, 1.6), (2.53, 2.585, 1.9), (2.663, 2.685, 2.), (2.70, 2.73, 1.6), (3.58, 3.623, 2.2), (3.783, 3.82, 2.), (3.838, 3.878, 2.2)],
          gain=[(1.622, 1.65, 3), (2.15, 2.225, 8), (2.423, 2.453, 2), (2.53, 2.585, 7), (2.70, 2.73, 3), (3.55, 3.575, 4), (3.783, 3.82, 4), (3.905, 4.2, -10)]),
 12: dict(cuts=N[12], notes="zo:-3 sta:1>9 ły:6>2>-1 je:0 szcze:-.5 ja:-.5 kieś:-2 cu:-2 kier:0 ki:6", dur=[(.095, .135, 1.6), (.168, .22, 2.6), (.285, .345, 1.3), (.365, .385, 1.7), (.422, .442, 3.)], gain=[(.095, .135, -2), (.168, .22, 9), (.36, .39, 2), (.42, .445, 2)]),  # round 3: "ł" 3x and its passage into "y" stretched made "zostało"; now only the steady parts
 15: dict(cuts=N[15], notes="ja:3*1.4 nie:4>2>-3>-8 ja:1 na:3.5*1.2 wet:1 nie:1 pa:1 mię:2 tam:0 jak:-.5 on:-.5 wy:-1 glą:0*1.15 dał:-4", ends={1: .375}, dur=[(.168, .205, 2.2), (.25, .37, 1.35)], gain=[(.32, .39, -5)]),
}
A2 = {2: dict(cuts=N2[2], notes="no:1.5>-1>-2.5>-2>0*2.6 już:0>2.5 ó:4 sma:-1.5*1.3 a:-2 wciąż:1 jest:-.5 ja:-1*1.15 sno:-5", gaps=[(.385, .07)], dur=[(.262, .322, 2.8), (.335, .372, 1.6)])}
# line 2 from a new take: the model was given "Nojuż" as one word (the owner's idea, 22:50), so the voice runs from "o" into "j" without a break. Its silent start is cut off.
NOJ = ("learn/noj/vc-out/0002-glued-1.wav", .48)
A[2] = dict(src=NOJ, notes="no:1>0 już:0>2.5 ó:3.5>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", dur=[(.08, .134, 1.4), (.138, .162, 1.8), (.168, .206, 2.4)])
A3 = {2: dict(src=NOJ, notes="no:1.5>-1>-2>-1 już:-1>2.5 ó:4>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", gaps=[(.267, .05)], dur=[(.03, .07, 1.5), (.08, .134, 5.), (.138, .162, 2.2), (.168, .206, 3.2)])}
# round 2 (23:09): in "piekle" the passage from "i" to "e" must not be stretched: either "e" alone, dying away before "kle" (acc), or "i" and "e" together (acc2), or neither (acc3)
PIE = [d for d in A[45]["dur"] if d[0] != 3.58]; GPIE = A[45]["gain"]
A[45] = {**A[45], "dur": PIE + [(3.628, 3.664, 2.8), (3.685, 3.725, 1.8)], "gain": GPIE + [(3.672, 3.72, -30)]}
A2[45] = {**A[45], "dur": PIE + [(3.58, 3.664, 1.9)], "gain": GPIE}
A3[45] = {**A[45], "dur": PIE, "gain": GPIE}
# round 2 of line 2 (23:09): "noł" came from stretching an "o" which already runs into "j" (F2 1400-1800 Hz; a clear "o" of hers has about 1150). So: the clear "no" of the old
# clip, joined to the passage "o->już" of a new take in which other words come first ("Późno, no już ósma" / "Ano już ósma"); only the clear "o" is stretched.
def joined(take, at, j, u, z, long):
    d = [(.15, .182, 7. if long else 3.), (*j, 1.3), (*u, 2.6 if long else 1.8)]
    return dict(join=(take, at), notes=("no:2>1>-1.5>-1 już:-1>2" if long else "no:1.5>-.5 już:-.5>2") + " ó:3.5>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", dur=d, gaps=[(z, .04)] if long else [], gain=[(j[0] - .02, u[1], 6)])  # "ju" is the quietest part of the new take
J = {"jano": ("learn/noj3/vc-out/0002-jano-0.wav", 1.565, (.255, .285), (.305, .342), .425), "ano": ("learn/noj3/vc-out/0002-ano-0.wav", .64, (.245, .30), (.315, .347), .45)}
X = {f"noj-{n}{'-long' if g else ''}": {2: joined(*v, g)} for n, v in J.items() for g in (0, 1)}  # not whole scenes: single clips to choose from
# round 3 (23:25): both joined versions are bad, the first-round one (above) is better: back to it; acc3 = the same with only its steady "o" longer
A3[2] = {**A[2], "notes": "no:2>-1.5>-1 już:-1>2.5 ó:3.5>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", "dur": [(.078, .1, 5.), *A[2]["dur"][1:]]}
# line 44, round 4 (23:35): accents are there, but would be heard better with the consonants of the stressed words longer and lower, as in "powinna". So: the syllable before low and
# long, "cz", "ł", "dź", "d", "w", "ś" longer, only steady parts; the short "y" gets a bit too, or "ł" would swallow it. k = how strongly.
# round 5 (23:42): more melody: "a" down, "dzia" up, "dek" down, "się" down, "wściekł" far up, then a long pause (AT in scene_notes). "cz" longer turns into "sz": left alone, "o" of
# "wysko" longer instead. The owner doubts that "wyskoczyłem" should be stressed at all: acc = stressed by melody, acc2 = not stressed.
# round 7 (23:51): "wyskoczyłem" with its melody is good; "wściekł" came out as "wścieEekł", not "wściEkł": the long "e" began low and swelled. Now "e" starts high, is
# shorter (e = its stretch) and falls, and the hardly voiced "kł" dies away.
def dziadek(e, stress=True):
    d = ([(.225, .245, 3.6), (.396, .412, 1.5)] if stress else []) + [(1.20, 1.225, 1.6), (1.384, 1.396, 2.), (1.785, 1.80, 4.), (1.826, 1.855, 2.8), (1.875, 1.895, 1.6), (1.955, 1.985, 1.8),
         (2.016, 2.038, 2.6), (2.06, 2.085, 2.2), (2.30, 2.325, 1.6), (2.41, 2.48, 1.3), (2.63, 2.67, e)]
    u = lambda t: round(t - .1 * (t > 1.5), 4)  # the times were read with a pause of .3 s after "drzewa", now it is .2 s
    return dict(cuts=N[44].replace("/.3@", "/.2@"), notes=("wy:-1 sko:-2>-5 czy:0>4>7 łem:3>-2>-4" if stress else "wy:1 sko:.5 czy:1.5 łem:0") + " na:-1 cie:1 bie:0 zza:-1 drze:-1>3 wa:0>-5 a:0>-5 dzia:-4>2>7 dek:2>-2>-6 się:-3>-5 wściekł:10>11>12>5>-5",
                ends={14: 2.57}, fix={(8, 4): 2.537}, cap=13., dur=[(u(a), u(b), v) for a, b, v in d], gain=[(u(a), u(b), g) for a, b, g in ((1.20, 1.235, 3), (1.384, 1.396, 2), (1.826, 1.855, 6), (2.016, 2.038, 5), (2.60, 2.66, 3), (2.668, 2.70, -3), (2.70, 2.765, -5), (2.765, 2.80, -9), (2.80, 2.84, -16), (2.84, 3.1, -28))])
A[44], A2[44] = dziadek(1.5), dziadek(2.6)  # 1.5 = GOLDEN (23:55)
SETS = {"acc": A, "acc2": A2, "acc3": A3}  # acc3 = the longer "o"


def prep(i, a):
    """The source clip with the cuts and pauses of its notes, then the tiny gaps."""
    t = next(t for t in T if int(t[0]) == i); W = words_of(t[5]); ws, R = [], parse(a.get("cuts", ""))
    if "join" in a:
        M = source(2, t[5]); sr = int(M.sampling_frequency); f, at = a["join"]; Q = parselmouth.Sound(str(B / f)).convert_to_mono(); Q = Q if int(Q.sampling_frequency) == sr else Q.resample(sr); o, q = M.values[0], Q.values[0]
        h, e = int(.025 * sr), int(.21 * sr); k = int(at * sr); tail = o[e - h:e]; k += max(range(-int(.004 * sr), int(.004 * sr)), key=lambda d: np.corrcoef(tail, q[k + d:k + d + h])[0, 1])
        g = level(o, sr) / level(q[k:], sr); w = np.linspace(0, 1, h); M = parselmouth.Sound(np.r_[o[:e - h], tail * (1 - w) + g * q[k:k + h] * w, g * q[k + h:]], sr); print("join: gain %.2f, match %.2f" % (g, np.corrcoef(tail, q[k:k + h])[0, 1]))
    elif "src" in a: M = parselmouth.Sound(str(B / a["src"][0])).convert_to_mono(); M = parselmouth.Sound(M.values[0][int(a["src"][1] * M.sampling_frequency):], M.sampling_frequency); M.values[0] *= level(source(i, t[5]).values[0], int(M.sampling_frequency)) / level(M.values[0], int(M.sampling_frequency))
    else: M = source(i, t[5])
    from pl_syl import pl_syllables
    for j, w in enumerate(W): ws += [j] * sum(any(c in scene_notes.VOW for c in y) for y in pl_syllables(w))
    for j, r in reversed(list(zip(ws, R))):
        if r[3] is not None: n = M.xmax; M = cut(M, r[3]) if set(r[3]) & set("@~") else pause(M, align(M, W)[1], j, float(r[3]), False); print(f"{i}: after word {j} the clip is {M.xmax - n:+.3f} s")
    sr = int(M.sampling_frequency); x = M.values[0]; h = int(.006 * sr)
    for at, s in sorted(a.get("gaps", ()), reverse=True):
        q = int(at * sr); y, z = x[:q].copy(), x[q:].copy(); y[-h:] *= np.linspace(1, 0, h); z[:h] *= np.linspace(0, 1, h); x = np.r_[y, np.zeros(int(s * sr)), z]
    return t, parselmouth.Sound(x, sr)


def louder(M, gain):
    x = M.xs(); g = np.zeros(len(x))
    for a, b, d in gain: g += d * np.clip(np.minimum((x - a + .008) / .012, (b + .008 - x) / .012), 0, 1)
    M.values[0] *= 10 ** (g / 20); return M


def clips(k=0, n=1):
    scene_notes.CAP = 10.
    for v, V in [(v, i) for v, X in SETS.items() for i in X][k::n]:
        a = SETS[v][V]; scene_notes.CAP = a.get("cap", 10.); t, M = prep(V, a); play(louder(M, a.get("gain", ())), t[1], t[5], a["notes"], D / v / f"{V:04d}.wav", dur=a["dur"], ends=a.get("ends"), fix=a.get("fix"))


if __name__ == "__main__":
    c = sys.argv[3]
    if c == "base":
        shutil.copytree(D / "note", D / "acc", dirs_exist_ok=True); [shutil.copytree(D / "note2", D / v, dirs_exist_ok=True) for v in ("acc2", "acc3")]
    elif c == "clips": clips(*map(int, sys.argv[4:6]))
    elif c == "x":
        scene_notes.CAP = 10.; v = sys.argv[4]; (D / "x").mkdir(exist_ok=True); a = X[v][2]; t, M = prep(2, a); play(louder(M, ()), t[1], t[5], a["notes"], D / "x" / f"{v}.wav", dur=a["dur"])
    elif c == "phones":
        from phones import table
        i = int(sys.argv[4]); a = SETS[sys.argv[5] if len(sys.argv) > 5 else "acc"][i]; t, M = prep(i, a); table(M, t[1], words_of(t[5]), 0, 99)
    else: scene_notes.mix(sys.argv[5])
