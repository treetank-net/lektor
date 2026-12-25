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
 12: dict(cuts=N[12], notes="zo:-1 sta:0>5 ły:3>1 je:1 szcze:0 ja:0 kieś:-2 cu:-1.5 kier:0 ki:5", dur=[(.095, .135, 1.5), (.168, .22, 1.9), (.36, .395, 2.2)], gain=[(.168, .22, 6), (.36, .395, 2)]),
 15: dict(cuts=N[15], notes="ja:3*1.4 nie:1>-5 ja:1 na:3.5*1.2 wet:1 nie:1 pa:1 mię:2 tam:0 jak:-.5 on:-.5 wy:-1 glą:0*1.15 dał:-4", dur=[(.168, .205, 2.4), (.25, .36, 1.2)]),
}
A2 = {2: dict(cuts=N2[2], notes="no:1.5>-1>-2.5>-2>0*2.6 już:0>2.5 ó:4 sma:-1.5*1.3 a:-2 wciąż:1 jest:-.5 ja:-1*1.15 sno:-5", gaps=[(.385, .07)], dur=[(.262, .322, 2.8), (.335, .372, 1.6)])}
# line 2 from a new take: the model was given "Nojuż" as one word (the owner's idea, 22:50), so the voice runs from "o" into "j" without a break. Its silent start is cut off.
NOJ = ("learn/noj/vc-out/0002-glued-1.wav", .48)
A[2] = dict(src=NOJ, notes="no:1>0 już:0>2.5 ó:3.5>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", dur=[(.08, .134, 1.4), (.138, .162, 1.8), (.168, .206, 2.4)])
A3 = {2: dict(src=NOJ, notes="no:1.5>-1>-2>-1 już:-1>2.5 ó:4>2 sma:-1.5 a:-2 wciąż:1 jest:-.5 ja:-1 sno:-5", gaps=[(.267, .05)], dur=[(.03, .07, 1.5), (.08, .134, 5.), (.138, .162, 2.2), (.168, .206, 3.2)])}
SETS = {"acc": A, "acc2": A2, "acc3": A3}  # acc3 = the long "Nooo" from the new take


def prep(i, a):
    """The source clip with the cuts and pauses of its notes, then the tiny gaps."""
    t = next(t for t in T if int(t[0]) == i); W = words_of(t[5]); ws, R = [], parse(a.get("cuts", ""))
    if "src" in a: M = parselmouth.Sound(str(B / a["src"][0])).convert_to_mono(); M = parselmouth.Sound(M.values[0][int(a["src"][1] * M.sampling_frequency):], M.sampling_frequency); M.values[0] *= level(source(i, t[5]).values[0], int(M.sampling_frequency)) / level(M.values[0], int(M.sampling_frequency))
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
        a = SETS[v][V]; t, M = prep(V, a); play(louder(M, a.get("gain", ())), t[1], t[5], a["notes"], D / v / f"{V:04d}.wav", dur=a["dur"], ends=a.get("ends"), fix=a.get("fix"))


if __name__ == "__main__":
    c = sys.argv[3]
    if c == "base":
        shutil.copytree(D / "note", D / "acc", dirs_exist_ok=True); [shutil.copytree(D / "note2", D / v, dirs_exist_ok=True) for v in ("acc2", "acc3")]
    elif c == "clips": clips(*map(int, sys.argv[4:6]))
    elif c == "phones":
        from phones import table
        i = int(sys.argv[4]); a = SETS[sys.argv[5] if len(sys.argv) > 5 else "acc"][i]; t, M = prep(i, a); table(M, t[1], words_of(t[5]), 0, 99)
    else: scene_notes.mix(sys.argv[5])
