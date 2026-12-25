"""One sentence, the word "powinna" stressed by one means at a time; everything else the same (owner, 2026-12-25 21:16: the fall at the end of the word, and the
pause after it, make the stress). Usage: x BENCH -> listen/fragmenty/akcent-*.wav, used by scene_bits_page.py"""
import sys
import numpy as np
import parselmouth
from abs_loop import words_of
from scene_full import B, T
from scene_directed import align
from scene_hand import SRC
import scene_notes
from scene_notes import play
TAIL = "być:-1*1.6 pier:.5*1.35 wsze:1*1.2 go:0*1.1"
# fifth round (21:44): fading between "powinna" and "być" was "too weak to stress", only a real pause of 0.09 s was heard.
# sixth round (21:48): "-na" longer and dying away quickly, so that it does not stick to "być" ("nab"); with a stronger "win" it is his favourite.
# seventh round (21:52): more melody inside "powinna". (name, notes, dB lost by the end of "-na", dB added on "win", late = "-na" dies later, so that its melody is heard)
# eighth round (21:58): "nn" is hardly heard and "-na" is short. The spectrum shows why: the aligner is .05 s late here, so the end of "a" and the closing of "b"
# were stretched, and "nn" (.07 s) was not. Times of the sounds read from the spectrum of the source clip:
I, NN, A_, B_, Y_ = .925, .98, 1.055, 1.13, 1.18
FIX = {(2, 3): .935, (2, 4): NN, (2, 5): (NN + A_) / 2, (2, 6): 1.065, (3, 0): B_}
DUR = [(I, NN - .001, 1.6), (NN, A_ - .001, 2.6), (A_, B_, 2.6)]
LONG = "po:-1.5 win:3>7 na:{} " + TAIL
# ninth round (22:03): "long nn and longer -na" is "almost super", but "-na" should go strongly down. The fall was partly lost because the vowel was already fading.
# tenth round (22:05): quieter along with the fall (the slowing there sounds like a place for a pause), and a slightly weaker "win".
# eleventh round (22:08): the stretched "a" turns into "o". From 1.10 s the lips close for "b" (F1 780 -> 560, F2 1870 -> 1500 Hz) and that was stretched too.
# Now the voice is gone before that. (name, notes, stretches, loudness of "a" as (time in the source clip, dB), time where the melody of "-na" ends)
WEAK = "po:-1 win:2.5>5 na:4.5>3>-5>-11 " + TAIL
def durs(*a): return [(I, NN - .001, 1.6), (NN, A_ - .001, 2.6), *a]
CUT = ((1.092, 0), (1.102, -40))
# twelfth round (22:24): "-na breaks off suddenly" is fine; now every syllable a bit slower. (name, notes, stretches, loudness of "a", end of its melody, whole line slower)
POW = [(.82, I - .001, 1.4), (I, NN - .001, 1.9), (NN, A_ - .001, 2.8), (A_, 1.1, 3.), (1.101, B_, 2.6)]
# thirteenth round (22:26): slower "powinna" it is, even a bit slower, and more melody inside "win" (its loudness stays as it was).
POW2 = [(.82, I - .001, 1.6), (I, NN - .001, 2.4), (NN, A_ - .001, 3.), (A_, 1.1, 3.4), (1.101, B_, 2.6)]
WIN = "po:{} win:{} na:{}>-5>-11 " + TAIL
# fourteenth round (22:29): tiny silences after "po" and "win": "no, that is not it".
# fifteenth round (22:31): long consonants instead, "wwww" and "nnnn", the vowels "o" and "i" at their own tempo. "w" is voiced, but short (.045 s) and quiet, so it is made louder.
# (name, notes, stretches, loudness of "a", end of its melody, whole line slower, silence, dB added on "w")
W_, RISE = .878, WIN.format(-1.5, "0>1>6", "5>3")
def cons(w, n, o=1.): return [(.822, W_ - .002, o), (W_, I - .003, w), (NN, A_ - .001, n), (A_, B_, 2.6)]
# sixteenth round (22:33): a grid of three lengths of "w" by three of "n": some are comical, "ww + nnnn" chosen.
# seventeenth round (22:36): that one, with "o" a bit lower and longer still.
def low(h, o): return (WIN.format(h, "0>1>6", "5>3"), cons(2.5, 4.2, o), CUT, 1.12, 1., 0, 7)
# eighteenth round (22:39): "o" clearly lower is GOLDEN, once the end of "lata" goes lower. First value: the notes after "być pierwszego".
GOLD = low(-4.5, 2.7); ENDS = ("dnia:-.5 la:-1.5 ta:-5", "dnia:-.5 la:-1.5>-4 ta:-7.5", "dnia:-.5 la:-2>-5 ta:-9.5")
# The last "a" has a voice only at 2.475-2.515 s of the source, the rest is breath, which has no pitch to lower: the voice is made longer, the breath quieter.
LAST, BREATH = (2.478, 2.512, 3.), ((2.512, 0), (2.545, -14), (2.62, -30))
# nineteenth round (23:09): "w" +4 or +1 dB instead of +7: the owner hears no difference; "maybe lower, too?"
# twentieth round (23:25): "w" lower in pitch, alone and together with less loudness. ENDS[1] is the golden ending.
# 23:35: the third one (lower and much quieter "w") is "super": the NEW GOLDEN, in learn/hand/gold.
def deep(m, w): return (WIN.format(-4.5, m, "5>3"), *GOLD[1:-1], w)
ENDS = (ENDS[1],) * 3; V = [("GOLDEN dotąd", *GOLD), ("„w” niżej", *deep("-5>-5>-3>3.5>6", 7)), ("„w” niżej i dużo ciszej", *deep("-5>-5>-3>3.5>6", -3))]


def split(f, D, slow, s, at=(.88, (NN + A_) / 2)):
    """Silence of s seconds at the borders po|win and win|na (times in the source clip)."""
    M = parselmouth.Sound(str(f)); sr = int(M.sampling_frequency); x = M.values[0]; o, i = int(.012 * sr), int(.008 * sr)
    for t in sorted(at, reverse=True):
        q = int(slow * when(t, D) * sr); y, z = x[:q].copy(), x[q:].copy(); y[-o:] *= np.linspace(1, 0, o); z[:i] *= np.linspace(0, 1, i); x = np.r_[y, np.zeros(int(s * sr)), z]; print("   silence at %.3f s" % (q / sr))
    parselmouth.Sound(x, sr).save(str(f), "WAV")


def when(t, D=DUR):
    """Time in the source clip -> time in the stretched one (nothing before "powinna" is stretched)."""
    return t + sum((v - 1) * (min(t, b) - a) for a, b, v in D if t > a)


def shape(f, D, sink, slow, w=0, wi=1, nn=2):
    """Loudness by hand-read times: "wi" a bit stronger, "nn" too, and "a" dies away before "b" as given in sink."""
    M = parselmouth.Sound(str(f)); i, n, a, b, y = (slow * when(t, D) for t in (I, NN, A_, B_, Y_)); t = M.xs()
    w0 = slow * when(W_, D); q = ([(w0 - .005, 0), (w0 + .015, w), (i - .01, w), (i + .015, wi)] if w else [(i - .05, 0), (i, wi)]) + [(n, nn), (a, nn), (a + .009, nn / 2)] + [(slow * when(u, D), v) for u, v in sink] + [(b + .001, -40), (y - .012, -40), (y, 0)]
    k = np.interp(t, *zip(*q), left=0, right=0)
    M.values[0] *= 10 ** (k / 20); M.values[0] *= min(1, .98 / np.abs(M.values).max()); M.save(str(f), "WAV"); print("   i %.3f nn %.3f a %.3f b %.3f y %.3f" % (i, n, a, b, y))


def die(f, W, j, db, late):
    """The last vowel of word j sinks quickly by db and stays there until the next word, which starts at full strength."""
    M = parselmouth.Sound(str(f)); L = align(M, W)[1]; sr = int(M.sampling_frequency); x = M.values[0]; t = M.xs(); h = int(.01 * sr); e = np.convolve(x ** 2, np.ones(h) / h, "same")
    a = L[j][-1]; q0, q1 = int((L[j + 1][0] - .05) * sr), int((L[j + 1][0] + .05) * sr); z = (q0 + int(np.argmin(e[q0:q1]))) / sr; a = min(a, z - .1)  # z = the closing of the lips before "b"
    k = np.interp(t, [a, a + .5 * (z - a), a + .85 * (z - a), z, z + .012] if late else [a, a + .6 * (z - a), z, z + .012], [0, 9, db, db, 0] if late else [0, db, db, 0], left=0, right=0); M.values[0] *= 10 ** (-k / 20); M.save(str(f), "WAV"); print("   -na sinks from %.2f s, next word from %.2f s" % (a, z))


def louder(f, W, j, n, db, half=.14):
    """Letter n of word j and its surroundings louder by db, smoothly."""
    M = parselmouth.Sound(str(f)); t = align(M, W)[1][j][n]; lv = np.abs(M.values).max(); u = np.clip(1 - np.abs(M.xs() - t) / half, 0, 1); M.values[0] *= 10 ** (db * np.minimum(1, 1.6 * (.5 - .5 * np.cos(np.pi * u))) / 20)
    M.values[0] *= min(1, .98 / np.abs(M.values).max()); M.save(str(f), "WAV"); print("   louder at %.2f s, peak %.2f -> %.2f" % (t, lv, np.abs(M.values).max()))


def fade(f, W, j, db, half):
    """The sound between word j and the next one sinks by db and comes back, smoothly; nothing is cut."""
    M = parselmouth.Sound(str(f)); L = align(M, W)[1]; sr = int(M.sampling_frequency); x = M.values[0]; h = int(.01 * sr); e = np.convolve(x ** 2, np.ones(h) / h, "same")
    a, b = int((L[j][-1] + .02) * sr), int((L[j + 1][0] + .04) * sr); t = (a + int(np.argmin(e[a:b]))) / sr; u = np.clip(1 - np.abs(M.xs() - t) / half, 0, 1); M.values[0] *= 10 ** (-db * (.5 - .5 * np.cos(np.pi * u)) / 20)
    M.save(str(f), "WAV"); print("   faded at %.2f s, letters" % t, [round(float(v), 2) for v in L[j][-2:] + L[j + 1]])


def tighten(f, W, j, keep=.045):
    """Slowing a word also stretches the silence at its end ("ć" before "p"), which sounds like a pause after it. That silence goes back to `keep` seconds."""
    M = parselmouth.Sound(str(f)); L = align(M, W)[1]; sr = int(M.sampling_frequency); x = M.values[0]; h = int(.01 * sr); e = np.convolve(x ** 2, np.ones(h) / h, "same"); e = 10 * np.log10(e / e.max() + 1e-9)
    a, b = int(L[j][-1] * sr), int((L[j + 1][0] + .06) * sr); q = a + int(np.argmin(e[a:b])); i0 = i1 = q
    while e[i0] < -45: i0 -= 1
    while e[i1] < -45: i1 += 1
    n = i1 - i0 - int(keep * sr); print("   silence after word %d: %.3f s" % (j, (i1 - i0) / sr))
    if n > 0: m = (i0 + i1 - n) // 2; parselmouth.Sound(np.r_[x[:m], x[m + n:]], sr).save(str(f), "WAV")


if __name__ == "__main__":
    t = T[0]; M = parselmouth.Sound(str(SRC / "0000.wav")).convert_to_mono()
    scene_notes.CAP = 13.  # the deep fall needs more than the usual limit of 7 st
    for k, (n, s, D, sink, end, slow, gap, w) in list(enumerate(V))[int(sys.argv[3])::int(sys.argv[4])] if len(sys.argv) > 4 else enumerate(V):
        f = B / f"listen/fragmenty/akcent-{k}.wav"
        src = M.copy()
        D = [*D, LAST]; src.values[0] *= 10 ** (np.interp(src.xs(), *zip(*BREATH)) / 20)
        play(src, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 {s} {ENDS[k]}", f, FIX, D, {6: end}, slow); shape(f, D, sink, slow, w); tighten(f, words_of(t[5]), 3)
        if gap: split(f, D, slow, gap)
