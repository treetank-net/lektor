"""One sentence, the word "powinna" stressed by one means at a time; everything else the same (owner, 2026-12-25 21:16: the fall at the end of the word, and the
pause after it, make the stress). Usage: x BENCH -> listen/fragmenty/akcent-*.wav, used by scene_bits_page.py"""
import numpy as np
import parselmouth
from abs_loop import words_of
from scene_full import B, T
from scene_directed import align
from scene_hand import SRC
from scene_notes import play
TAIL = "być:-1*1.6 pier:.5*1.35 wsze:1*1.2 go:0*1.1"
# fifth round (owner, 21:44): a pause between "powinna" and "być", or the sound there made longer and faded in the very middle instead of cut. (name, notes, dB, half-width s)
V = [("bez przerwy (poprzednia nr 3)", "win:4.5 na:-3 " + TAIL, 0, 0), ("dłuższe „-na”, lekkie przygaszenie", "win:4.5 na:-3*1.5 " + TAIL, 12, .07),
     ("dłuższe „-na”, mocne przygaszenie", "win:4.5 na:-3*1.5 " + TAIL, 35, .08), ("krótka prawdziwa pauza", "win:4.5 na:-3 /.09 " + TAIL, 0, 0)]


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
    for k, (n, s, db, half) in enumerate(V):
        f = B / f"listen/fragmenty/akcent-{k}.wav"; play(M, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 po:1 {s} dnia:-.5 la:-1.5 ta:-5", f)
        tighten(f, words_of(t[5]), 3)
        if db: fade(f, words_of(t[5]), 2, db, half)
