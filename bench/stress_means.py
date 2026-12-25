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
# fifth round (21:44): fading between "powinna" and "być" was "too weak to stress", only a real pause of 0.09 s was heard.
# sixth round (21:48): "-na" longer and dying away quickly, so that it does not stick to "być" ("nab"); with a stronger "win" it is his favourite.
# seventh round (21:52): more melody inside "powinna". (name, notes, dB lost by the end of "-na", dB added on "win", late = "-na" dies later, so that its melody is heard)
V = [("Twój faworyt (poprzednia nr 4)", "po:1 win:4.5*1.4 na:-3*2.5 " + TAIL, 45, 4, False), ("niższe „po”, wyższe „win”, „-na” zjeżdża", "po:-1 win:6*1.4 na:2>-3>-6*2.5 " + TAIL, 45, 4, True),
     ("„win” wznosi się, „-na” zjeżdża głęboko", "po:-1.5 win:3>7*1.6 na:3>-4>-7*2.5 " + TAIL, 45, 4, True), ("„-na” opada i na końcu lekko zawija w górę", "po:-1 win:6*1.4 na:0>-4>-1*2.5 " + TAIL, 45, 4, True)]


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
    for k, (n, s, sink, up, late) in enumerate(V):
        f = B / f"listen/fragmenty/akcent-{k}.wav"; play(M, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 {s} dnia:-.5 la:-1.5 ta:-5", f)
        tighten(f, words_of(t[5]), 3)
        if sink: die(f, words_of(t[5]), 2, sink, late)
        if up: louder(f, words_of(t[5]), 2, "powinna".index("i"), up)
