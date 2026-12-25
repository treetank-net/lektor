"""One sentence, the word "powinna" stressed by one means at a time; everything else the same (owner, 2026-12-25 21:16: the fall at the end of the word, and the
pause after it, make the stress). Usage: x BENCH -> listen/fragmenty/akcent-*.wav, used by scene_bits_page.py"""
import parselmouth
from scene_full import B, T
from scene_hand import SRC
from scene_notes import play
W0 = "pier:.5 wsze:1 go:0"
V = [("poprzednia, lekko wolniejsze „być”", "win:4.5 na:-3 być:-1*1.15 " + W0), ("dłuższe „być”", "win:4.5 na:-3 być:-1*1.6 " + W0),
     ("dłuższe „być”, dalej stopniowo szybciej", "win:4.5 na:-3 być:-1*1.6 pier:.5*1.35 wsze:1*1.2 go:0*1.1"), ("jeszcze dłuższe „być”, stopniowo szybciej", "win:4.5 na:-3 być:-1*2 pier:.5*1.5 wsze:1*1.3 go:0*1.15")]  # fourth round
if __name__ == "__main__":
    t = T[0]; M = parselmouth.Sound(str(SRC / "0000.wav")).convert_to_mono(); (B / "listen/fragmenty").mkdir(exist_ok=True)
    for k, (n, s) in enumerate(V): play(M, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 po:1 {s} dnia:-.5 la:-1.5 ta:-5", B / f"listen/fragmenty/akcent-{k}.wav")
