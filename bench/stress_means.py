"""One sentence, the word "powinna" stressed by one means at a time; everything else the same (owner, 2026-12-25 21:16: the fall at the end of the word, and the
pause after it, make the stress). Usage: x BENCH -> listen/fragmenty/akcent-*.wav, used by scene_bits_page.py"""
import parselmouth
from scene_full import B, T
from scene_hand import SRC
from scene_notes import play
V = [("bez akcentu", "win:1 na:.5 być:0"), ("tylko w górę", "win:4.5 na:4 być:2"), ("tylko opadnięcie na „-na”", "win:1 na:-4 być:-1.5"), ("w górę i opadnięcie", "win:4.5 na:-2 być:-1"),
     ("tylko pauza po słowie", "win:1 na:.5 /.2 być:0"), ("opadnięcie i pauza", "win:1 na:-4 /.2 być:-1.5"), ("w górę, opadnięcie i pauza", "win:4.5 na:-2 /.2 być:-1")]
if __name__ == "__main__":
    t = T[0]; M = parselmouth.Sound(str(SRC / "0000.wav")).convert_to_mono(); (B / "listen/fragmenty").mkdir(exist_ok=True)
    for k, (n, s) in enumerate(V): play(M, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 po:1 {s} pier:.5 wsze:1 go:0 dnia:-.5 la:-1.5 ta:-5", B / f"listen/fragmenty/akcent-{k}.wav")
