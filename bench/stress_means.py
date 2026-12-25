"""One sentence, the word "powinna" stressed by one means at a time; everything else the same (owner, 2026-12-25 21:16: the fall at the end of the word, and the
pause after it, make the stress). Usage: x BENCH -> listen/fragmenty/akcent-*.wav, used by scene_bits_page.py"""
import parselmouth
from scene_full import B, T
from scene_hand import SRC
from scene_notes import play
V = [("tylko w górę", "win:4.5 na:4 być:2 pier:.5"), ("w górę, dalej wolniej", "win:4.5 na:3 być:1.5*1.35 pier:.5*1.3"), ("mocniejsze opadnięcie", "win:2 na:-6.5 być:-2 pier:.5"),
     ("mocniejsze opadnięcie, dalej wolniej", "win:2 na:-6.5 być:-2*1.35 pier:.5*1.3"), ("w górę, opadnięcie, dalej wolniej", "win:4.5 na:-3 być:-1*1.35 pier:.5*1.3")]  # second round: the pause "irritates", the fall was too small to notice
if __name__ == "__main__":
    t = T[0]; M = parselmouth.Sound(str(SRC / "0000.wav")).convert_to_mono(); (B / "listen/fragmenty").mkdir(exist_ok=True)
    for k, (n, s) in enumerate(V): play(M, t[1], t[5], f"zmia:2 na:1.5 cza:1.5 su:1 po:1 {s} wsze:1 go:0 dnia:-.5 la:-1.5 ta:-5", B / f"listen/fragmenty/akcent-{k}.wav")
