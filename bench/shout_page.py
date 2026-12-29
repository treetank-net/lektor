"""Where does shouting come from: the melody or the sample? Usage: (venv/od) x BENCH -> listen/krzyk. Under every generated clip its card (card.py)."""
import sys
from pathlib import Path
B = Path(sys.argv[2]); sys.argv = [*sys.argv[:3], "0", "1"]
import numpy as np, soundfile as sf
from card import card
from repair_own import R, level
O, L, T = B / "out/repair", B / "listen/krzyk", "Hanka, idź posprzątaj u panicza."
if __name__ == "__main__":
    L.mkdir(parents=True, exist_ok=True); h = ""; raw = B / "out/repair_said2/out/0-52.wav"
    for i, (k, t, r) in enumerate((("her", "aktorka", None), ("q1_sidon", "spokojne ujęcie, to które Ci się podobało", raw), ("h1_sidon", "to samo, górki i dołki większe 1,4 raza", raw), ("k2_sidon", "krzycząca próbka, łagodniejsze ujęcie", B / "out/repair_shout/out/0-67.wav"), ("k1_sidon", "krzycząca próbka, mocniejsze ujęcie", B / "out/repair_shout/out/0-65.wav")), 1):
        x = level(sf.read(O / k / "0.wav")[0]); m = R // 100; e = np.sqrt((x[:len(x) // m * m].reshape(-1, m) ** 2).mean(1)); x = x[max(int(np.argmax(e > e.max() * .05)) - 10, 0) * m:]; sf.write(L / f"{i}.wav", x, R); h += f"<h2>{i}. {t}</h2><audio controls preload='none' src='{i}.wav'></audio>"
        if r: c = card(O / k / "0.wav", T, r); print(i, k, c["sure"], c["listen"]); h += f"<p class='c'>Pewne defekty: {'; '.join(c['sure']) or 'brak'}.<br>Miejsca do posłuchania: {'; '.join(c['listen']) or 'brak'}.</p>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Krzyk</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:32px 0 4px;font-size:20px}}p{{margin:4px 0}}.c{{opacity:.75;font-size:16px}}audio{{width:100%}}</style><h1>„{T}”</h1><p>Która wersja brzmi jak wołanie do Hanki? Pod każdym klipem jest karta programu: czy zgadza się z tym, co słyszysz?</p>{h}""")
