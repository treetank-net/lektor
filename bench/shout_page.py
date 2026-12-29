"""Where does shouting come from: the melody or the sample? Usage: (venv/od) x BENCH [krzyk|krzyk2|krzyk3|krzyk4] -> listen/krzyk or krzyk2. Under every generated clip its card (card.py)."""
import sys
from pathlib import Path
B = Path(sys.argv[2]); ARG = sys.argv[3:]; sys.argv = [*sys.argv[:3], "0", "1"]
import numpy as np, soundfile as sf
from card import card
from repair_own import R, level
O, T = B / "out/repair", "Hanka, idź posprzątaj u panicza."
CLIPS = {"krzyk": ("Która wersja brzmi jak wołanie do Hanki? Pod każdym klipem jest karta programu: czy zgadza się z tym, co słyszysz?", (("her", "aktorka", None), ("q1_sidon", "spokojne ujęcie, to które Ci się podobało", "repair_said2/out/0-52"), ("h1_sidon", "to samo, górki i dołki większe 1,4 raza", "repair_said2/out/0-52"), ("k2_sidon", "krzycząca próbka, łagodniejsze ujęcie", "repair_shout/out/0-67"), ("k1_sidon", "krzycząca próbka, mocniejsze ujęcie", "repair_shout/out/0-65"))),
    "krzyk2": ("Klip 2 to nowe ujęcie, wybrane dlatego, że pomiar nie widzi w nim załamań. Klipy 3, 4 i 5 to jedno ujęcie, poprzedni numer 5: w którym z nich „posprzątaj” brzmi robotycznie?", (("her", "aktorka", None), ("k3_sidon", "krzycząca próbka, nowe ujęcie", "repair_shout/out/0-61"), ("k1", "poprzedni numer 5, prosto z generatora", None), ("k1_apbwe", "poprzedni numer 5, po AP-BWE", None), ("k1_sidon", "poprzedni numer 5, po Sidonie", None))),
    "krzyk3": ("Klipy 2 i 3 to to samo krzyczące ujęcie po Sidonie. Czy w klipie 3 „posprzątaj” przestało brzmieć robotycznie? W klipie 4 pomiar twierdzi, że Sidon coś popsuł: słychać to we wskazanym miejscu?", (("her", "aktorka", None), ("k1_sidon", "krzyczące ujęcie, Sidon jak poprzednio", "repair_shout/out/0-65"), ("k5_sidon", "to samo ujęcie, podane Sidonowi 10 ms później", "repair_shout/out/0-65"), ("k6_sidon", "spokojne ujęcie, sprawdzian pomiaru", "repair_said2/out/0-42"))),
    "krzyk4": ("Dwa ujęcia, każde przepuszczone przez Sidona cztery razy. Z czterech wersji powstaje jedna, na trzy sposoby. Który brzmi najczyściej i nie jest przytłumiony?", tuple((f"many{n}/{f}.wav", f"{a}: {t}", None) for n, a, one in ((65, "krzyczące", "one2"), (42, "spokojne", "one0")) for f, t in ((one, "jedna wersja, ta czysta z poprzedniej strony" if n == 65 else "jedna wersja, ta z defektami z poprzedniej strony"), ("mean", "średnia czterech fal"), ("spec", "średnia czterech spektrogramów"), ("best", "sklejone najczystsze kawałki"))))}
if __name__ == "__main__":
    PAGE = ARG[0] if ARG else "krzyk"; ask, clips = CLIPS[PAGE]; L = B / "listen" / PAGE
    L.mkdir(parents=True, exist_ok=True); h = ""
    for i, (k, t, r) in enumerate(clips, 1):
        x = level(sf.read(O / (k if k.endswith(".wav") else k + "/0.wav"))[0]); m = R // 100; e = np.sqrt((x[:len(x) // m * m].reshape(-1, m) ** 2).mean(1)); x = x[max(int(np.argmax(e > e.max() * .05)) - 10, 0) * m:]; sf.write(L / f"{i}.wav", x, R); h += f"<h2>{i}. {t}</h2><audio controls preload='none' src='{i}.wav'></audio>"
        if r: c = card(O / (k if k.endswith(".wav") else k + "/0.wav"), T, B / f"out/{r}.wav"); print(i, k, c["sure"], c["listen"]); h += f"<p class='c'>Pewne defekty: {'; '.join(c['sure']) or 'brak'}.<br>Miejsca do posłuchania: {'; '.join(c['listen']) or 'brak'}.</p>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Krzyk</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:32px 0 4px;font-size:20px}}p{{margin:4px 0}}.c{{opacity:.75;font-size:16px}}audio{{width:100%}}</style><h1>„{T}”</h1><p>{ask}</p>{h}""")
