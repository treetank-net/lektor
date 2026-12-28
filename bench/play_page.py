"""Pieces of a play with what the owner heard in them and what is measured. Words stand as high as they were spoken. Usage: x BENCH -> listen/dulska"""
import html, subprocess, sys
import numpy as np
from play_openers import C
from play_sheet import table, usual
O = C.parent.parent / "listen/dulska"; O.mkdir(parents=True, exist_ok=True); SRC = C.parent / "dulska/moralnosc-pani-dulskiej_001_akt-i.mp3"
L = [  # title, from, to, what the owner heard, what the repaired measurement says
 ("Rozumiem. Wyprowadzę się.", 1943.0, 1964.6, "Spokojnie, na wydechu, prawie płaczliwie. Rezygnacja wynika z kontekstu.", "Zgadza się: równo, bez skoków."),
 ("Nie wątpię", 1980.5, 2009.8, "To samo, a płaczliwość jest ledwo słyszalna.", "Odwołuję „coraz niżej”: „nie mam sił” wcale tak nie schodzi, to był błąd pomiaru. Kilka zdań dalej wychodzi nisko, ale tutaj miernikowi jeszcze nie ufam."),
 ("Pogotowie? Nie!", 1747.6, 1763.2, "Gniew: „Pogotowie?” z przekąsem, „Nie!” z wypuszczonym powietrzem, gniewne „Trzy razy” i „nazwisko”. „W gazetach” niżej niż „publika”.", "„Gazetach” poprawione. „Trzy” stoi wysoko, a reszta zdania nisko."),
 ("Sama żałuję", 1774.4, 1797.0, "Zrezygnowany wstyd.", "Bardzo cicho i nisko."),
 ("Tchórzostwo, dwa razy", 1856.8, 1871.0, "Powtórzenie dla podkreślenia, stąd akcent i wyższa melodia.", "Drugie dużo wyżej od pierwszego."),
 ("Cztery ściany i sufit", 1899.0, 1911.6, "Wymądrzanie się, pouczanie.", "Wysoki start i schodki w dół."),
 ("Felicjan? To niemożliwe", 1925.4, 1940.6, "Niedowierzanie, choć jest też pewność siebie.", "Cała odpowiedź wyżej, głos czysty."),
 ("Tylko gumy i automobile", 2041.4, 2064.0, "Zmęczenie, nie ironia. Bez gwałtownego spadku.", "Zgadza się: równo do samego końca. Spadek był błędem pomiaru."),
]
if __name__ == "__main__":
    K = [s for s in table("dulska") if s["act"] == 0]; U = usual(table("dulska")); h = ""
    for n, (t, a, b, heard, now) in enumerate(L, 1):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a), "-to", str(b), "-i", str(SRC), "-af", f"afade=in:d=0.05,afade=out:st={b - a - 0.15:.2f}:d=0.15", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True); rows, who = "", None
        for s in K:
            if a - .3 <= s["t0"] < b - .2:
                w = "".join('<span style="transform:translateY(%dpx)%s">%s</span> ' % (-3.2 * np.clip(x[1] - U[s["who"]][0], -12, 12) if x[1] == x[1] else 0, '' if x[1] == x[1] else ';opacity:.35', html.escape(x[0])) for x in s["words"])
                rows += (f"<b>{s['who'].capitalize()}</b>" if s["who"] != who else "") + f"<div class='t'>{w}</div>"; who = s["who"]
        h += f"<section><h2>{n}. {t}</h2><audio controls preload='none' src='{n}.mp3'></audio>{rows}<p><i>Ty:</i> {heard}</p><p><i>Pomiar po poprawce:</i> {now}</p></section>"
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Dulska i Lokatorka</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;margin:24px auto;max-width:860px;padding:0 16px}}
h2{{font-size:20px;margin:0 0 6px}}section{{margin:36px 0 52px}}audio{{width:100%;margin-bottom:14px}}.t{{padding:34px 0 30px;border-bottom:1px solid #8883;line-height:1.3}}.t span{{display:inline-block;margin-right:.3em}}p{{margin:10px 0}}b{{font-size:14px;opacity:.65;display:block;margin-top:8px}}</style>
<h1>Dulska i Lokatorka</h1><p>Im wyżej stoi słowo, tym wyżej zostało powiedziane, względem zwykłego głosu tej postaci. Blade słowa: brak pewnego pomiaru.</p>{h}""")
