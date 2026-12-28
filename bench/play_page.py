"""Pieces of a play with a guess written next to them, for the owner to confirm or refute. Words stand as high as they were spoken. Usage: x BENCH -> listen/dulska"""
import html, subprocess, sys
import numpy as np
from play_openers import C
from play_sheet import table, usual
O = C.parent.parent / "listen/dulska"; O.mkdir(parents=True, exist_ok=True); SRC = C.parent / "dulska/moralnosc-pani-dulskiej_001_akt-i.mp3"
L = [  # title, from, to, what I noticed, my guess, question
 ("Spokój zamiast rozpaczy", 1943.0, 1964.6, "Lokatorka słyszy, że ma się wynieść. Wcześniej głos jej się wahał, a tu nagle mówi prawie na jednej nucie i głośniej. „Ani dobre, ani uczciwe” nie jest wybite melodią, tylko pauzami.", "Przestała prosić. To godność albo decyzja, nie smutek.", "Spokój czy rezygnacja?"),
 ("Coraz niżej", 1980.5, 2009.8, "Zaczyna zwyczajnie, a potem schodzi, nie po równo, ale coraz niżej: do 9 półtonów poniżej zwykłego głosu przy „już nie mam sił”. Potem trochę wraca, ale do końca zostaje nisko. Nie cichnie przy tym.", "Tu słychać rezygnację. Niesie ją cały szereg zdań, nie żadne pojedyncze słowo.", "Też tak to słyszysz?"),
 ("Złość, która cichnie", 1747.6, 1763.2, "Po „Nie!” Dulska nie krzyczy. „A potem ta publika w gazetach” jest nisko i bardzo cicho.", "Zgorszenie: mówi o wstydzie tak, żeby sąsiedzi nie słyszeli. Albo dusi złość.", "Które z dwojga?"),
 ("„Sama żałuję”", 1774.4, 1797.0, "Początek i koniec prawie bez głosu, środek („To szkaradztwo”, „Skoro się przekonałam”) wysoko.", "Emocja wyrywa się w środku, a na końcu brakuje siły na ton.", "„Sama żałuję” to żal czy wstyd?"),
 ("To samo słowo dwa razy", 1856.8, 1871.0, "„To jest tchórzostwo” na zwykłej wysokości, a zaraz potem „Tak jest, tchórzostwo” o 10–12 półtonów wyżej. Potem spadek i „osobno”.", "Drugie nie informuje, tylko poucza. Powtórzenie zmienia sens, choć tekst jest ten sam.", "Jak byś to nazwał?"),
 ("Cztery ściany i sufit", 1899.0, 1911.6, "Start bardzo wysoko i schodki w dół przez całe zdanie. Każde ważne słowo ma swój stopień, żadne nie wygrywa.", "Zdanie-hasło, powtarzane nie pierwszy raz.", "Czy tak brzmi wyuczona mądrość?"),
 ("Pewność siebie wysoko", 1925.4, 1940.6, "Lokatorka pyta równo i ostrożnie. Dulska odpowiada cała 5–7 półtonów wyżej i szybciej.", "Rozbawiona pewność, może trochę nerwowa. Podnosi się cała wypowiedź, a nie jedno słowo.", "Pewna siebie czy broni się?"),
 ("Ironia bez melodii", 2041.4, 2064.0, "„Tylko gumy i automobile” jest prawie płaskie, dopiero koniec spada o 12 półtonów.", "Ironia przez brak zaangażowania: udaje, że podaje zwykłą informację.", "Słychać ironię czy zmęczenie?"),
]
if __name__ == "__main__":
    K = [s for s in table("dulska") if s["act"] == 0]; U = usual(table("dulska")); h = ""
    for n, (t, a, b, saw, guess, ask) in enumerate(L, 1):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a), "-to", str(b), "-i", str(SRC), "-af", f"afade=in:d=0.05,afade=out:st={b - a - 0.15:.2f}:d=0.15", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True); rows, who = "", None
        for s in K:
            if a - .3 <= s["t0"] < b - .2:
                w = "".join('<span style="transform:translateY(%dpx)">%s</span> ' % (-3.2 * np.clip(x[1] - U[s["who"]][0], -12, 12) if x[1] == x[1] else 0, html.escape(x[0])) for x in s["words"])
                rows += (f"<b>{s['who'].capitalize()}</b>" if s["who"] != who else "") + f"<div class='t'>{w}</div>"; who = s["who"]
        h += f"<section><h2>{n}. {t}</h2><audio controls preload='none' src='{n}.mp3'></audio>{rows}<p>{saw}</p><p><i>Mój domysł:</i> {guess} <strong>{ask}</strong></p></section>"
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Dulska i Lokatorka</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;margin:24px auto;max-width:860px;padding:0 16px}}
h2{{font-size:20px;margin:0 0 6px}}section{{margin:36px 0 52px}}audio{{width:100%;margin-bottom:14px}}.t{{padding:34px 0 30px;border-bottom:1px solid #8883;line-height:1.3}}.t span{{display:inline-block;margin-right:.3em}}p{{margin:10px 0}}b{{font-size:14px;opacity:.65;display:block;margin-top:8px}}</style>
<h1>Dulska i Lokatorka</h1><p>Im wyżej stoi słowo, tym wyżej zostało powiedziane, względem zwykłego głosu tej postaci.</p>{h}""")
