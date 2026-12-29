"""Pairs for learning anger without a word of difference: Edge says the same plain sentence after an angry and after a calm lead-in (the owner: the context helps a lot), the lead-in is then cut off by Edge's own word times.
Usage (venv edge): x BENCH -> out/edge_pairs/{a,c}_VOICE_NN.wav (16 kHz) + list.json; listen/edge_pary = the first six pairs. Two requests at a time, finished ones are kept."""
import asyncio, html, json, subprocess, sys
from pathlib import Path
import edge_tts
B = Path(sys.argv[2]).expanduser(); O = B / "out/edge_pairs"; L = B / "listen/edge_pary"; V = {"zofia": "pl-PL-ZofiaNeural", "marek": "pl-PL-MarekNeural"}
ANGRY = ["Ile razy mam ci to powtarzać?! Dosyć tego!", "No nie, tego już za wiele! Mam tego po dziurki w nosie!", "Co ty sobie wyobrażasz?! Wynoś się stąd!", "Kłamiesz! Znowu kłamiesz mi prosto w oczy!"]
CALM = ["Dzień dobry, kochanie. Zrobiłam ci herbatę.", "Jak miło, że już jesteś. Usiądź sobie.", "Mamy dzisiaj ładną pogodę. Spokojny dzień.", "Wszystko dobrze. Nie ma pośpiechu."]
TEXT = """Zostaw te klucze na stole i chodź tutaj!|Jutro rano przyjedzie do nas twoja siostra!|Zamknij okno, bo leci zimne powietrze!|Położyłem gazetę na krześle w kuchni!|Zadzwoń do niego jeszcze dzisiaj wieczorem!|Ten pociąg odjeżdża zawsze o ósmej!|Weź płaszcz i zejdź na dół!|Pieniądze leżą w szufladzie pod oknem!|Wczoraj byłam u lekarza z dzieckiem!|Otwórz drzwi, ktoś stoi na schodach!|Chcesz pojechać z nami do miasta!|Kupiłeś chleb, masło i dwa jajka!|Sąsiadka widziała cię wczoraj na rynku!|Przynieś mi szklankę wody z kuchni!|Mój brat pracuje w tej fabryce!|List przyszedł w piątek po południu!|Powiedz jej, żeby przyszła o szóstej!|Publika czeka już przed teatrem!|Schowaj te buty do szafy!|Oni mieszkają na trzecim piętrze!|Czekałem na ciebie przed kościołem!|Obiad jest na stole od godziny!|Napisz to jeszcze raz na kartce!|Pani Zosia wyjechała wczoraj na wieś!|Zapłaciłam za ciebie w kawiarni!|Pies śpi na moim fotelu!|Oddaj mi książkę, którą ci pożyczyłam!|Wszyscy goście siedzą w salonie!|Rozmawiałem z nim przez telefon!|Lampa w korytarzu znowu się świeci!|Idź do sklepu i kup cukier!|Dziecko bawi się na podwórku!|Twoja matka była tu przed chwilą!|Zdejmij czapkę i usiądź przy stole!|Samochód stoi przed bramą od rana!|Podaj mi nóż i deskę do krojenia!|Dostałem dzisiaj wiadomość od szefa!|Nauczyciel powiedział to całej klasie!|Pojedziemy tam w przyszłym tygodniu!|Zgaś światło, kiedy będziesz wychodzić!""".split("|")


async def one(q, name, v, lead, text):
    p = O / f"{name}.wav"
    if p.exists(): return
    async with q:
        for k in range(6):
            try:
                au, t = b"", []
                async for m in edge_tts.Communicate(f"{lead} {text}", v, boundary="WordBoundary").stream():
                    if m["type"] == "audio": au += m["data"]
                    elif m["type"] == "WordBoundary": t.append((m["offset"] / 1e7, m["duration"] / 1e7, m["text"]))
                n = len(text.split()); a = t[-n][0]; assert t[-n][2].lower().strip(",!") == text.split()[0].lower().strip(",!"), t; gap = a - t[-n - 1][0] - t[-n - 1][1]
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "-", "-af", f"atrim=start={a - min(.06, max(0, gap / 2)):.3f},asetpts=PTS-STARTPTS,afade=in:d=0.015", "-ar", "16000", "-ac", "1", str(p)], input=au, check=True); return
            except AssertionError as e: print(name, "words do not match", str(e)[-160:]); return
            except Exception as e: print(name, "try", k + 1, type(e).__name__, str(e)[:80], flush=True); await asyncio.sleep(2 + 3 * k)


async def main():
    O.mkdir(parents=True, exist_ok=True); q = asyncio.Semaphore(2)
    await asyncio.gather(*[one(q, f"{c}_{n}_{i:02d}", v, lead[i % 4], t) for n, v in V.items() for i, t in enumerate(TEXT) for c, lead in (("a", ANGRY), ("c", CALM))])


if __name__ == "__main__":
    asyncio.run(main()); J = [dict(file=f"{c}_{n}_{i:02d}.wav", angry=int(c == "a"), voice=n, text=t, i=i) for n in V for i, t in enumerate(TEXT) for c in "ac" if (O / f"{c}_{n}_{i:02d}.wav").exists()]; json.dump(J, open(O / "list.json", "w"), ensure_ascii=False); print(len(J), "clips"); L.mkdir(parents=True, exist_ok=True); h = ""
    for k in range(6):
        n = list(V)[k % 2]; h += f"<h2>{html.escape(TEXT[k])} <small>({n.capitalize()})</small></h2>"
        for c, z in (("a", "po gniewnym wstępie"), ("c", "po spokojnym wstępie")): subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(O / f"{c}_{n}_{k:02d}.wav"), "-b:a", "128k", str(L / f"{k}{c}.mp3")], check=True); h += f"<p>{z}</p><audio controls preload='none' src='{k}{c}.mp3'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Sam gniew, bez wstępu</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}small{{font-weight:400}}p{{margin:14px 0 2px}}audio{{width:100%}}</style><h1>Czy gniew zostaje po odcięciu wstępu?</h1><p>To samo zdanie. Edge powiedział przed nim coś gniewnego albo spokojnego, a ja ten wstęp odciąłem.</p>{h}""")
