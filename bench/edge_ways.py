"""Can Edge be made angry by commas, exclamation marks and the sentence before? Usage (venv edge): x BENCH -> listen/edge_gniew. Edge takes no style; only the text can carry it. The middle sentence is always the same."""
import asyncio, html, sys
from pathlib import Path
import edge_tts
L = Path(sys.argv[2]) / "listen/edge_gniew"; V = {"Zofia": "pl-PL-ZofiaNeural", "Marek": "pl-PL-MarekNeural", "Ava (wielojęzyczna)": "en-US-AvaMultilingualNeural", "Andrew (wielojęzyczny)": "en-US-AndrewMultilingualNeural"}
W = {"zwykle": "Zostaw te klucze na stole i chodź tutaj.", "wykrzykniki i przecinki": "Zostaw! te klucze! na stole, i chodź, tutaj!", "gniewny kontekst": "Ile razy mam ci to powtarzać?! Dosyć tego! Zostaw te klucze na stole i chodź tutaj! Natychmiast!"}

async def one(q, t, v, p):
    async with q:
        for k in range(5):
            try: return await edge_tts.Communicate(t, v).save(str(p))
            except Exception as e: print(p.name, "try", k + 1, type(e).__name__); await asyncio.sleep(2 + 2 * k)


async def main():
    L.mkdir(parents=True, exist_ok=True); q = asyncio.Semaphore(2); await asyncio.gather(*[one(q, t, v, L / f"{i}{j}.mp3") for i, v in enumerate(V.values(), 1) for j, t in enumerate(W.values(), 1)])
asyncio.run(main()); h = "".join(f"<h2>{n}</h2>" + "".join(f"<p><b>{k}:</b> {html.escape(t)}</p><audio controls preload='none' src='{i}{j}.mp3'></audio>" for j, (k, t) in enumerate(W.items(), 1)) for i, n in enumerate(V, 1))
(L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Edge i gniew</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:14px 0 2px}}audio{{width:100%}}</style><h1>Czy Edge umie się zezłościć?</h1><p>To samo zdanie zwykle, z inną interpunkcją i po gniewnym kontekście.</p>{h}""")
