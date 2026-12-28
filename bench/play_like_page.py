"""Short pieces around words which sound like the ones the owner called angry; the owner says what they hear. Usage: x BENCH -> listen/gniew"""
import html, json, subprocess
from play_openers import C, F
from play_sheet import table
O = C.parent.parent / "listen/gniew"; O.mkdir(parents=True, exist_ok=True)
L = [(1, 2392, "Kłamie", "Nie!"), (1, 1766, "Żywo", "Nie!"), (1, 1987, "Proszę", "Nie!"), (0, 292, "Znowu", "Nie!"), (1, 1799, "Wyszedł", "Trzy (razy)"), (2, 2083, "obedrzeć", "Trzy (razy)"), (0, 2476, "Daj", "(trzy) razy"), (1, 2064, "Kłamiesz", "(trzy) razy")]
if __name__ == "__main__":
    K = table("dulska"); R = json.load(open(C / "words_like.json")); h = ""
    for n, (act, t, w, like) in enumerate(L, 1):
        o = min((r for r in R if r["act"] == act and r["w"] == w), key=lambda r: abs(r["t0"] - t)); G = [s for s in K if s["act"] == act]; i = min(range(len(G)), key=lambda i: abs(G[i]["t0"] - o["s0"])); a = b = i
        while a > 0 and G[i]["t0"] - G[a - 1]["t0"] < 7: a -= 1
        while b + 1 < len(G) and G[b + 1]["t1"] - G[i]["t1"] < 4: b += 1
        p, q = G[a]["t0"] - .15, G[b]["t1"] + .25
        if b + 1 < len(G): q = min(q, G[b + 1]["t0"] - .02)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{p:.2f}", "-to", f"{q:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][act]}.mp3"), "-af", f"afade=in:d=0.05,afade=out:st={q - p - .1:.2f}:d=0.1", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True)
        rows, who = "", None
        for k in range(a, b + 1):
            x = " ".join(f"<mark>{html.escape(v[0])}</mark>" if k == i and v[0].startswith(w) else html.escape(v[0]) for v in G[k]["words"]); rows += ("" if G[k]["who"] == who else f"</p><p><b>{G[k]['who'].capitalize()}:</b> ") + x + " "; who = G[k]["who"]
        print(n, f"{q - p:.1f} s", w); h += f"<section><h2>{n}</h2><audio controls preload='none' src='{n}.mp3'></audio><div>{rows[4:]}</p></div><p class='s'>Zaznaczone słowo brzmi w pomiarze podobnie do „{like}”.</p></section>"
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Czy to gniew?</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:760px;padding:0 16px}}
h2{{margin:0 0 6px}}section{{margin:32px 0 44px}}audio{{width:100%}}mark{{background:#f5c54299;color:inherit;border-radius:3px;padding:0 3px}}p{{margin:8px 0}}.s{{font-size:15px;opacity:.7}}</style>
<h1>Czy to gniew?</h1><p>Chodzi o zaznaczone słowo: gniew, nie gniew czy coś innego?</p>{h}""")
