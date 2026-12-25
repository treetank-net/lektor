"""Short pieces of the scene, versions named openly (owner, 2026-12-25: nobody remembers 4 minutes). Usage: x BENCH -> listen/fragmenty"""
import html, shutil
from scene_full import B, T
O = B / "listen/fragmenty"; assert not (O / "index.html").exists() or "Krótkie fragmenty" in (O / "index.html").read_text(); O.mkdir(exist_ok=True)
for n in ("now", "note", "note2", "acc", "acc2", "acc3"): shutil.copy(B / f"learn/hand/mix/{n}/dubbing.mp4", O / f"{n}.mp4")
W = [("Powinna: ciszej „w”", "Wszystko inne bez zmian.", "Zmiana czasu powinna być pierwszego dnia lata.", [("akcent-0", "GOLDEN dotąd"), ("akcent-1", "„w” ciut ciszej"), ("akcent-2", "„w” wyraźnie ciszej")])]
F = [("W piekle", 226.0, 230.5, "Samo przejście „i→e” nie jest już rozciągnięte.", [("acc-prev", "poprzednia"), ("acc", "długie „e”, cichnie przed „kle”"), ("acc2", "„i” i „e” razem dłuższe"), ("acc3", "bez wydłużania")]),
     ("No już ósma", 18.4, 20.95, "Czyste „no” ze starego nagrania, płynne „już” z nowego. „O” dłuższe i z melodią.", [("acc-prev", "poprzednia"), ("acc", "nojuż"), ("acc3", "nooojuż")]),
     ("Cukierki", 42.1, 45.0, "Teraz mocno: niskie „zo”, wysokie „sta”, długie „s” i „ł”.", [("note", "stara"), ("acc", "nowa")]),
     ("Ja nie. Ja nawet…", 48.8, 52.1, "„e” zjeżdża dużo niżej.", [("acc-prev", "poprzednia"), ("acc", "nowa")])]
h = "".join(f"<section><h2>{t}</h2><p>{w}</p><p>" + "".join(f'<button data-w="{f}.wav">▶ {n}</button> ' for f, n in V) + f"</p><p class='s'>{y}</p></section>" for t, w, y, V in W)
for t, a, b, why, V in F:
    say = "<br>".join(html.escape(x[5]) for x in T if x[2] >= a - .1 and x[2] < b - .2)
    h += f"<section><h2>{t}</h2><p>{why}</p><p>" + "".join(f'<button data-f="{v}" data-a="{a - 12:.2f}" data-b="{b - 12:.2f}">▶ {n}</button> ' for v, n in V) + f"</p><p class='s'>{say}</p></section>"
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Krótkie fragmenty</title><style>:root{{color-scheme:light dark}}
body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1150px;padding:0 16px}}.w{{display:flex;gap:28px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start;flex:0 1 520px}}video{{width:100%;display:block}}
.l{{flex:1;min-width:300px}}h1{{margin:0 0 12px}}h2{{font-size:19px;margin:0}}p{{margin:4px 0}}section{{margin-bottom:26px}}.s{{opacity:.7;font-size:15px}}button{{font:inherit;padding:4px 14px;cursor:pointer;margin:2px 4px 2px 0}}button.on{{background:#2563eb;color:#fff}}</style>
<h1>Krótkie fragmenty</h1><div class="w"><div class="v"><video controls preload="auto"></video></div><div class="l">{h}</div></div>
<script>const v=document.querySelector("video");let end=1e9,w=new Audio();v.src="now.mp4";
document.querySelectorAll("[data-w]").forEach(b=>b.onclick=()=>{{document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");v.pause();end=1e9;w.src=b.dataset.w;w.play()}});
document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{{document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");w.pause();v.pause();end=+b.dataset.b;v.src=b.dataset.f+".mp4";v.onloadedmetadata=()=>{{v.currentTime=+b.dataset.a;v.play()}}}});
setInterval(()=>{{if(v.currentTime>=end&&!v.paused){{v.pause();end=1e9}}}},40)</script></html>""")
