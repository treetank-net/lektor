"""Short pieces of the scene, versions named openly (owner, 2026-12-25: nobody remembers 4 minutes). Usage: x BENCH -> listen/fragmenty"""
import html, shutil
from scene_full import B, T
O = B / "listen/fragmenty"; assert not (O / "index.html").exists() or "Krótkie fragmenty" in (O / "index.html").read_text(); O.mkdir(exist_ok=True)
for n in ("now", "dir", "note", "note2"): shutil.copy(B / f"learn/hand/mix/{n}/dubbing.mp4", O / f"{n}.mp4")
PR, NW = ("prev", "poprzednia"), ("note", "nowa")
F = [("Dziadek", 222.4, 230.8, "Całe „a dziadek”, więcej melodii w obu zdaniach, wysokie „chło” i niskie „-pcze”, rosnące „bę”, równe „się smażył”, rosnące „pie”.", [("dir", "przedostatnia"), PR, NW]),
     ("Zmiana czasu w scenie", 14.1, 17.4, "Bez pauzy po „być”, z opadnięciem na „-na”.", [PR, NW]),
     ("No już ósma", 18.4, 20.95, "Dłuższe „już”, sklejone z „no”.", [("prev", "poprzednia, jednym ciągiem"), ("note", "nowa, jednym ciągiem"), ("prev2", "poprzednie „Nooo”"), ("note2", "nowe „Nooo”")]),
     ("Ja nie. Ja nawet…", 48.8, 52.1, "Dłuższe „ja nie”, „nie” opada jak koniec zdania.", [PR, NW]),
     ("…i sześć godzin jazdy", 54.0, 58.2, "Bez dziwnej przerwy między „i” a „sześć”.", [PR, NW])]
from stress_means import V as ST
h = "<section><h2>Czym się akcentuje: „powinna”</h2><p>To samo zdanie. W dół coraz dłuższe „w”, w prawo coraz dłuższe „n”. „o” wszędzie ciut dłuższe. Melodia ta sama.</p><p>" + "".join(f'<button data-w="akcent-{k}.wav">▶ {n}</button> ' + ("<br>" if k % 3 == 0 else "") for k, (n, *_) in enumerate(ST)) + "</p><p class='s'>Zmiana czasu powinna być pierwszego dnia lata.</p></section>"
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
