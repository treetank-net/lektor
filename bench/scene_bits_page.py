"""Short pieces of the scene, versions named openly (owner, 2026-12-25: nobody remembers 4 minutes). Usage: x BENCH -> listen/fragmenty"""
import html, shutil
from scene_full import B, T
O = B / "listen/fragmenty"; assert not (O / "index.html").exists() or "Krótkie fragmenty" in (O / "index.html").read_text(); O.mkdir(exist_ok=True)
for n in ("now", "note", "note2", "acc", "acc2", "acc3", "auto"): shutil.copy(B / f"learn/hand/mix/{n}/dubbing.mp4", O / f"{n}.mp4")
W = [("Które „okropny”?", "Teraz także „PRZEstań” ma akcent. Nr 3 trzyma się niskiego głosu z nagrania i jest w scenie.", "Przestań. Jesteś okropny.", [("okropny-en-4b", "3, poprawione"), ("okropny-pl-7b", "1, poprawione"), ("okropny-en-4", "3, poprzednie")])]
A = [("acc", "przed"), ("auto", "automat")]
F = [("Jesteś okropny", 248.5, 251.1, "Nagranie nr 3; akcenty: „PRZEstań” i „oKROPny”.", A), ("Modlić się trzeba w kościele", 204.5, 208.8, "Pauza przed „chodź”, a samo „chodź” z innego nagrania: mocno i w dół.", A), ("No, kwiaty usychają…", 153.1, 157.7, "„No” już nie opada, tylko prowadzi do „kwiaty”; akcent na „usyCHAją” ten sam.", A), ("No bo późno", 117.9, 120.75, "Doszedł lekki akcent na „BYło”.", A), ("Z radiem wszystko w porządku", 89.9, 93.7, "Wyżej „RAdiem”, a „w porządku” już tylko spokojnie opada.", A), ("Trochę go wyczyści…", 158.2, 161.8, "Akcenty: „TAK”, „wyCZYści” i „NOwy”.", A), ("A przed nami trzy godziny…", 23.6, 26.0, "Akcent: „TRZY”.", A), 
     ("Ciekawe, co się stało…", 143.9, 147.0, "Akcent: „zeSZŁEgo”.", A), 
     ("Dawno cię nie widziałam", 209.0, 211.6, "Akcent: „DAWno”.", A), ("Nadal się boisz", 237.3, 239.1, "Bez zmian wobec „przed”: akcent był niepotrzebny.", A)]
bits = "".join(f"<section><h2>{t}</h2><p>{w}</p><p>" + "".join(f'<button data-w="{f}.wav">▶ {n}</button> ' for f, n in V) + f"</p><p class='s'>{y}</p></section>" for t, w, y, V in W)
h = ""
for t, a, b, why, V in F:
    say = "<br>".join(html.escape(x[5]) for x in T if x[2] >= a - .1 and x[2] < b - .2)
    h += f"<section><h2>{t}</h2><p>{why}</p><p>" + "".join(f'<button data-f="{v}" data-a="{a - 12:.2f}" data-b="{b - 12:.2f}">▶ {n}</button> ' for v, n in V) + f"</p><p class='s'>{say}</p></section>"
h = bits + h
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Krótkie fragmenty</title><style>:root{{color-scheme:light dark}}
body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1150px;padding:0 16px}}.w{{display:flex;gap:28px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start;flex:0 1 520px}}video{{width:100%;display:block}}
.l{{flex:1;min-width:300px}}h1{{margin:0 0 12px}}h2{{font-size:19px;margin:0}}p{{margin:4px 0}}section{{margin-bottom:26px}}.s{{opacity:.7;font-size:15px}}button{{font:inherit;padding:4px 14px;cursor:pointer;margin:2px 4px 2px 0}}button.on{{background:#2563eb;color:#fff}}</style>
<h1>Krótkie fragmenty</h1><div class="w"><div class="v"><video controls preload="auto"></video></div><div class="l">{h}</div></div>
<script>const v=document.querySelector("video");let end=1e9,w=new Audio();v.src="now.mp4";
document.querySelectorAll("[data-w]").forEach(b=>b.onclick=()=>{{document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");v.pause();end=1e9;w.src=b.dataset.w;w.play()}});
document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{{document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");w.pause();v.pause();end=+b.dataset.b;v.src=b.dataset.f+".mp4";v.onloadedmetadata=()=>{{v.currentTime=+b.dataset.a;v.play()}}}});
setInterval(()=>{{if(v.currentTime>=end&&!v.paused){{v.pause();end=1e9}}}},40)</script></html>""")
