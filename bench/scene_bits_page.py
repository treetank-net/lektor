"""Short pieces of the scene, versions named openly (owner, 2026-12-25: nobody remembers 4 minutes). Usage: x BENCH -> listen/fragmenty"""
import html, shutil
from scene_full import B, T
O = B / "listen/fragmenty"; assert not (O / "index.html").exists() or "Krótkie fragmenty" in (O / "index.html").read_text(); O.mkdir(exist_ok=True)
for n in ("now", "other", "ask", "ask2"): shutil.copy(B / f"learn/hand/mix/{n}/dubbing.mp4", O / f"{n}.mp4")
F = [("„Słucham?” jako pytanie", 16.9, 20.4, "Koniec słowa idzie teraz w górę.", [("now", "obecna"), ("ask", "pytanie"), ("ask2", "mocniejsze pytanie")]),
     ("Początek: czy jest mniej drętwo?", 14.0, 27.5, "Ten fragment podobał Ci się w A, czyli przy akcentach na innych słowach.", [("now", "obecna"), ("ask", "akcenty według tekstu"), ("other", "akcenty na innych słowach")]),
     ("Cukierki: pytanie", 41.9, 44.2, "Też pytanie, które wcześniej nie pytało.", [("now", "obecna"), ("ask", "pytanie"), ("ask2", "mocniejsze pytanie")]),
     ("Dziadek", 222.3, 232.2, "Opowieść z popisem, na końcu „Pamiętasz?”.", [("now", "obecna"), ("ask", "akcenty według tekstu")]),
     ("Nadal się boisz. Przestań już!", 237.2, 241.4, "Ten okrzyk, który Ci się spodobał.", [("now", "obecna"), ("ask", "akcenty według tekstu")])]
h = ""
for t, a, b, why, V in F:
    say = "<br>".join(html.escape(x[5]) for x in T if x[2] >= a - .1 and x[2] < b - .2)
    h += f"<section><h2>{t}</h2><p>{why}</p><p>" + "".join(f'<button data-f="{v}" data-a="{a - 12:.2f}" data-b="{b - 12:.2f}">▶ {n}</button> ' for v, n in V) + f"</p><p class='s'>{say}</p></section>"
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Krótkie fragmenty</title><style>:root{{color-scheme:light dark}}
body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1150px;padding:0 16px}}.w{{display:flex;gap:28px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start;flex:0 1 520px}}video{{width:100%;display:block}}
.l{{flex:1;min-width:300px}}h1{{margin:0 0 12px}}h2{{font-size:19px;margin:0}}p{{margin:4px 0}}section{{margin-bottom:26px}}.s{{opacity:.7;font-size:15px}}button{{font:inherit;padding:4px 14px;cursor:pointer;margin:2px 4px 2px 0}}button.on{{background:#2563eb;color:#fff}}</style>
<h1>Krótkie fragmenty</h1><div class="w"><div class="v"><video controls preload="auto"></video></div><div class="l">{h}</div></div>
<script>const v=document.querySelector("video");let end=1e9;v.src="now.mp4";
document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{{document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");v.pause();end=+b.dataset.b;v.src=b.dataset.f+".mp4";v.onloadedmetadata=()=>{{v.currentTime=+b.dataset.a;v.play()}}}});
setInterval(()=>{{if(v.currentTime>=end&&!v.paused){{v.pause();end=1e9}}}},40)</script></html>""")
