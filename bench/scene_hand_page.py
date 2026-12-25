"""One page: the scene in three versions, names hidden until asked. Usage: x BENCH -> listen/scena-akcenty"""
import html, json, random, shutil
from scene_full import B, T
from scene_hand import OWN, PICK
from score_hand import S
O = B / "listen/scena-akcenty"; O.mkdir(exist_ok=True); V = ["now", "mine", "other"]; random.Random(20261225).shuffle(V)
N = {"now": "obecna scena", "mine": "akcenty według mojego czytania tekstu", "other": "takie same akcenty, ale na innych słowach (kontrola)"}
for k, v in zip("ABC", V): shutil.copy(B / f"learn/hand/mix/{v}/dubbing.mp4", O / f"{k}.mp4")
who = {"S0": "Barbra", "S1": "Johnny", "R": "radio"}
li = "".join(f'<p><button data-t="{max(t[2] - 12.5, 0):.1f}">{int(t[2] - 12) // 60}:{int(t[2] - 12) % 60:02d}</button> <b>{who[t[1]]}:</b> {html.escape(t[5])}</p>' for t in T)
P = (B / "listen/cala/index.html").read_text(); css = P[P.index("<style>"):P.index("</style>") + 8]
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Scena: trzy wersje</title>{css}<h1>Scena: trzy wersje</h1>
<div class="w"><div class="v"><p id="m"></p><video controls preload="auto"></video><p>Przełączanie nie przerywa filmu.</p><p><button id="r">Pokaż, co jest czym</button></p><p id="k" hidden>{"<br>".join(f"{k}: {N[v]}" for k, v in zip("ABC", V))}</p></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),m=document.getElementById("m");
function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.textContent==n))}}
["A","B","C"].forEach(n=>{{const b=document.createElement("button");b.textContent=n;b.onclick=()=>go(n);m.append(b)}});
document.querySelectorAll("[data-t]").forEach(b=>b.onclick=()=>{{v.currentTime=+b.dataset.t;v.play()}});document.getElementById("r").onclick=()=>document.getElementById("k").hidden=false;go("A")</script></html>""")
print(dict(zip("ABC", V)))
