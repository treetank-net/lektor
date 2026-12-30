"""Every line of a finished project: the actor in the film / ours in the film, as a page. Usage: pair_page.py PROJECT OUT_DIR"""
import html, json, subprocess, sys
from pathlib import Path
P, O = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(); O.mkdir(parents=True, exist_ok=True); L = json.load(open(P / "lines.json")); F = json.load(open(P / "learn/fit/report.json"))["lines"]; S = json.load(open(P / "learn/script/script.json"))["lines"]; W = json.load(open(P / "project.json"))["people"]; li = ""
for n, m in (("oryginal", "0:a:1"), ("nasz", "0:a:0")): subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(P / "dubbed.mkv"), "-map", m, "-b:a", "192k", str(O / f"{n}.mp3")], check=True)
for l in L:
    k = l[0]; f = F.get(k)
    if not f: continue
    b = f'<button data-n="oryginal" data-a="{max(l[2] - .1, 0):.2f}" data-b="{l[3] + .15:.2f}">Aktor</button> <button data-n="nasz" data-a="{max(f["at"] - .1, 0):.2f}" data-b="{f["at"] + f["len"] + .2:.2f}">Nasz</button>'
    li += f'<div class="k"><b>{int(k) + 1}. {html.escape(W[l[1]].split(",")[0].split(" (")[0])}:</b> {html.escape(" ".join(q["pl"] for q in S[k]["sentences"]))}<p>{b}</p></div>'
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Piwnica: aktor i my</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;max-width:760px;margin:24px auto;padding:0 16px}}.k{{margin:0 0 16px}}p{{margin:4px 0}}button{{font:inherit;padding:5px 14px;cursor:pointer}}button.on{{outline:3px solid #2a7de1}}</style>
<h1>Piwnica: aktor i my</h1><p>Każda kwestia w brzmieniu z filmu. Wersja bez kroku zmiany głosu.</p>{li}<audio id="oryginal" src="oryginal.mp3" preload="auto"></audio><audio id="nasz" src="nasz.mp3" preload="auto"></audio>
<script>let t;const off=()=>{{clearInterval(t);document.querySelectorAll("audio").forEach(a=>a.pause());document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"))}};document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{off();const a=document.getElementById(b.dataset.n);b.classList.add("on");a.currentTime=+b.dataset.a;a.play();t=setInterval(()=>{{if(a.currentTime>=+b.dataset.b)off()}},20)}})</script></html>""")
print(len(L), "lines")
