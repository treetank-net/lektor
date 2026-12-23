"""Does the r measure hear what the owner hears? Lines he flagged; per line: today's version and the best-measured take of
each fix, shuffled. (venv/od) r_page.py BENCH_DIR -> listen/er/index.html"""
import json, random, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
L, OUT = B / "learn/rfix", B / "listen/er"
OUT.mkdir(parents=True, exist_ok=True)
T, G = json.load(open(B / "learn/four/targets.json")), json.load(open(L / "gop.json"))
N = {"film": "obecnie", "slowb": "zwolnione przed podmianą", "polish2": "polska próbka aktora", "longr": "polska próbka i wydłużone r"}
W = {"48": "strasznie, bałaś", "6": "naprawdę, wkurzało, robiłbyś", "10": "drogi", "27": "Patrz, straciłem, przez", "54": "Zaraz, przyjdą, Barbaro"}
rnd, D = random.Random(4), []
r = lambda i, v, k: min(x[1] for x in G[f"{i}|{v}|{k}"]["r"])
for i, w in W.items():
    vs = [(v, 0 if v == "film" else max(range(3), key=lambda k: r(i, v, k))) for v in N]
    rnd.shuffle(vs)
    for n, (v, k) in enumerate(vs):
        p = L / f"vc-out/{i}-{v}-{k}.wav"
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-af", f"atrim=0:{d - 0.2:.3f},afade=t=out:st={d - 0.23:.3f}:d=0.03,loudnorm=I=-20:TP=-2",
                        "-ar", "44100", "-b:a", "128k", str(OUT / f"r{i}{'abcd'[n]}.mp3")], check=True)
    D.append({"i": i, "t": T[i]["text"], "w": w, "v": [v for v, _ in vs], "m": [round(r(i, v, k), 1) for v, k in vs]})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Polskie r</title><style>:root{color-scheme:light dark}
body{font:17px/1.5 system-ui;margin:24px auto;max-width:900px;padding:0 16px}.p{padding:12px 0 18px;border-bottom:1px solid #8885}
.r{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:8px 0}audio{width:260px}button{font:inherit;padding:4px 12px;margin-right:4px;cursor:pointer}
button.on{background:#2563eb;color:#fff}.x{opacity:.8}textarea{width:100%;height:140px}td,th{padding:4px 16px 4px 0;text-align:left}</style>
<h1>Czy wymowa jest polska?</h1><p>Słuchaj tylko wymowy, głównie „r” i „ł” w podanych słowach. Melodię pomiń.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,G=NAMES,K="lektor-er-1",C=[[2,"polska"],[1,"trochę obca"],[0,"obca"]];let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const L=document.getElementById("l");D.forEach(d=>{const e=document.createElement("div");e.className="p";e.innerHTML=`<b>${d.t}</b><div class="x">${d.w}</div>`;
d.v.forEach((v,k)=>{const r=document.createElement("div");r.className="r";r.innerHTML=`<b>${"ABCD"[k]}</b><audio controls preload="auto" src="r${d.i}${"abcd"[k]}.mp3"></audio><span></span><span class="x g"></span>`;
r.querySelector(".g").dataset.t=`${G[v]}, miara r ${d.m[k]}`;C.forEach(([n,t])=>{const b=document.createElement("button");b.textContent=t;b.dataset.k=d.i+"-"+v;b.dataset.n=n;
b.onclick=()=>{A[d.i+"-"+v]=n;try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};r.querySelector("span").append(b)});e.append(r)});L.append(e)});
function draw(){const N=D.length*4,H=Object.keys(A).length,S=document.getElementById("s");document.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
if(H<N){S.innerHTML=`<p>Ocenione: ${H} z ${N}</p>`;return}document.querySelectorAll(".g").forEach(x=>x.textContent=x.dataset.t);
S.innerHTML=`<h2>Wynik (0 obca, 2 polska)</h2><table>${Object.keys(G).map(v=>`<tr><td>${G[v]}</td><th>${(D.reduce((a,d)=>a+A[d.i+"-"+v],0)/D.length).toFixed(1)}</th></tr>`).join("")}</table>
<p>Skopiuj to do rozmowy:</p><textarea readonly>${D.map(d=>d.v.map((v,k)=>`${d.i} ${v} ${d.m[k]} ${A[d.i+"-"+v]}`).join("\\n")).join("\\n")}</textarea>`}draw()</script>"""
    .replace("DATA", json.dumps(D, ensure_ascii=False)).replace("NAMES", json.dumps(N, ensure_ascii=False)))
for d in D:
    print(d["i"], dict(zip(d["v"], d["m"])))
