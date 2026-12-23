"""Blind page for four_melodies.py: per film line the original and the 4 versions (A-D, shuffled), rated twice:
how human (1-5) and how close to the original's acting (1-5). (venv/od) four_page.py BENCH_DIR -> listen/cztery/"""
import json, random, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
L, OUT = B / "learn/four", B / "listen/cztery"
OUT.mkdir(parents=True, exist_ok=True)
T = json.load(open(L / "targets.json"))
G = {"edge": "własna melodia Edge'a", "nn": "jedno zdanie z korpusu", "wide": "obecna, ale szersza", "actor": "melodia aktora"}
rnd, D = random.Random(77), []
def mp3(src, dst, af=""):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af + "loudnorm=I=-20:TP=-2", "-ar", "44100",
                    "-b:a", "128k", str(dst)], check=True)
for i in (5, 48, 10, 32, 27, 6):
    mp3(B / f"listen/rezyser/{i:04d}-0-oryginal.wav", OUT / f"o{i:02d}.mp3")
    vs = list(G)
    rnd.shuffle(vs)
    for k, v in enumerate(vs):
        p = L / f"vc-out/{i:04d}-{v}.wav"
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                 capture_output=True, text=True, check=True).stdout)
        mp3(p, OUT / f"c{i:02d}{'abcd'[k]}.mp3", f"atrim=0:{d - 0.2:.3f},afade=t=out:st={d - 0.23:.3f}:d=0.03,")
    D.append({"i": i, "t": T[str(i)]["text"], "v": vs})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Cztery melodie</title>
<style>:root{color-scheme:light dark}body{font:17px/1.5 system-ui;margin:24px auto;max-width:980px;padding:0 16px}
.p{padding:14px 0 22px;border-bottom:1px solid #8885}.r{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:8px 0}
audio{width:250px}button{font:inherit;width:34px;height:32px;cursor:pointer;margin-right:3px}button.on{background:#2563eb;color:#fff}
.x{opacity:.8}textarea{width:100%;height:160px}td,th{padding:4px 16px 4px 0;text-align:left}</style>
<h1>Cztery melodie tej samej kwestii</h1><p>Dwie oceny od 1 do 5. <b>Ludzkie</b>: czy brzmi jak żywy człowiek.
<b>Jak oryginał</b>: czy jest zagrane tak jak u aktora. Opisy pokażą się po ostatniej ocenie.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,G=GROUPS,K="lektor-cztery-1",N=D.length*8;let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const L=document.getElementById("l"),z=n=>String(n).padStart(2,"0");
D.forEach(d=>{const e=document.createElement("div");e.className="p";e.innerHTML=`<b>${d.t}</b><div class="r">oryginał
<audio controls preload="none" src="o${z(d.i)}.mp3"></audio></div>`;d.v.forEach((v,k)=>{const r=document.createElement("div");r.className="r";
r.innerHTML=`<b>${"ABCD"[k]}</b><audio controls preload="none" src="c${z(d.i)}${"abcd"[k]}.mp3"></audio>`;
[["h","ludzkie"],["o","jak oryginał"]].forEach(([q,t])=>{const s=document.createElement("span");s.append(t+" ");for(let n=1;n<6;n++){
const b=document.createElement("button");b.textContent=n;b.dataset.k=d.i+"-"+v+"-"+q;b.dataset.n=n;b.onclick=()=>{A[b.dataset.k]=n;
try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};s.append(b)}r.append(s)});const x=document.createElement("span");x.className="x";
x.dataset.g=v;r.append(x);e.append(r)});L.append(e)});
function draw(){const done=Object.keys(A).length==N;document.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
const S=document.getElementById("s");if(!done){S.innerHTML=`<p>Ocenione: ${Object.keys(A).length} z ${N}</p>`;return}
document.querySelectorAll(".x").forEach(x=>x.textContent=G[x.dataset.g]);const m=(v,q)=>(D.reduce((a,d)=>a+A[d.i+"-"+v+"-"+q],0)/D.length).toFixed(1);
S.innerHTML=`<h2>Średnie</h2><table><tr><th>melodia</th><th>ludzkie</th><th>jak oryginał</th></tr>${Object.keys(G).map(v=>`<tr><td>${G[v]}</td><td>${m(v,"h")}</td><td>${m(v,"o")}</td></tr>`).join("")}</table>
<p>Skopiuj to do rozmowy:</p><textarea readonly>${D.map(d=>d.v.map(v=>`${d.i} ${v} ${A[d.i+"-"+v+"-h"]} ${A[d.i+"-"+v+"-o"]}`).join("\\n")).join("\\n")}</textarea>`}draw()</script>"""
    .replace("DATA", json.dumps(D, ensure_ascii=False)).replace("GROUPS", json.dumps(G, ensure_ascii=False)))
print(len(D), "lines")
