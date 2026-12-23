"""Blind page for four_melodies.py: per film line the original and the 4 versions (A-D, shuffled), rated
1-5 for how human they sound, plus an optional pick per line: closest to the original's acting (owner 08:45: grading
fidelity per clip is not doable by ear; a button plays the original and then the version). (venv/od) four_page.py BENCH_DIR -> listen/cztery/"""
import json, random, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
L, OUT = B / "learn/four", B / "listen/cztery"
OUT.mkdir(parents=True, exist_ok=True)
T = json.load(open(L / "targets.json"))
EN = {l["id"]: l["text"] for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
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
    D.append({"i": i, "t": T[str(i)]["text"], "en": EN[i], "v": vs})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Cztery melodie</title>
<style>:root{color-scheme:light dark}body{font:17px/1.5 system-ui;margin:24px auto;max-width:980px;padding:0 16px}
.p{padding:14px 0 22px;border-bottom:1px solid #8885}.r{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:8px 0}
audio{width:250px}button{font:inherit;width:34px;height:32px;cursor:pointer;margin-right:3px}button.w{width:auto;padding:0 10px}.o{background:#8882;padding:8px;border-radius:6px}button.on{background:#2563eb;color:#fff}
.x{opacity:.8}textarea{width:100%;height:160px}td,th{padding:4px 16px 4px 0;text-align:left}</style>
<h1>Cztery melodie tej samej kwestii</h1><p>Oceń od 1 do 5, czy brzmi jak żywy człowiek. Przycisk
<b>oryginał → wersja</b> gra jedno po drugim. Wybór „najbliżej oryginału” jest nieobowiązkowy: zaznacz tylko tam, gdzie słyszysz różnicę.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,G=GROUPS,K="lektor-cztery-1";let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const L=document.getElementById("l"),z=n=>String(n).padStart(2,"0"),mk=(t,f)=>{const b=document.createElement("button");b.textContent=t;b.onclick=f;return b};
const save=()=>{try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};
document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()}),true);
D.forEach(d=>{const e=document.createElement("div");e.className="p";e.innerHTML=`<b>${d.t}</b><div class="x">${d.en}</div><div class="r o"><b>oryginał</b>
<audio controls preload="auto" src="o${z(d.i)}.mp3"></audio></div>`;const og=e.querySelector("audio");d.v.forEach((v,k)=>{const r=document.createElement("div");r.className="r";
r.innerHTML=`<b>${"ABCD"[k]}</b><audio controls preload="auto" src="c${z(d.i)}${"abcd"[k]}.mp3"></audio>`;const au=r.querySelector("audio");
const two=mk("oryginał → wersja",()=>{og.currentTime=0;og.onended=()=>{og.onended=null;setTimeout(()=>{au.currentTime=0;au.play()},250)};og.play()});two.className="w";r.append(two);
const s=document.createElement("span");s.append("ludzkie ");for(let n=1;n<6;n++){const b=mk(n,()=>{A[d.i+"-"+v+"-h"]=n;save()});b.dataset.k=d.i+"-"+v+"-h";b.dataset.n=n;s.append(b)}r.append(s);
const c=mk("najbliżej oryginału",()=>{const q=d.i+"-best";if(A[q]==v)delete A[q];else A[q]=v;save()});c.className="w";c.dataset.k=d.i+"-best";c.dataset.n=v;r.append(c);
const x=document.createElement("span");x.className="x g";x.dataset.g=v;r.append(x);e.append(r)});L.append(e)});
function draw(){const N=D.length*4,H=Object.keys(A).filter(k=>k.endsWith("-h")).length;document.querySelectorAll("button[data-k]").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
const S=document.getElementById("s");if(H<N){S.innerHTML=`<p>Ocenione: ${H} z ${N}</p>`;return}
document.querySelectorAll(".g").forEach(x=>x.textContent=G[x.dataset.g]);const m=v=>(D.reduce((a,d)=>a+A[d.i+"-"+v+"-h"],0)/D.length).toFixed(1);
S.innerHTML=`<h2>Wynik</h2><table><tr><th>melodia</th><th>ludzkie</th><th>najbliżej oryginału</th></tr>${Object.keys(G).map(v=>`<tr><td>${G[v]}</td><td>${m(v)}</td><td>${D.filter(d=>A[d.i+"-best"]==v).length}</td></tr>`).join("")}</table>
<p>Skopiuj to do rozmowy:</p><textarea readonly>${D.map(d=>d.v.map(v=>`${d.i} ${v} ${A[d.i+"-"+v+"-h"]}${A[d.i+"-best"]==v?" najbliżej":""}`).join("\\n")).join("\\n")}</textarea>`}draw()</script>"""
    .replace("DATA", json.dumps(D, ensure_ascii=False)).replace("GROUPS", json.dumps(G, ensure_ascii=False)))
print(len(D), "lines")
