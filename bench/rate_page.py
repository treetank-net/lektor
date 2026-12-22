"""Blind absolute rating page for the 2x2 score x voice-sample test (bench/cross_vc.py), with human and Edge anchors.
usage: (venv/od) rate_page.py BENCH_DIR -> listen/ocena/index.html (corpus audio: stays in the cache)"""
import json, random, subprocess, sys
from pathlib import Path

B = Path(sys.argv[1]).expanduser()
L, T, K, OUT = B / "learn/cross", B / "learn/abs/transplant", B / "out/film/word-prosody-corpus", B / "listen/ocena"
OUT.mkdir(parents=True, exist_ok=True)
meta = {d["file_id"]: d["raw_text"] for d in map(json.loads, open(B / "corpora/nEMO/meta.jsonl"))}
G = {"corp__clean": "idealna partytura, czysty głos", "corp__film": "idealna partytura, głos z filmu",
     "film__clean": "partytura z filmu, czysty głos", "film__film": "partytura z filmu, głos z filmu",
     "human": "człowiek", "edge": "sam Edge"}
clips, cor = [], []
for p in sorted((L / "vc-out").glob("*.wav")):
    src, v = p.stem.split("__")
    kind, i = src.split("-", 1)
    if kind == "corp" and i not in cor:
        cor.append(i)
    t = meta[i] if kind == "corp" else " ".join(w[0] for w in json.load(open(K / f"{i}-edge.json")))
    clips.append((f"{kind}__{v}", i, t, p, True))
for i in cor[:3]:
    clips.append(("human", i, meta[i], T / "human" / f"{i}.wav", False))
for i in cor[3:6]:
    clips.append(("edge", i, meta[i], T / "edge" / f"{i}.wav", False))
rnd = random.Random(11)
for _ in range(5000):  # the same sentence never twice in a row
    rnd.shuffle(clips)
    if all(a[1] != b[1] for a, b in zip(clips, clips[1:])):
        break
data = []
for k, (g, i, t, p, vc) in enumerate(clips):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                               capture_output=True, text=True, check=True).stdout)
    cut = f"atrim=0:{dur - 0.2:.3f},afade=t=out:st={dur - 0.23:.3f}:d=0.03," if vc else ""  # VC click in the padding
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-af", cut + "loudnorm=I=-20:TP=-2", "-ar", "44100",
                    "-b:a", "128k", str(OUT / f"k{k + 1:02d}.mp3")], check=True)
    data.append({"g": g, "i": i, "t": t})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Ocena klipów</title>
<style>:root{color-scheme:light dark}body{font:17px/1.5 system-ui;margin:24px auto;max-width:860px;padding:0 16px}
.p{padding:12px 0;border-bottom:1px solid #8885}.r{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
audio{width:280px}button{font:inherit;padding:5px 12px;cursor:pointer}button.on{background:#2563eb;color:#fff}
.x{font-size:15px;opacity:.85}textarea{width:100%;height:160px}td,th{padding:4px 14px 4px 0;text-align:left}</style>
<h1>Jak bardzo brzmi to jak żywy człowiek?</h1><p>Oceniaj samą mowę: melodię, tempo, wymowę. Szum i stare brzmienie nagrania
pomiń. Klipy są wymieszane, a opisy pokażą się po ostatnim.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,G=GROUPS,K="lektor-ocena-1";let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const L=document.getElementById("l"),C=[[1,"beznadziejne"],[2,"słabe"],[3,"ujdzie"],[4,"dobre"],[5,"jak człowiek"]];
D.forEach((d,i)=>{const e=document.createElement("div");e.className="p";
e.innerHTML=`<b>${i+1}. ${d.t}</b><div class="r"><audio controls preload="none" src="k${String(i+1).padStart(2,"0")}.mp3"></audio></div><div class="r b"></div><div class="x"></div>`;
C.forEach(([v,t])=>{const b=document.createElement("button");b.textContent=t;b.dataset.v=v;b.onclick=()=>{A[i]=v;
try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};e.querySelector(".b").append(b)});L.append(e)});
function draw(){const done=D.every((_,i)=>A[i]),m={},o=[];[...L.children].forEach((e,i)=>{const d=D[i];
e.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[i]==b.dataset.v));if(!done)return;
(m[d.g]=m[d.g]||[]).push(A[i]);e.querySelector(".x").textContent=G[d.g];o.push(`${i+1} ${d.g} ${d.i} ${A[i]}`)});
document.getElementById("s").innerHTML=done?`<h2>Średnie oceny (1–5)</h2><table>${Object.keys(G).map(g=>`<tr><td>${G[g]}</td><th>${(m[g].reduce((a,b)=>a+b)/m[g].length).toFixed(1)}</th><td>${m[g].join(" ")}</td></tr>`).join("")}</table>
<p>Skopiuj to do rozmowy:</p><textarea readonly>${o.join("\\n")}</textarea>`:`<p>Ocenione: ${Object.keys(A).length} z ${D.length}</p>`}draw()</script>"""
    .replace("DATA", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")).replace("GROUPS", json.dumps(G, ensure_ascii=False)))
print(len(data), "clips", {g: sum(d["g"] == g for d in data) for g in G}, "same in a row:", sum(a[1] == b[1] for a, b in zip(clips, clips[1:])))
