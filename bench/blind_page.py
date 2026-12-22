"""Blind A/B page: does UTMOS agree with the owner's ear? (owner 2026-12-23 00:28)
Pairs = the same nEMO sentence in two versions from learn/abs/transplant/<version>/; no labels or scores until the end.
usage: blind_page.py BENCH_DIR -> listen/slepy/index.html (corpus audio: stays in the cache)"""
import json, random, statistics, subprocess, sys
from pathlib import Path

B = Path(sys.argv[1]).expanduser()
T, OUT = B / "learn/abs/transplant", B / "listen/slepy"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"human": "człowiek", "edge": "sam Edge", "pitch": "Edge + melodia człowieka", "vc": "po podmianie głosu",
         "cur": "Edge + melodia i tempo człowieka", "p_flat": "Edge z płaską melodią"}
KINDS = [("human", "edge", 3), ("human", "vc", 2), ("edge", "vc", 2), ("cur", "vc", 3), ("edge", "pitch", 2),
         ("pitch", "p_flat", 2)]
S = {v: {Path(k).stem: x["utmos"] for k, x in json.load(open(T / f"mos-{v}.json")).items() if "utmos" in x} for v in NAMES}
text = {}
for l in open(B / "corpora/nEMO/meta.jsonl"):
    d = json.loads(l)
    text[d["file_id"]] = d["raw_text"]
rnd = random.Random(23)
pairs, used = [], {}
for a, b, n in KINDS:
    ids = sorted(set(S[a]) & set(S[b]))
    rnd.shuffle(ids)
    ids.sort(key=lambda f: used.get(f, 0))  # spread the sentences; not chosen by score
    for f in ids[:n]:
        used[f] = used.get(f, 0) + 1
        x = [a, b]
        rnd.shuffle(x)
        pairs.append((f, x))
rnd.shuffle(pairs)
data = []
for k, (f, x) in enumerate(pairs):
    for side, v in zip("ab", x):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(T / v / f"{f}.wav"), "-af",
                        "loudnorm=I=-20:TP=-2", "-ar", "44100", "-b:a", "128k", str(OUT / f"p{k + 1:02d}{side}.mp3")], check=True)
    data.append({"id": f, "t": text[f], "v": x, "n": [NAMES[v] for v in x], "u": [round(S[v][f], 2) for v in x]})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Ślepy test</title>
<style>:root{color-scheme:light dark}body{font:17px/1.5 system-ui;margin:24px auto;max-width:820px;padding:0 16px}
.p{padding:14px 0;border-bottom:1px solid #8885}.r{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0}
audio{width:300px}button{font:inherit;padding:6px 14px;cursor:pointer}button.on{background:#2563eb;color:#fff}
.x{font-size:15px;opacity:.85}textarea{width:100%;height:120px}</style>
<h1>Który brzmi naturalniej?</h1><p>To samo zdanie w dwóch wersjach. Oceń, co brzmi bardziej jak żywy człowiek, a nie co
jest ładniejsze. Wyniki pokażą się po ostatniej parze.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,K="lektor-slepy-1";let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const L=document.getElementById("l"),C=[["a","A"],["b","B"],["=","bez różnicy"]];
D.forEach((d,i)=>{const e=document.createElement("div"),n="p"+String(i+1).padStart(2,"0");e.className="p";
e.innerHTML=`<b>${i+1}. ${d.t}</b><div class="r">A <audio controls preload="none" src="${n}a.mp3"></audio></div>
<div class="r">B <audio controls preload="none" src="${n}b.mp3"></audio></div><div class="r b"></div><div class="x"></div>`;
C.forEach(([v,t])=>{const b=document.createElement("button");b.textContent=t;b.dataset.v=v;b.onclick=()=>{A[i]=v;
try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};e.querySelector(".b").append(b)});L.append(e)});
function draw(){const done=D.every((_,i)=>A[i]);let ok=0,n=0,eq=0,o=[];[...L.children].forEach((e,i)=>{const d=D[i];
e.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[i]==b.dataset.v));if(!done)return;
const w=d.u[0]>d.u[1]?"a":"b";if(A[i]=="=")eq++;else{n++;if(A[i]==w)ok++}
e.querySelector(".x").textContent=`A: ${d.n[0]}, UTMOS ${d.u[0]} · B: ${d.n[1]}, UTMOS ${d.u[1]}`;
o.push(`${i+1} ${d.id} A=${d.v[0]}(${d.u[0]}) B=${d.v[1]}(${d.u[1]}) wybór=${A[i]}`)});
document.getElementById("s").innerHTML=done?`<h2>UTMOS zgodził się z tobą w ${ok} z ${n} par</h2><p>Bez różnicy: ${eq}.
Zgadywanie dałoby około połowy. Skopiuj to do rozmowy:</p><textarea readonly>${o.join("\\n")}</textarea>`:
`<p>Ocenione: ${Object.keys(A).length} z ${D.length}</p>`}draw()</script>""".replace("DATA", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
print(len(data), "pairs; |UTMOS gap| median", round(statistics.median(abs(d["u"][0] - d["u"][1]) for d in data), 2),
      "min", round(min(abs(d["u"][0] - d["u"][1]) for d in data), 2))
print({v: round(statistics.mean(S[v].values()), 2) for v in NAMES})
