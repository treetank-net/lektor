"""X-Voice against today's chain, blind: is it Polish, is it the actor, how does it sound. (venv/od) xv_page.py BENCH_DIR ID,ID [mel]
-> listen/xvoice/index.html (take 0 of every version, not picked by any measure)
or, with "mel", listen/xvoice2/index.html: X-Voice with Edge's melody put on it (xv_melody.py)."""
import json, random, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
MEL = "mel" in sys.argv[3:]
OUT = B / ("listen/xvoice2" if MEL else "listen/xvoice")
OUT.mkdir(parents=True, exist_ok=True)
say = {int(k): v["say"] for k, v in json.load(open(B / "out/film/word-prosody-corpus/length.json")).items()}
N = {"v2": "nowa wersja (Edge + podmiana głosu)", "pool": "X-Voice, dwie kwestie aktora jako próbka",
     "own": "X-Voice, ta sama kwestia po angielsku jako próbka", "edge": "X-Voice, polski głos Edge'a jako próbka (kontrola)"}
if MEL:
    N = {"v2": N["v2"], "raw": "X-Voice bez zmian", "mel": "X-Voice z melodią Edge'a", "both": "X-Voice z melodią i tempem Edge'a"}
rnd, D = random.Random(23 if MEL else 11), []


def mp3(src, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", "loudnorm=I=-20:TP=-2", "-ar", "44100", "-b:a", "128k", str(dst)], check=True)


for i in map(int, sys.argv[2].split(",")):
    mp3(B / f"listen/rezyser/{i:04d}-0-oryginal.wav", OUT / f"{i}o.mp3")
    vs = list(N)
    rnd.shuffle(vs)
    for n, v in enumerate(vs):
        mp3(B / (f"learn/v2/pick/{i:04d}.wav" if v == "v2" else f"learn/xv/mel/{i:04d}-{v}.wav" if MEL else f"learn/xv/vc-out/{i:04d}-{v}-0.wav"), OUT / f"{i}{'abcd'[n]}.mp3")
    D.append({"i": i, "t": say[i], "v": vs})
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>X-Voice</title><style>:root{color-scheme:light dark}
body{font:17px/1.5 system-ui;margin:24px auto;max-width:900px;padding:0 16px}.p{padding:12px 0 18px;border-bottom:1px solid #8885}
.r{margin:14px 0}.q{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:4px 0}.q span{min-width:90px;opacity:.8}audio{width:280px;vertical-align:middle}
button{font:inherit;padding:3px 12px;cursor:pointer}button.on{background:#2563eb;color:#fff}.g{opacity:.8}.c{font:inherit;width:100%;box-sizing:border-box;padding:4px 8px;margin:4px 0}textarea{width:100%;height:170px}</style>
<h1>X-Voice i obecny sposób</h1><p>Głoski: czy słowa są wypowiedziane po polsku. Akcent i melodia: czy zdanie jest dobrze zaakcentowane, tempo i intonacja. Na końcu zobaczysz, co jest czym.</p><div id="l"></div><div id="s"></div>
<script>const D=DATA,G=NAMES,K="lektor-xv-1",Q=[["w","głoski (r, ł…)",[[2,"polska"],[1,"trochę obca"],[0,"obca"]]],["m","akcent i melodia",[[2,"naturalne"],[1,"trochę dziwne"],[0,"złe"]]],["g","ta sama osoba co w oryginale?",[[1,"tak, podobna"],[0,"nie, ktoś inny"]]],["b","brzmienie",[[2,"dobre"],[1,"ujdzie"],[0,"złe"]]]];
let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
function note(id,ph){const c=document.createElement("input");c.className="c";c.placeholder=ph;c.value=A[id]||"";
c.oninput=()=>{A[id]=c.value;try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};return c}
const L=document.getElementById("l");D.forEach(d=>{const e=document.createElement("div");e.className="p";e.innerHTML=`<b>${d.t}</b><div>Oryginał: <audio controls preload="auto" src="${d.i}o.mp3"></audio></div>`;
d.v.forEach((v,k)=>{const r=document.createElement("div");r.className="r";r.innerHTML=`<b>${"ABCD"[k]}</b> <audio controls preload="auto" src="${d.i}${"abcd"[k]}.mp3"></audio> <span class="g" data-t="${G[v]}"></span>`;
Q.forEach(([q,t,o])=>{const w=document.createElement("div");w.className="q";w.innerHTML=`<span>${t}</span>`;o.forEach(([n,x])=>{const b=document.createElement("button"),id=d.i+"-"+v+"-"+q;b.textContent=x;b.dataset.k=id;b.dataset.n=n;
b.onclick=()=>{A[id]=n;try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()};w.append(b)});r.append(w)});r.append(note(d.i+"-"+v+"-c","komentarz (opcjonalnie)"));e.append(r)});L.append(e)});
L.append(note("all-c","uwagi ogólne (opcjonalnie)"));
const esc=t=>t.replace(/&/g,"&amp;").replace(/</g,"&lt;");
function draw(){const T=D.length*16,H=D.reduce((a,d)=>a+d.v.reduce((b,v)=>b+Q.filter(q=>A[d.i+"-"+v+"-"+q[0]]!=null).length,0),0),S=document.getElementById("s");document.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
if(H<T){S.innerHTML=`<p>Ocenione: ${H} z ${T}</p>`;return}document.querySelectorAll(".g").forEach(x=>x.textContent=x.dataset.t);
S.innerHTML=`<p>Skopiuj to do rozmowy:</p><textarea readonly>${D.map(d=>d.v.map(v=>`${d.i} ${v} głoski ${A[d.i+"-"+v+"-w"]} akcent ${A[d.i+"-"+v+"-m"]} głos ${A[d.i+"-"+v+"-g"]} brzmienie ${A[d.i+"-"+v+"-b"]}${A[d.i+"-"+v+"-c"]?" | "+esc(A[d.i+"-"+v+"-c"]):""}`).join("\\n")).join("\\n")}${A["all-c"]?"\\nogólnie: "+esc(A["all-c"]):""}</textarea>`}draw()</script></html>"""
    .replace("lektor-xv-1", "lektor-xv-2" if MEL else "lektor-xv-1").replace("<h1>X-Voice i obecny sposób</h1>", "<h1>X-Voice z melodią Edge'a</h1>" if MEL else "<h1>X-Voice i obecny sposób</h1>").replace("DATA", json.dumps(D, ensure_ascii=False)).replace("NAMES", json.dumps(N, ensure_ascii=False)))
