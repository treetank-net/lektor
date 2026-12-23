"""14 lines, two single choices per line: which sounds best in Polish, which is acted closest to the original (the owner, 12:41:
the earlier "accent" question did not ask about the original). (venv/od) xv14_page.py BENCH_DIR -> listen/czternascie/index.html"""
import json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
sys.argv = ["x", "page", str(B)]
sys.path.insert(0, str(Path(__file__).parent))
from build_xv import K, LINES, P, say  # noqa: E402
OUT = B / "listen/czternascie"
OUT.mkdir(parents=True, exist_ok=True)
old = {int(k): v["say"] for k, v in json.load(open(K / "length.json")).items()}
N = {"v2": "nowa wersja (Edge + podmiana głosu)", "pool": "X-Voice, próbka ogólna", "own": "X-Voice, próbka z tej kwestii"}
rnd, D, jobs = random.Random(1412), [], []
for i in LINES:
    vs = list(N)
    rnd.shuffle(vs)
    jobs.append((B / f"listen/rezyser/{i:04d}-0-oryginal.wav", OUT / f"{i}o.mp3"))
    for n, v in enumerate(vs):
        jobs.append((B / (f"learn/v2/pick/{i:04d}.wav" if v == "v2" else f"learn/xvb/pick/{i:04d}-{v}.wav"), OUT / f"{i}{'abc'[n]}.mp3"))
    D.append({"i": i, "en": P[i]["text"], "v": vs, "t": [old[i] if v == "v2" else say[i] for v in vs]})
with ThreadPoolExecutor(4) as ex:
    list(ex.map(lambda j: subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(j[0]), "-af", "loudnorm=I=-20:TP=-2", "-ar", "44100",
                                          "-b:a", "128k", str(j[1])], check=True), jobs))
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>14 kwestii</title><style>:root{color-scheme:light dark}
body{font:17px/1.5 system-ui;margin:24px auto;max-width:900px;padding:0 16px}.p{padding:16px 0 22px;border-bottom:1px solid #8885}
.r{margin:8px 0}.q{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}.q span{min-width:270px}audio{width:280px;vertical-align:middle}
button{font:inherit;padding:3px 14px;cursor:pointer}button.on{background:#2563eb;color:#fff}.g{opacity:.8}
.c{font:inherit;width:100%;box-sizing:border-box;padding:4px 8px;margin:6px 0}textarea{width:100%;height:300px}</style>
<h1>14 kwestii</h1><p>Najpierw posłuchaj oryginału, potem wersji A, B i C. „Najbliżej oryginału” to ton, nacisk i emocja, nie sama melodia.</p>
<div id="l"></div><div id="s"></div>
<script>const D=DATA,G=NAMES,K="lektor-14-1",Q=[["p","Najlepiej po polsku:"],["o","Zagrane najbliżej oryginału:"]];
let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const save=()=>{try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()},esc=t=>t.replace(/&/g,"&amp;").replace(/</g,"&lt;");
function note(id,ph){const c=document.createElement("input");c.className="c";c.placeholder=ph;c.value=A[id]||"";c.oninput=()=>{A[id]=c.value;save()};return c}
const L=document.getElementById("l");D.forEach(d=>{const e=document.createElement("div");e.className="p";
e.innerHTML=`<b>${d.i}. ${d.en}</b><div class="r">Oryginał <audio controls preload="none" src="${d.i}o.mp3"></audio></div>`+
d.v.map((v,k)=>`<div class="r"><b>${"ABC"[k]}</b> <audio controls preload="none" src="${d.i}${"abc"[k]}.mp3"></audio> ${d.t[k]} <span class="g" data-t="(${G[v]})"></span></div>`).join("");
Q.forEach(([q,t])=>{const w=document.createElement("div");w.className="q";w.innerHTML=`<span>${t}</span>`;[...d.v,"zadna"].forEach((v,k)=>{const b=document.createElement("button");
b.textContent=v=="zadna"?"żadna":"ABC"[k];b.dataset.k=d.i+"-"+q;b.dataset.n=v;b.onclick=()=>{A[d.i+"-"+q]=v;save()};w.append(b)});e.append(w)});
e.append(note(d.i+"-c","komentarz (opcjonalnie)"));L.append(e)});L.append(note("all-c","uwagi ogólne (opcjonalnie)"));
function draw(){const T=D.length*2,H=D.reduce((a,d)=>a+Q.filter(q=>A[d.i+"-"+q[0]]).length,0),S=document.getElementById("s");
document.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
if(H==T)document.querySelectorAll(".g").forEach(x=>x.textContent=x.dataset.t);
S.innerHTML=`<p>Wybrane: ${H} z ${T}. Skopiuj do rozmowy (możesz też przerwać wcześniej):</p><textarea readonly>${D.filter(d=>A[d.i+"-p"]||A[d.i+"-o"]||A[d.i+"-c"]).map(d=>
`${d.i} polski: ${A[d.i+"-p"]?let_(d,A[d.i+"-p"],H==T):"-"} oryginał: ${A[d.i+"-o"]?let_(d,A[d.i+"-o"],H==T):"-"}${A[d.i+"-c"]?" | "+esc(A[d.i+"-c"]):""}`).join("\\n")}${A["all-c"]?"\\nogólnie: "+esc(A["all-c"]):""}</textarea>`}
function let_(d,v,open){return v=="zadna"?"żadna":"ABC"[d.v.indexOf(v)]+(open?"="+v:"")}draw()</script></html>"""
    .replace("DATA", json.dumps(D, ensure_ascii=False)).replace("NAMES", json.dumps(N, ensure_ascii=False)))
(B / "learn/xvb/page-key.json").write_text(json.dumps({d["i"]: d["v"] for d in D}))
print(len(jobs), "clips")
