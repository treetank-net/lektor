"""Round 3: what is in the scene now against the best new takes (picked by hand from the measures: whole ending, all words, melody
near the actor), one question: which goes into the film.
(venv/od) r3_page.py BENCH_DIR -> listen/runda3/index.html"""
import json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
B = Path(sys.argv[1]).expanduser()
sys.argv = ["x", "page", str(B), "r3"]
sys.path.insert(0, str(Path(__file__).parent))
from build_xv import K, LINES, P, say  # noqa: E402
OUT = B / "listen/runda3"
OUT.mkdir(parents=True, exist_ok=True)
old = {int(k): v["say"] for k, v in json.load(open(K / "length.json")).items()}
OLD = {52: "xvc/pick/0052-n2", 7: "xvc/pick/0007-n1", 27: "xvc/pick/0027-n1", 42: "xvc/pick/0042-n2", 20: "xvc/pick/0020-n2",
       6: "xvc/pick/0006-n1", 59: "xvc/pick/0059-n2"}
NEWT = {52: ("own-8", "own-9", "as54-5"), 7: ("own-5", "own-4", "as32-2"), 27: ("as32-5", "as32-0"), 42: ("own-5", "own-4"),
        20: ("own-3",), 6: ("own-3",), 59: ("own-5",)}
N = {"old": "teraz w scenie", "own": "nowa, próbka: ta sama kwestia", "as54": "nowa, próbka: kwestia 54", "as32": "nowa, próbka: kwestia 32"}
old[6] = "Cóż, gdyby cię to naprawdę wkurzało, nie robiłbyś tego."
rnd, D, jobs = random.Random(303), [], []
for i in LINES:
    vs = ["old", *NEWT[i]]
    rnd.shuffle(vs)
    jobs.append((B / f"listen/rezyser/{i:04d}-0-oryginal.wav", OUT / f"{i}o.mp3"))
    for n, v in enumerate(vs):
        jobs.append((B / f"learn/{OLD[i] if v == 'old' else f'xvd/vc-out/{i:04d}-{v}'}.wav", OUT / f"{i}{'abcd'[n]}.mp3"))
    D.append({"i": i, "en": P[i]["text"], "v": vs, "t": [old[i] if v == "old" and i == 6 else say[i] for v in vs]})
with ThreadPoolExecutor(4) as ex:
    list(ex.map(lambda j: subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(j[0]), "-af", "loudnorm=I=-20:TP=-2", "-ar", "44100",
                                          "-b:a", "128k", str(j[1])], check=True), jobs))
(OUT / "index.html").write_text("""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Runda 3</title><style>:root{color-scheme:light dark}
body{font:17px/1.5 system-ui;margin:24px auto;max-width:900px;padding:0 16px}.p{padding:16px 0 22px;border-bottom:1px solid #8885}
.r{margin:8px 0}.q{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}.q span{min-width:130px}audio{width:280px;vertical-align:middle}
button{font:inherit;padding:3px 14px;cursor:pointer}button.on{background:#2563eb;color:#fff}.g{opacity:.8}
.c{font:inherit;width:100%;box-sizing:border-box;padding:4px 8px;margin:6px 0}textarea{width:100%;height:300px}</style>
<h1>Runda 3: 7 kwestii</h1><p>Wśród wersji jest ta, która jest teraz w scenie. Którą bierzemy do filmu?</p>
<div id="l"></div><div id="s"></div>
<script>const D=DATA,G=NAMES,K="lektor-r3-1",Q=[["f","Do filmu biorę:"]];
let A={};try{A=JSON.parse(localStorage[K]||"{}")}catch(e){}
const save=()=>{try{localStorage[K]=JSON.stringify(A)}catch(e){}draw()},esc=t=>t.replace(/&/g,"&amp;").replace(/</g,"&lt;");
function note(id,ph){const c=document.createElement("input");c.className="c";c.placeholder=ph;c.value=A[id]||"";c.oninput=()=>{A[id]=c.value;save()};return c}
const L=document.getElementById("l");D.forEach(d=>{const e=document.createElement("div");e.className="p";
e.innerHTML=`<b>${d.i}. ${d.en}</b><div class="r">Oryginał <audio controls preload="none" src="${d.i}o.mp3"></audio></div>`+
d.v.map((v,k)=>`<div class="r"><b>${"ABCD"[k]}</b> <audio controls preload="none" src="${d.i}${"abcd"[k]}.mp3"></audio> ${d.t[k]} <span class="g" data-t="(${G[v.split("-")[0]]})"></span></div>`).join("");
Q.forEach(([q,t])=>{const w=document.createElement("div");w.className="q";w.innerHTML=`<span>${t}</span>`;[...d.v,"zadna"].forEach((v,k)=>{const b=document.createElement("button");
b.textContent=v=="zadna"?"żadna":"ABCD"[k];b.dataset.k=d.i+"-"+q;b.dataset.n=v;b.onclick=()=>{A[d.i+"-"+q]=v;save()};w.append(b)});e.append(w)});
e.append(note(d.i+"-c","komentarz (opcjonalnie)"));L.append(e)});L.append(note("all-c","uwagi ogólne (opcjonalnie)"));
function draw(){const T=D.length,H=D.reduce((a,d)=>a+Q.filter(q=>A[d.i+"-"+q[0]]).length,0),S=document.getElementById("s");
document.querySelectorAll("button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]==b.dataset.n));
if(H==T)document.querySelectorAll(".g").forEach(x=>x.textContent=x.dataset.t);
S.innerHTML=`<p>Wybrane: ${H} z ${T}. Skopiuj do rozmowy (możesz też przerwać wcześniej):</p><textarea readonly>${D.filter(d=>A[d.i+"-f"]||A[d.i+"-c"]).map(d=>
`${d.i}: ${A[d.i+"-f"]?let_(d,A[d.i+"-f"],H==T):"-"}${A[d.i+"-c"]?" | "+esc(A[d.i+"-c"]):""}`).join("\\n")}${A["all-c"]?"\\nogólnie: "+esc(A["all-c"]):""}</textarea>`}
function let_(d,v,open){return v=="zadna"?"żadna":"ABCD"[d.v.indexOf(v)]+(open?"="+v:"")}draw()</script></html>"""
    .replace("DATA", json.dumps(D, ensure_ascii=False)).replace("NAMES", json.dumps(N, ensure_ascii=False)))
(B / "learn/xvd/page-key.json").write_text(json.dumps({d["i"]: d["v"] for d in D}))
print(len(jobs), "clips")
