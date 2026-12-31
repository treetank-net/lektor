"""One speaker, the same lines and seeds recorded from different samples of his voice. Usage (venv/od, from bench/, SCRIPT set for a project): sample_page.py PROJECT TAKES_DIR OUT_DIR TITLE NAME=LABEL=SAMPLE.wav ...
TAKES_DIR holds LINE-NAME.wav. First clip_report on every take (the rule: the report comes right after the voices), then a table per sample, then the page: the samples themselves, then each line: the actor and every version. Numbers stay off the page.
With env REFS=DIR (DIR/LINE-x.wav, x = first letter of NAME) every line shows the very samples it was read from (the owner, 2026-12-31).
The likeness is compared with the actor's lines IN THE SCENE; an old sample cut from those very lines has a head start there."""
import html, json, os, subprocess, sys
from pathlib import Path
_a = sys.argv[:]; P, D, O = (Path(x).expanduser() for x in _a[1:4]); TITLE = _a[4]; V = [x.split("=", 2) for x in _a[5:]]; O.mkdir(parents=True, exist_ok=True); sys.argv = ["x", "x", str(P)]
import numpy as np, clip_report as C
S = json.load(open(P / "learn/script/script.json"))["lines"]; K = sorted({f.name[:4] for f in D.glob("[0-9]*-*.wav")}); M = {i["out"][:4]: i["text"] for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}; M.update(json.load(open(Path(os.environ["TEXTS"]).expanduser())) if os.environ.get("TEXTS") else {})  # TEXTS = newer texts than those of the first run
def lines(k):  # which lines of the scene one take speaks: as many as its text covers
    n, o = int(k), []; t = ""
    while t.strip() != M[k].strip() and str(n) in C.T: o.append(str(n)); t += " " + C.T[str(n)][5]; n += 1; t = t.strip()
    return o if t.strip() == M[k].strip() else [str(int(k))]
def put(src, dst, *cut): subprocess.run(["ffmpeg", "-y", "-v", "error", *cut, "-i", str(src), "-af", "loudnorm=I=-19:TP=-2", "-ac", "1", "-ar", "44100", "-b:a", "160k", str(dst)], check=True)
PEOPLE = json.load(open(P / "project.json")).get("people", {}); who = lambda j: str(PEOPLE.get(C.T[j][1], "")).split(",")[0]  # who speaks (promised to the owner, 2026-12-31)
R = {}; rows = ""; esc = html.escape
for k in K:
    L = lines(k); b = f'<button data-f="{k}-aktor.mp3">Aktor</button> '; put(P / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav", O / f"{k}-aktor.mp3", "-ss", str(max(C.T[L[0]][2] - .1, 0)), "-to", str(C.T[L[-1]][3] + .15))
    for n, label, _ in V:
        f = D / f"{k}-{n}.wav"
        if not f.exists(): continue
        R[f"{k}-{n}"] = r = C.one(f, L); print(n, C.say(r), flush=True); put(f, O / f"{k}-{n}.mp3"); b += f'<button data-f="{k}-{n}.mp3">{esc(label)}</button> '
    if os.environ.get("REFS"):
        b += "</p><p>Próbki: "
        for x in dict.fromkeys(n[0] for n, _, _ in V):
            f = Path(os.environ["REFS"]).expanduser() / f"{k}-{x}.wav"
            if f.exists(): put(f, O / f"{k}-probka-{x}.mp3"); b += f'<button data-f="{k}-probka-{x}.mp3">Próbka {x.upper()}</button> '
    rows += f'<div class="k"><b>{K.index(k) + 1}. {esc(who(L[0]))}</b> {esc(M[k])}<p>{b}</p></div>'
json.dump(R, open(O / "report-clips.json", "w"), ensure_ascii=False, indent=1); top = ""; seen = set()
both = [k for k in K if all(f"{k}-{n}" in R and "clip" in R[f"{k}-{n}"] for n, _, _ in V)]
for n, label, s in V:
    X = [R[f"{k}-{n}"] for k in both]; g = lambda h: [h(x["clip"]) for x in X]; w = lambda q: sum(any(z.startswith(q) for z in x["wrong"]) for x in X)
    if X: print(f"== {n:10} {len(X)} lines: like the actor {np.mean(g(lambda c: (c['voice'] or {}).get('like') or 0)):.2f} (himself .56-.65, another man .19-.23), {np.median(g(lambda c: (c['voice'] or {}).get('hz') or 0)):.0f} Hz, moves over {np.median(g(lambda c: c['range'] or 0)):.1f} st; faults: tempo {w('TEMPO')}, stress {w('STRESS')}, flat {w('FLAT?')}, holes {w('HOLE')}, wrong words {w('WORDS')}, extra sound {w('EXTRA')}, ending {w('ENDING')}")
    if s in seen or os.environ.get("REFS"): continue
    seen.add(s); put(Path(s).expanduser(), O / f"probka-{n}.mp3"); top += f'<button data-f="probka-{n}.mp3">{esc(label.split(", ")[-1])}</button> '
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{esc(TITLE)}</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;max-width:820px;margin:24px auto;padding:0 16px}}.k{{margin:0 0 18px}}p{{margin:6px 0}}button{{font:inherit;padding:6px 12px;margin:2px 0;cursor:pointer}}button.on{{outline:3px solid #2a7de1}}</style>
<h1>{esc(TITLE)}</h1>{'' if os.environ.get("REFS") else '<p>Próbki, z których generator bierze głos:</p><p>' + top + '</p><h2>Te same kwestie z każdej próbki</h2>'}{rows}
<script>let a=new Audio();document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{a.pause();document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");a=new Audio(b.dataset.f);a.onended=()=>b.classList.remove("on");a.play()}})</script></html>""")
