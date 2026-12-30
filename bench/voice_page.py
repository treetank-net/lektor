"""Ten lines for the goal: the actor / our clip before the voice step / after it. Usage (venv/od, from bench/, DIRECT set): voice_page.py BENCH OUT_DIR [N]
Lines are not picked for being good: every k-th line of 1.2 s or more, both actors in the proportion of the scene. Numbers go to OUT_DIR/lines.json, not on the page."""
import html, json, os, subprocess, sys
from pathlib import Path
_a = sys.argv[:]; B, O = Path(_a[1]).expanduser(), Path(_a[2]).expanduser(); N = int(_a[3]) if len(_a) > 3 else 10; sys.argv = ["x", "x", str(B)]; import scene_full, project
D = B / os.environ.get("DIRECT", "learn/run"); C = json.load(open(D / "choice.json")); C = C.get("llm", C); R = json.load(open(D / "voiced/chosen.json")); T = {t[0]: t for t in scene_full.T}; who = {k: v.split(" (")[0] for k, v in project.conf(B)["people"].items()}
F = [k for k in C if k in R and T[k][4] or k in ("6", "7") and k in R]; F = [k for k in F if T[k][3] - T[k][2] >= 1.2]; pick = [F[int((i + .5) * len(F) / N)] for i in range(min(N, len(F)))]; O.mkdir(parents=True, exist_ok=True); rows = ""
def put(src, dst, *cut): subprocess.run(["ffmpeg", "-y", "-v", "error", *cut, "-i", str(src), "-af", "loudnorm=I=-19:TP=-2", "-ac", "1", "-ar", "44100", "-b:a", "160k", str(dst)], check=True)
for i, k in enumerate(pick, 1):
    t = T[k]; put(B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav", O / f"{i}-aktor.mp3", "-ss", str(max(t[2] - .1, 0)), "-to", str(t[3] + .15)); c = C[k]["clip"]; put(D / f"clean/{c}.wav", O / f"{i}-przed.mp3"); v = D / f"voiced/{c}.wav"; put(v if v.exists() else D / f"clean/{c}.wav", O / f"{i}-po.mp3")
    rows += f'<div class="k"><b>{i}. {who.get(t[1], t[1])}:</b> {html.escape(t[5])}<p>' + "".join(f'<button data-f="{i}-{a}.mp3">{n}</button> ' for a, n in (("aktor", "Aktor"), ("przed", "Nasz klip przed"), ("po", "Nasz klip po zmianie głosu" + ("" if v.exists() else " (bez zmiany)")))) + "</p></div>"
json.dump({str(i): dict(line=k, **R[k]) for i, k in enumerate(pick, 1)}, open(O / "lines.json", "w"), indent=1); print("lines", pick)
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Czy to ten sam aktor?</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;max-width:760px;margin:24px auto;padding:0 16px}}.k{{margin:0 0 18px}}p{{margin:6px 0}}button{{font:inherit;padding:6px 12px;cursor:pointer}}button.on{{outline:3px solid #2a7de1}}</style>
<h1>Czy to ten sam aktor?</h1><p>Przy każdej kwestii: aktor, nasz klip, nasz klip po zmianie głosu. Powiedz, przy których numerach „po zmianie” brzmi jak on, i czy polska wymowa się nie zepsuła.</p>{rows}
<script>let a=new Audio();document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{a.pause();document.querySelectorAll(".on").forEach(x=>x.classList.remove("on"));b.classList.add("on");a=new Audio(b.dataset.f);a.onended=()=>b.classList.remove("on");a.play()}})</script></html>""")
