"""The night's takes (night_scene.py) put into the film: joined clips cut at their sentence ends, every line at the moment the actor starts or right after the previous one. Page: the program alone beside the version corrected with the owner's ear.
Usage: (venv/od, from bench/) scene_night.py mix BENCH one -> learn/night/{pick,mix}, listen/noc/"""
import html, json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
import scene_full
from scene_full import B, T
O, D, L = B / "out/night_scene", B / "learn/night", B / "listen/noc"; GOLD = B / "learn/hand/mix/acc"
OLD = set()
sentences = lambda t: re.split(r"(?<=[.?!])\s+", t)


def loudness(p):
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", e)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", e)[-1])


def place():
    (D / "pick").mkdir(parents=True, exist_ok=True); R = {int(k): v for k, v in json.load(open(O / "result.json")).items()}; text = {int(i["out"][:4]): i["text"] for i in json.load(open(B / "out/night_in/manifest.json"))["items"]}
    gold = json.load(open(B / "learn/hand/acc/times.json")); when, end, row = {}, 0., {int(t[0]): j for j, t in enumerate(T)}
    for k in sorted(R):
        x, r = sf.read(O / f"clean/{R[k][1]}/patch.wav"); cuts = [int(c * r) for c in json.load(open(O / f"judged/{R[k][1]}.json"))["cuts"]]; cuts[-1] = len(x); left = len(sentences(text[k])); q = 0; j = row[k]
        while left:  # the sentences of the clip shared out among the lines of the scene
            t = T[j]; n = len(sentences(t[5])); assert t[5] in text[k], (t[5], text[k]); y = x[cuts[q]:cuts[q + n]]; h = r // 100; e = 10 * np.log10((y[:len(y) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); v = np.where(e > e.max() - 40)[0]
            y = y[max(v[0] - 2, 0) * h:(v[-1] + 5) * h].copy(); m = r // 100; y[:m // 2] *= np.linspace(0, 1, m // 2); y[-3 * m:] *= np.linspace(1, 0, 3 * m); at = max(t[2], end + .08); end = at + len(y) / r; late = at - t[2]
            if late > .3: print(t[0], "late by %.1f s" % late)
            sf.write(D / f"pick/{int(t[0]):04d}.wav", .9 * y / abs(y).max(), r); when[t[0]] = dict(at=round(at, 3), loud=gold[t[0]]["loud"]); left -= n; q += n; j += 1
    for t in T:  # 6 was left out of the night's list by mistake; 13 ("Nie."): no speech heard in any take. The earlier automatic clip stands in
        if t[0] not in when: shutil.copy(B / f"learn/hand/auto/{int(t[0]):04d}.wav", D / f"pick/{int(t[0]):04d}.wav"); when[t[0]] = gold[t[0]]; OLD.add(t[0]); print("older clip:", t[0], t[5])
    assert len(when) == len(T), sorted(set(row) - {int(k) for k in when}); json.dump(when, open(D / "pick/times.json", "w")); return R, when


def mix():
    R, when = place(); M = D / "mix"; M.mkdir(exist_ok=True); L.mkdir(parents=True, exist_ok=True); (M / "obraz.mp4").exists() or shutil.copy(GOLD / "obraz.mp4", M / "obraz.mp4"); scene_full.OUT, scene_full.ONE = "learn/night/mix", "learn/night/pick"; scene_full.mix()
    V = dict(program=M / "dubbing.mp4", reczna=GOLD / "dubbing.mp4"); Q = {k: loudness(f) for k, f in V.items()}; goal = min(min(i for i, _ in Q.values()), min(i - p - 1.5 for i, p in Q.values())); print(Q, "->", goal)
    for k, f in V.items(): subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(f), "-c:v", "copy", "-af", f"volume={goal - Q[k][0]:.2f}dB", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(L / f"{k}.mp4")], check=True)
    who, li, own = dict(S0="Barbra", S1="Johnny", R="radio"), "", None
    for t in T:
        if int(t[0]) in R: own = R[int(t[0])]
        s = when[t[0]]["at"] - 12; li += f'<p><button data-t="{max(s - .6, 0):.1f}">{int(s) // 60}:{int(s) % 60:02d}</button> <b>{who[t[1]]}:</b> {html.escape(t[5])}{" <i>program niepewny</i>" if own[0] < .3 and t[0] not in OLD else " <i>starszy klip automatu</i>" if t[0] in OLD else ""}</p>'
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Scena z nocy</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1150px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start}}video{{width:640px;max-width:100%;display:block}}p{{margin:6px 0}}button{{font:inherit;padding:3px 14px;cursor:pointer;margin-right:6px}}button.on{{background:#2563eb;color:#fff}}.l{{flex:1;min-width:300px}}i{{opacity:.65}}</style>
<h1>Cała scena zrobiona przez program</h1><div class="w"><div class="v"><p id="m"></p><video controls preload="auto"></video></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),M=[["program","Sam program, dzisiejsza noc"],["reczna","Wersja poprawiana ręcznie"]],m=document.getElementById("m");function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.dataset.n==n))}}
M.forEach(([n,t])=>{{const b=document.createElement("button");b.textContent=t;b.dataset.n=n;b.onclick=()=>go(n);m.append(b)}});document.querySelectorAll("[data-t]").forEach(b=>b.onclick=()=>{{v.currentTime=+b.dataset.t;v.play()}});go("program")</script></html>""")


if __name__ == "__main__": globals()[sys.argv[1]]()
