"""Listening page of several mixes of the first scene: fit_page.py BENCH CLIPS NAME=LABEL=FILE ... -> listen/$PAGE (dopasowanie2), $HEAD_ = its heading, $FIRST = the version to start with (venv/od, from bench/). FILE = wav of the whole passage (cut to 12-268 s) or a ready mp4 of the scene; all brought to one loudness."""
import html, json, os, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser(); CL = B / sys.argv[2]; V = [a.split("=", 2) for a in sys.argv[3:]]; sys.path.insert(0, "."); sys.argv = ["x", "x", str(B)]
from scene_night import loudness
import scene_full, soundfile as sf
NAME = os.environ.get("PAGE", "dopasowanie2"); P = B / "listen" / NAME; W = B / "learn/fit-pages"; [d.mkdir(parents=True, exist_ok=True) for d in (P, W)]; when = json.load(open(CL / "times.json")); cut = {}
for n, _, f in V:
    f = B / f; cut[n] = W / f"{n}.wav"; subprocess.run(["ffmpeg", "-y", "-v", "error", *(["-ss", "12", "-to", "268"] if f.suffix == ".wav" else []), "-i", str(f), "-vn", "-ar", "44100", "-c:a", "pcm_s24le", str(cut[n])], check=True)
Q = {n: loudness(f) for n, f in cut.items()}; goal = min(min(i for i, _ in Q.values()), min(i - p - 1.5 for i, p in Q.values())); print(Q, round(goal, 1))
for p in [subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-i", str(B / "learn/hand/mix/acc/obraz.mp4"), "-i", str(f), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f"volume={goal - Q[n][0]:.2f}dB", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(P / f"{n}.mp4")]) for n, f in cut.items()]: assert p.wait() == 0
li = ""
for t in scene_full.T: s = when[t[0]]["at"] - 12; e = s + sf.info(CL / f"{int(t[0]):04d}.wav").duration; li += f'<div class="k"><span data-t="{max(s - .15, 0):.2f}" data-e="{e + .3:.2f}">{int(s) // 60}:{int(s) % 60:02d} </span><b>{dict(S0="Barbra", S1="Johnny", R="radio")[t[1]]}:</b> {html.escape(t[5])}</div>'
h = (B / "listen/dopasowanie/index.html").read_text(); a, b = h.index("<h1>"), h.index('<div class="w">'); h = h[:a] + os.environ.get("HEAD_", "<h1>Dopasowanie do filmu, wersja 2</h1><p>Nagrania z wersji, którą chwaliłeś („No, kwiaty usychają”). W 1, 2 i 3 są te same, różni się tylko brzmienie. Cyfry przy linijce grają tylko ją.</p>") + h[b:]
a, b = h.index('<div class="l">') + 15, h.index("</div></div>\n<script>"); h = h[:a] + li + h[b:]; a = h.index("M=[["); b = h.index("]]", a) + 2; h = h[:a] + "M=" + json.dumps([[n, f"{i}. {l}"] for i, (n, l, _) in enumerate(V, 1)], ensure_ascii=False) + h[b:]; h = h.replace('go("dopasowany")</script>', f'go("{os.environ.get("FIRST", V[min(2, len(V) - 1)][0])}")</script>'); (P / "index.html").write_text(h); print(P / "index.html")
subprocess.run([sys.executable, "clip_report.py", "again" if (CL / "report-clips.json").exists() and (CL / "report-clips.json").stat().st_mtime > max(f.stat().st_mtime for f in CL.glob("[0-9]*.wav")) else "page", str(B), str(CL.relative_to(B)), "20"], check=True)  # READ this before the owner gets the link
