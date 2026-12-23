"""Put the chosen Polish lines into the film: the actor's voice is taken out only while a Polish line plays, background and all
other lines stay. (venv/od) scene_mix.py BENCH_DIR -> listen/scena/{scena.mp4,index.html}"""
import html, json, subprocess, sys
from pathlib import Path
import numpy as np, parselmouth
from scipy.signal import fftconvolve
B, SR = Path(sys.argv[1]).expanduser(), 44100
OUT = B / "listen/scena"
OUT.mkdir(parents=True, exist_ok=True)
PICK = {5: "xvb/pick/0005-own", 6: "xvd/vc-out/0006-own-3", 7: "xvd/vc-out/0007-own-4", 10: "xvc/pick/0010-n2", 20: "xve/vc-out/0020-b-5",
        27: "xvd/vc-out/0027-as32-5", 32: "xvb/pick/0032-own", 38: "v2/pick/0038", 42: "xvd/vc-out/0042-own-4", 48: "xvc/pick/0048-n1",
        52: "xvd/vc-out/0052-own-8", 54: "xvb/pick/0054-own", 57: "xvb/pick/0057-own", 59: "xvd/vc-out/0059-own-5"}
if (B / "listen/scena/picks.json").exists():
    PICK |= {int(k): v for k, v in json.load(open(B / "listen/scena/picks.json")).items()}
P = {l["id"]: l for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
T0, T1 = 12.0, 268.0


def rd(p, mono=True):
    s = parselmouth.Sound(str(p))
    s = s.resample(SR) if s.sampling_frequency != SR else s
    return s.values.mean(0) if mono else (s.values if s.n_channels == 2 else np.repeat(s.values, 2, 0))


def active(x, db=-30):
    h = int(0.01 * SR)
    e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
    v = np.where(e > e.max() + db)[0]
    loud = e > e.max() - 20
    return v[0] * h, (v[-1] + 1) * h, float(np.sqrt(np.mean(10 ** (e[loud] / 10))))


D = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m"
voc, bg = rd(D / "vocals.wav", False), rd(D / "no_vocals.wav", False)
n = min(voc.shape[1], bg.shape[1])
voc, bg, mv = voc[:, :n], bg[:, :n], voc[:, :n].mean(0)
gain, add, rows = np.ones(n), np.zeros(n), []
for i, f in PICK.items():
    o = rd(B / f"listen/rezyser/{i:04d}-0-oryginal.wav")
    a = max(int((P[i]["start"] - 1.2) * SR), 0)
    seg = mv[a:int((P[i]["end"] + 1.2) * SR)]
    c = fftconvolve(seg, o[::-1], "valid")
    at = a + int(np.argmax(c))
    match = float(c.max() / (np.linalg.norm(o) * np.linalg.norm(mv[at:at + len(o)]) + 1e-9))
    oa, ob, ol = active(o)
    x = rd(B / f"learn/{f}.wav")
    xa, xb, xl = active(x, -35)
    x = x[xa:xb] * ol / xl
    st = at + oa
    add[st:st + len(x)] += x
    # silence the actor from the subtitle's start (38 begins with a "Hey" that the clip lacks) to the longer of the two ends
    s0 = int((min(st / SR, max(P[i]["start"], st / SR - 0.5)) - 0.05) * SR)
    nxt = min([l["start"] for l in P.values() if l["start"] > P[i]["start"] + 0.1])
    s1 = max(at + ob, min(st + len(x), int(nxt * SR))) + int(0.08 * SR)
    r = int(0.04 * SR)
    g = np.zeros(s1 - s0)
    g[:r], g[-r:] = np.linspace(1, 0, r), np.linspace(0, 1, r)
    gain[s0:s1] = np.minimum(gain[s0:s1], g)
    over = (st + len(x)) / SR - nxt
    rows.append((i, st / SR, len(x) / SR, match))
    print(i, "at", round(st / SR, 2), "s | actor", round((ob - oa) / SR, 2), "s, ours", round(len(x) / SR, 2), "s | match", round(match, 2),
          "| runs into the next line by %.2f s" % over if over > 0 else "")
mix = bg + voc * gain + add
print("peak", round(float(np.abs(mix).max()), 2))
mix *= min(1, 0.95 / np.abs(mix).max())
parselmouth.Sound(mix, SR).save(str(OUT / "mix.wav"), "WAV")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(T0), "-to", str(T1), "-i", str(B / "clips/notld-dvd/scene-2m-8m.mp4"), "-ss", str(T0),
                "-to", str(T1), "-i", str(OUT / "mix.wav"), "-map", "0:v", "-map", "1:a", "-map", "0:a", "-c:v", "libx264", "-crf", "23", "-preset",
                "veryfast", "-threads", "6", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(OUT / "scena.mp4")], check=True)
sys.argv = ["x", "page", str(B), "r3"]
sys.path.insert(0, str(Path(__file__).parent))
from build_xv import say  # noqa: E402
say[38] = "Daj spokój, msza była rano."
say[20] = "No ale jesteśmy, co nie, Dżoni?"
b = "".join(f'<p><button data-t="{t - T0 - 2:.2f}">{int(t - T0) // 60}:{int(t - T0) % 60:02d}</button> {i}. {html.escape(say[i])}</p>' for i, t, *_ in rows)
(OUT / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Scena</title><style>:root{{color-scheme:light dark}}
body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1100px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}video{{width:640px;max-width:100%;position:sticky;top:12px}}
p{{margin:6px 0}}button{{font:inherit;padding:2px 12px;cursor:pointer}}.l{{flex:1;min-width:300px}}</style><h1>Scena z 14 polskimi kwestiami</h1>
<p>Reszta kwestii zostaje po angielsku. Przycisk zaczyna 2 sekundy przed kwestią.</p><div class="w"><div><video controls preload="auto" src="scena.mp4"></video></div>
<div class="l">{b}</div></div><script>const v=document.querySelector("video");document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{v.currentTime=Math.max(0,b.dataset.t);v.play()}})</script></html>""")
