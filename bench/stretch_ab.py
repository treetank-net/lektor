"""What makes a hand-edited clip sound mechanical? stretch_ab.py BENCH 52 (venv/od) -> listen/odswiezone/52-{melodia,dlugosc,samogloski}.wav
melodia = his melody, first lengths; dlugosc = first melody, his lengths; samogloski = both, but only vowels and pauses change length."""
import subprocess, sys
from pathlib import Path
b, i = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", b, "0"]
sys.path.insert(0, str(Path(__file__).parent))
from curve_editor import B, dur_points, last, line, np, render, resynth_full  # noqa: E402
L, v = line(i), last(i)
g, f, p0, p1 = L["pub"]["segs"], v["fac"], np.array(L["pub"]["pts"]), np.array(sorted(v["pts"]))
out = {"melodia": render(i, v["pts"], [1] * len(g)), "dlugosc": render(i, L["pub"]["pts"], f)}
segs = []
for s, k in zip(g, f):
    if not s["s"]:
        segs.append((s["a"], s["b"], k))
        continue
    n0, n1 = s["v"]
    n1 = min(n1, s["b"])
    kv = 1 + (k - 1) * (s["b"] - s["a"]) / (n1 - n0)  # the vowel takes the syllable's whole change
    print(f"{s['s']:5} syllable {s['b'] - s['a']:.2f} s x{k:.2f}; vowel {n1 - n0:.2f} s x{kv:.2f}")
    segs += [q for q in ((s["a"], n0, 1.0), (n0, n1, float(np.clip(kv, 0.4, 3))), (n1, s["b"], 1.0)) if q[1] - q[0] > 1e-4]
d = lambda t: np.interp(t, p1[:, 0], p1[:, 1]) - np.interp(t, p0[:, 0], p0[:, 1])
out["samogloski"] = resynth_full(L["snd"], lambda t, o: float(np.clip(o * 2 ** (d(t) / 12), 60, 800)), dur_points(segs))
for k, s in out.items():
    w = B / f"listen/odswiezone/{i}-{k}.tmp.wav"
    s.save(str(w), "WAV")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(w), "-af", "loudnorm=I=-20:TP=-2,aresample=44100", str(w).replace(".tmp", "")], check=True)
    w.rename(B / f"listen/odswiezone/tmp-{k}.wav")
    print(k, round(s.xmax, 2), "s")
