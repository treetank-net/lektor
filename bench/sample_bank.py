"""One reader in many ways of speaking (the owner, 2026-12-30: whisper, normal, loud, full of emotion matter more than named emotions; one sentence of each is enough; for a man take a man, because a woman's manner stays after the voice is changed).
find OUT AUDIO..  cuts recordings at pauses (0.35 s) into phrases of 2-9 s, tells the readers apart by voice print (2 groups per recording) and measures every phrase -> OUT/phrases.json
pick OUT NAME GROUP  the best candidates of one reader for each way of speaking, printed with times
Measured against the same reader's middle (higher = more): db loudness, st pitch in semitones, span = 10-90 % of pitch in semitones, voiced = part of the sounding frames with a tone (a whisper has little), tilt = dB of 1-4 kHz against 0-1 kHz (a raised voice is brighter)."""
import json, subprocess, sys
from pathlib import Path
import numpy as np


def find(out, files):
    import parselmouth; from voice_like import embed; from sklearn.cluster import KMeans
    for f in map(Path, files):
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32); h = 320
        e = 10 * np.log10((y[:len(y) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-10); on = e > np.percentile(e, 95) - 32; q, a, gap = [], None, 0
        for i, o in enumerate(np.append(on, [False] * 20)):
            if o: a, gap = (i if a is None else a), 0
            elif a is not None:
                gap += 1
                if gap >= 17:
                    if 100 <= i - gap - a <= 450: q.append((a, i - gap + 1))
                    a = None
        E, R = [], []
        for a, b in q:
            x = y[max(0, a - 3) * h:(b + 3) * h].astype(np.float64); s = parselmouth.Sound(x, 16000); p = s.to_pitch_ac(time_step=.01, pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"]; v = p[p > 0]
            if len(v) < 20: v = np.array([1.])
            S = np.abs(np.fft.rfft(x)) ** 2; k = np.fft.rfftfreq(len(x), 1 / 16000); eo = e[a:b][on[a:b]]
            R.append(dict(file=f.stem, t0=round(a * .02, 2), t1=round(b * .02, 2), db=float(np.median(eo)), hz=float(np.median(v)), span=float(12 * np.log2(np.percentile(v, 90) / np.percentile(v, 10))), voiced=float((p > 0).sum() / max(1, 2 * len(eo))),
                          tilt=float(10 * np.log10(S[(k > 1000) & (k < 4000)].sum() / S[(k > 60) & (k <= 1000)].sum())))); E.append(embed(x.astype("float32"), 16000))
        g = KMeans(2, n_init=10, random_state=0).fit(np.array(E)); C = g.cluster_centers_
        for r, c, v in zip(R, g.labels_, E): r["group"] = int(c); r["sure"] = round(float(v @ C[c] - v @ C[1 - c]), 2)
        for c in (0, 1):
            G = [r for r in R if r["group"] == c]; print(f.stem, "reader", c, len(G), "phrases,", round(np.median([r["hz"] for r in G])), "Hz; middle phrase at", sorted(G, key=lambda r: -r["sure"])[0]["t0"], "s; groups alike", round(float(C[0] @ C[1] / np.linalg.norm(C[0]) / np.linalg.norm(C[1])), 2))
        F = Path(out) / "phrases.json"; Path(out).mkdir(exist_ok=True); P = [r for r in (json.load(open(F)) if F.exists() else []) if r["file"] != f.stem] + R; json.dump(P, open(F, "w")); sys.stdout.flush()


def pick(out, name, group, n=7):
    G = [r for r in json.load(open(Path(out) / "phrases.json")) if r["file"] == name and r["group"] == int(group) and r["sure"] > .1]; m = {k: np.median([r[k] for r in G]) for k in ("db", "hz", "span", "voiced", "tilt")}
    for r in G: r.update(ddb=r["db"] - m["db"], st=12 * np.log2(r["hz"] / m["hz"]), dtilt=r["tilt"] - m["tilt"])
    W = dict(whisper=lambda r: -3 * (r["voiced"] - m["voiced"]) / .15 - r["ddb"] / 4, normal=lambda r: -abs(r["ddb"]) - abs(r["st"]) - abs(r["span"] - m["span"]) / 2, loud=lambda r: r["ddb"] / 2 + r["dtilt"] / 3 + r["st"] / 3, emotion=lambda r: r["span"] / 2 + abs(r["st"]) / 3)
    return {w: sorted(G, key=f, reverse=True)[:n] for w, f in W.items()}


if __name__ == "__main__":
    if sys.argv[1] == "find": find(sys.argv[2], sys.argv[3:])
    else:
        for w, L in pick(*sys.argv[2:5]).items():
            for r in L: print(w, r["t0"], r["t1"], f"{r['ddb']:+.0f} dB {r['st']:+.1f} st span {r['span']:.0f} voiced {r['voiced']:.2f} tilt {r['dtilt']:+.0f}")
