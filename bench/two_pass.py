"""The owner's idea (2026-12-30 13:06): pass 1 copies the actor (sample = his own line, the voice may drift or have faults), pass 2 speaks anew with a pass-1 clip as the sample, so the acting comes from there and the sample is already Polish.
Lines 52, 54, 56 ("Idą po ciebie"), Johnny. (venv/od, from bench/) x BENCH prep1 | prep2 | measure | page ; between them xvoice_run.py out/two/in1 out/two/out1 (in2, out2) on jmpc
Versions: base = constant sample of the character (today's way) | own = pass 1, base sample + the actor's line | same = pass 2, sample = the best pass-1 clip of this line | bank = pass 2, sample = the best pass-1 clips of all three lines joined (a small bank of "scaring Johnny")
Measured: voice = likeness to the character's profile (cosine, higher = closer); melody = distance to the actor's own line after time alignment (build_xv.warp, lower = closer). Sim and warp are the marks of scene_full.pick, neither is a mark of "good"."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
B = Path(sys.argv[2]); W = B / "out/two"; L = B / "listen/dwa-przebiegi"; SR = 24000
SAY = {52: "Idą po ciebie, Barbaro.", 54: "Idą po ciebie, Barbaro.", 56: "Idą po ciebie."}; SPAN = {}


def items(d, I):
    (W / d / "ref").mkdir(parents=True, exist_ok=True); (W / d / "manifest.json").write_text(json.dumps(dict(items=I), ensure_ascii=False)); print(len(I), "takes")


def base(k, r):
    import shutil; o = next(i for i in json.load(open(B / "learn/full/vc-in/manifest.json"))["items"] if int(i["out"][:4]) == k); n = next(i for i in json.load(open(B / "out/night_in/manifest.json"))["items"] if i["ref"] == "ref/S1.wav")
    (W / "in1/ref").mkdir(parents=True, exist_ok=True); shutil.copy(B / "learn/full/vc-in" / o["ref"], W / f"in1/ref/own-{k}.wav"); shutil.copy(B / "out/night_in/ref/S1.wav", W / "in1/ref/S1.wav"); return dict(ref=f"ref/own-{k}.wav", ref_text=o["ref_text"], ref_lang="en"), dict(ref="ref/S1.wav", ref_text=n["ref_text"], ref_lang="en")


def film(k):
    import scene_full as F; t = next(t for t in F.T if t[0] == str(k)); return F.rd(F.VOC, t[2] - .05, t[3] + .05), t[3] - t[2]


def prep1():
    I = []
    for s in range(4):
        for k, t in SAY.items():
            own, con = base(k, s); d = round(max(film(k)[1], 1.3) + .4, 2)
            for n, r in (("own", own), *((("base", con),) if s < 3 else ())): I.append(dict(r, text=t, dur=d, seed=4000 + s, out=f"{k}-{n}-{s}.wav"))
    items("in1", I)


def rate(f, k):
    import parselmouth; from build_xv import shape, warp; from spk_sim import Spk; from scipy.signal import resample_poly
    global K, P
    if "K" not in globals(): K, P = Spk(B), np.load(B / "learn/spk-profile.npz")
    x, r = sf.read(f); h = r // 100; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); v = np.flatnonzero(e > e.max() - 35); x = x[max(v[0] - 5, 0) * h:(v[-1] + 16) * h]
    try: d = float(warp(shape(parselmouth.Sound(film(k)[0], float(SR))), shape(parselmouth.Sound(x, float(r)))))
    except ValueError: d = 9.
    return x, float(K.emb(x, r) @ P["S1"]), d


def prep2():
    best = {}
    for k in SAY: best[k] = min(((d - 4 * s, f, x) for f in sorted((W / "out1").glob(f"{k}-own-*.wav")) if abs(sf.read(f)[0]).max() > .02 for x, s, d in [rate(f, k)]), key=lambda q: q[0]); print(k, best[k][1].name, round(best[k][0], 2))
    n = lambda x: .9 * x / abs(x).max(); (W / "in2/ref").mkdir(parents=True, exist_ok=True); gap = np.zeros(int(.3 * SR)); I = []
    for k in SAY: sf.write(W / f"in2/ref/same-{k}.wav", n(best[k][2]), SR)
    sf.write(W / "in2/ref/bank.wav", np.concatenate([q for k in SAY for q in (n(best[k][2]), gap)][:-1]), SR)
    for s in range(3):
        for k, t in SAY.items():
            d = round(max(film(k)[1], 1.3) + .4, 2); I += [dict(ref=f"ref/same-{k}.wav", ref_text=t, ref_lang="pl", text=t, dur=d, seed=5000 + s, out=f"{k}-same-{s}.wav"), dict(ref="ref/bank.wav", ref_text=" ".join(SAY.values()), ref_lang="pl", text=t, dur=d, seed=5000 + s, out=f"{k}-bank-{s}.wav")]
    items("in2", I)


def measure():
    R = {}
    for d in ("out1", "out2"):
        for f in sorted((W / d).glob("*.wav")):
            if abs(sf.read(f)[0]).max() < .02: print("silent", f.name); continue
            k, n, s = f.stem.split("-"); x, v, m = rate(f, int(k)); R[f.stem] = dict(voice=round(v, 2), melody=round(m, 2), file=str(f)); (W / "cut").mkdir(exist_ok=True); sf.write(W / f"cut/{f.stem}.wav", x, SR, subtype="FLOAT")
    json.dump(R, open(W / "rates.json", "w"))
    for n in ("base", "own", "same", "bank"): z = [v for f, v in R.items() if f"-{n}-" in f]; z and print(f"{n:5} takes {len(z)}  voice {np.mean([q['voice'] for q in z]):.2f} (worst {min(q['voice'] for q in z):.2f})  melody distance {np.mean([q['melody'] for q in z]):.2f} (best {min(q['melody'] for q in z):.2f})", {k: (min(q["melody"] for f, q in R.items() if f.startswith(f"{k}-{n}"))) for k in SAY})


def page():  # per line and version: the two takes closest to the actor's melody whose voice is not the worst of the version; all takes stay in out/two/cut
    import subprocess; R = json.load(open(W / "rates.json")); L.mkdir(parents=True, exist_ok=True); names = dict(base="Jeden przebieg, stała próbka Johnny'ego (tak robimy dziś)", own="Przebieg 1: próbką jest ta sama kwestia aktora", same="Przebieg 2: próbką jest najlepszy klip z przebiegu 1", bank="Przebieg 2: próbką są najlepsze klipy wszystkich trzech kwestii"); h = ""
    def put(x, r, n): x = x * .05 / (np.sqrt(np.mean(x ** 2)) + 1e-9); x = x * min(1, .95 / abs(x).max()); sf.write(L / f"{n}.wav", x, r); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(L / f"{n}.wav"), "-c:a", "libopus", "-b:a", "96k", str(L / f"{n}.ogg")], check=True); return f'<audio controls preload="none" src="{n}.ogg"></audio>'
    for i, (k, t) in enumerate(SAY.items(), 1):
        h += f"<h2>{i}. {t}</h2><p>Oryginał</p>" + put(film(k)[0], SR, f"{k}-film")
        for n, w in names.items():
            z = sorted((v["melody"], f) for f, v in R.items() if f.startswith(f"{k}-{n}-")); low = min((R[f]["voice"] for _, f in z), default=0); z = [q for q in z if len(z) < 3 or R[q[1]]["voice"] > low][:2]
            h += f"<p>{w}</p>" + "".join(put(*sf.read(W / f"cut/{f}.wav"), f) for _, f in z)
    (L / "index.html").write_text(f'<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Dwa przebiegi</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.45 system-ui;margin:20px auto;max-width:760px;padding:0 16px}}p{{margin:12px 0 2px}}audio{{width:340px;max-width:100%;margin-right:8px}}</style><h1>Dwa przebiegi: „Idą po ciebie”</h1><p>Po dwa ujęcia każdej wersji, najbliższe melodii aktora. Surowe, bez czyszczenia.</p>{h}</html>')


if __name__ == "__main__": sys.path.insert(0, "."); globals()[sys.argv[3]]()
