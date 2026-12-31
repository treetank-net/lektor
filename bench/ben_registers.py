"""Ben's own registers as a template for his voice (the owner, 2026-12-31: D sounds scarily close in the low lines, further off in the high ones; keep that voice by adding bass, tenor and perhaps alto samples).
ben_registers.py cut BENCH      cuts his lines of the scene (raw), for Sidon
ben_registers.py jobs BENCH     after Sidon: samples and the manifest for xvoice_run
D = the line's own original; E = a bass line of his, then the original; F = bass, tenor, then the original; G = bass only (what the template alone does)
H = the original, then bass, tenor; I = the original, bass, tenor, then his other calm lines of the scene, about 20 s (the owner's bets: the order may matter, and a bass alone may spoil it). jobs2 writes H and I; J = as I with the original LAST (is it the amount of the sample or its end that changes the voice?); jobs4 J, line 11 with its fuller text, then four more takes of D F H everywhere; jobs5 only D and J (the owner chose them, 11:22: where do they break?): two very short lines more, then more takes; jobs6 = as jobs5 with F for J (J is too slow, 11:28); jobs3 the other six lines, every way but G
The pieces are brought to the loudness of the line itself; the original comes last, because the generator goes on from the end of the sample."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
B = Path(sys.argv[2]).expanduser(); P, O = B / "projects/cellar", B / "out/reg"; TX = json.load(open(B / "out/ben_texts.json"))
GROUP = {"0003": "3 4", "0006": "6", "0011": "11", "0013": "13 14", "0019": "19 20", "0022": "22", "0027": "27", "0042": "42", "0001": "1", "0039": "39"}
BASS, TENOR = "0003", "0022"; L = {l[0]: l for l in json.load(open(P / "lines.json"))}
en = lambda k: " ".join(L[i][4] for i in GROUP[k].split())
if sys.argv[1] == "cut":
    V = P / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; r = sf.info(V).samplerate; (O / "raw").mkdir(parents=True, exist_ok=True)
    for k, g in GROUP.items():
        if (O / f"raw/{k}.wav").exists(): continue
        g = g.split(); x = sf.read(V, start=int((L[g[0]][2] - .1) * r), stop=int((L[g[-1]][3] + .15) * r), dtype="float32")[0].mean(1); sf.write(O / f"raw/{k}.wav", x, r); print(k, round(len(x) / r, 2), en(k))
else:
    (O / "ref").mkdir(exist_ok=True); [(O / d).mkdir(exist_ok=True) for d in ("two", "three", "four", "five", "six")]; X = {k: sf.read(O / f"sidon/{k}.wav", dtype="float32")[0] for k in GROUP}; rms = lambda x: np.sqrt(np.mean(x[abs(x) > .02 * abs(x).max()] ** 2)); items = []
    def sample(name, parts):
        t = rms(X[parts[-1] if name[-1] in "defgj" else parts[0]]); y = []
        for p in parts: y += [X[p] * t / rms(X[p]), np.zeros(12000, "float32")]
        y = np.concatenate(y[:-1]); sf.write(O / f"ref/{name}.wav", y * min(1, .9 / abs(y).max()), 48000, subtype="FLOAT"); return dict(ref=f"ref/{name}.wav", ref_text=" ".join(en(p) for p in parts), ref_lang="en")
    def add(k, ways, seeds):
        t = TX[k]; syl = sum(c in "aeiouyąęó" for c in t.lower()) - sum(t.lower().count("i" + v) for v in "aeouąęó"); dur = round(max(len(X[k]) / 48000 + .29, syl / 6.2 + .3), 2)
        for w in ways:
            p = {"d": [k], "e": [BASS, k], "f": [BASS, TENOR, k], "g": [BASS], "h": [k, BASS, TENOR], "i": [k, BASS, TENOR] + [q for q in ("0042", "0027", "0011", "0006") if q != k], "j": [BASS, TENOR] + [q for q in ("0042", "0027", "0011", "0006") if q != k] + [k]}[w]; p = list(dict.fromkeys(p[::-1]))[::-1] if w in "efj" else list(dict.fromkeys(p)); s = sample(f"{k}-{w}", p)
            items.extend(dict(s, text=t, dur=dur, seed=5000 + n, out=f"{k}-{w}{n}.wav") for n in seeds)
    if sys.argv[1] == "jobs4":
        for N in ((0, 1), (2, 3)):
            for k in ("0013", "0019", "0003", "0042", "0027", "0011", "0006", "0022"): add(k, "j", N)
        add("0011", "dfh", [0, 1])
        for i in items: i["out"] = i["out"].replace("0011-", "0011-n") if i["out"].startswith("0011") else i["out"]  # n = the new text
        for n in (2, 3, 4, 5):
            for k in ("0011", "0042", "0006", "0027", "0003", "0022", "0013", "0019"): add(k, "dfh", [n])
    if sys.argv[1] in ("jobs5", "jobs6"):
        way = "dj" if sys.argv[1] == "jobs5" else "df"
        for k, w in (("0039", way), ("0001", way), ("0011", way)): add(k, w, (0, 1))
        for N in ((2, 3), (4, 5)):
            for k in ("0039", "0001", "0011", "0042", "0006", "0022", "0003", "0027", "0013", "0019"): add(k, way, N)
    for n in (0, 1) if sys.argv[1] not in ("jobs4", "jobs5", "jobs6") else ():
        for k in (("0013", "0019") if sys.argv[1] != "jobs3" else ("0003", "0027", "0042", "0006", "0011", "0022")): add(k, {"jobs": "defg", "jobs2": "hi", "jobs3": "defhi"}[sys.argv[1]], [n])
    a = len(items)
    json.dump(dict(items=items), open(O / {"jobs": "manifest.json", "jobs2": "two/manifest.json", "jobs3": "three/manifest.json", "jobs4": "four/manifest.json", "jobs5": "five/manifest.json", "jobs6": "six/manifest.json"}[sys.argv[1]], "w"), ensure_ascii=False, indent=1); print(a, "takes;", {i["out"]: (round(sf.info(O / i["ref"]).duration, 1), i["dur"]) for i in items[:8]})
