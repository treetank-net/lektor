"""First X-Voice test: lines 6, 10, 48, 54 (the four "r" words the owner judged) with the v2 texts.
(venv/od) xvoice_prep.py BENCH_DIR -> learn/xv/vc-in. References: two film lines joined (pool), the line itself (own),
and the same Edge voice speaking Polish (edge: control that separates the model from the English sample)."""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
B = Path(sys.argv[1]).expanduser()
L, K, SR = B / "learn/xv/vc-in", B / "out/film/word-prosody-corpus", 24000
(L / "ref").mkdir(parents=True, exist_ok=True)
P = {l["id"]: l for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
say = {int(k): v["say"] for k, v in json.load(open(K / "length.json")).items()}
voc = parselmouth.Sound(str(B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"))
voc = (voc.convert_to_mono() if voc.n_channels > 1 else voc).resample(SR)


def trim(x, db=-38, pad=0.05):
    h = int(0.01 * SR)
    e = np.array([10 * np.log10(np.mean(x[i:i + h] ** 2) + 1e-12) for i in range(0, len(x) - h, h)])
    v = np.where(e > e.max() + db)[0]
    return x[max(int((v[0] * 0.01 - pad) * SR), 0):int((v[-1] * 0.01 + 0.01 + pad) * SR)]


def film(i):
    s = voc.extract_part(P[i]["start"] - {48: 0.4, 54: 0.12}.get(i, 0.05), P[i]["end"] + 0.05).values[0]
    return trim(s)


def save(n, parts):
    x = np.concatenate([np.r_[p, np.zeros(int(0.15 * SR))] for p in parts])
    parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(L / f"ref/{n}.wav"), "WAV")
    print(n, round(len(x) / SR, 2), "s")


POOL = {"S0": (6, 28), "S1": (7, 27)}
text = {}
for s, ids in POOL.items():
    save(f"pool-{s}", [film(i) for i in ids])
    text[f"pool-{s}"] = " ".join(P[i]["text"] for i in ids)
for i, j in {6: 10, 10: 6, 48: 42, 54: 42}.items():  # the control speaks a different line than the target
    x = parselmouth.Sound(str(K / f"{j:04d}-edge.mp3")).resample(SR).values[0]
    c = K / f"{j:04d}-edge.cut"
    save(f"edge-{i}", [trim(x[:int(float(c.read_text()) * SR)] if c.exists() else x)])
    text[f"edge-{i}"] = say[j]
items = []
for i in (6, 10, 48, 54):
    s = P[i]["spk"]
    save(f"own-{i}", [film(i)])
    text[f"own-{i}"] = P[i]["text"]
    v = parselmouth.Sound(str(B / f"learn/v2/pick/{i:04d}.wav"))
    dur = round(v.duration + 0.05, 2)
    for r in (f"pool-{s}", f"own-{i}", f"edge-{i}"):
        for k in range(3):
            items.append({"ref": f"ref/{r}.wav", "ref_text": text[r], "ref_lang": "pl" if r.startswith("edge") else "en",
                          "text": say[i], "dur": dur, "seed": k, "out": f"{i:04d}-{r.split('-')[0]}-{k}.wav"})
(L / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False, indent=0))
print(len(items), "items")
