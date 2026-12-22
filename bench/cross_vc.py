"""Score or voice sample: which one spoils the film dub? 2x2 VC batch (owner 2026-12-23 00:36).
  source: corp = Edge + the human's own melody and lengths (nEMO, the perfect score) | film = Edge + the current score
  voice:  clean = nEMO studio speech | film = the 1968 actor's sample.   Same sample length, 0.3 s input padding, seed 0.
(venv/od) cross_vc.py prep BENCH_DIR   -> learn/cross/vc-in + manifest.json (run bench/vc_manifest.py on jmpc)"""
import json, random, sys
from pathlib import Path
import numpy as np, parselmouth

B = Path(sys.argv[2]).expanduser()
IN, K = B / "learn/cross/vc-in", B / "out/film/word-prosody-corpus/bank-dirg"
for d in ("src", "ref"):
    (IN / d).mkdir(parents=True, exist_ok=True)
meta = {d["file_id"]: d for d in map(json.loads, open(B / "corpora/nEMO/meta.jsonl"))}
SR = 24000


def rd(p, trim=False):
    s = parselmouth.Sound(str(p))
    s = (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)
    x = s.values[0]
    if trim:
        k = np.where(np.abs(x) > 0.02 * np.abs(x).max())[0]
        x = x[max(k[0] - 600, 0):k[-1] + 1200]
    return x


def wr(x, p):
    parselmouth.Sound(np.clip(x, -0.99, 0.99), SR).save(str(p), "WAV")


rms = lambda x: np.sqrt(np.mean(x ** 2))
FILM = {"male": [5, 27, 48, 52], "female": [6, 10]}
have = sorted(p.stem for p in (B / "learn/abs/transplant/cur").glob("*.wav"))
rnd = random.Random(5)
items = []
for g, lines in FILM.items():
    film_ref = rd(K / f"{lines[0]:04d}-pool.wav")
    wr(film_ref, IN / "ref" / f"film-{g}.wav")
    cand = [f for f in have if meta[f]["gender"] == g]
    rnd.shuffle(cand)
    corp, seen = [], set()
    for f in sorted(cand, key=lambda f: 0):  # different speakers first
        if f[:3] not in seen:
            corp.append(f); seen.add(f[:3])
    corp = (corp + [f for f in cand if f not in corp])[:len(lines)]

    def clean(spk, avoid, name):
        x = np.zeros(0)
        for f in sorted(meta):
            m = meta[f]
            if m["speaker_id"] == spk and m["emotion"] == "neutral" and m["raw_text"] != avoid and len(x) < len(film_ref):
                x = np.r_[x, rd(B / f"corpora/nEMO/wav/{f}.wav", True), np.zeros(int(0.15 * SR))]
        x = x[:len(film_ref)]
        wr(x * rms(film_ref) / rms(x), IN / "ref" / name)
    pad = np.zeros(int(0.3 * SR))
    for f, i in zip(corp, lines):
        wr(np.r_[rd(B / f"learn/abs/transplant/cur/{f}.wav"), pad], IN / "src" / f"corp-{f}.wav")
        s = rd(K / f"{i:04d}-dirg.wav")
        tail = int(0.29 * SR)
        wr(s if np.abs(s[-tail:]).max() < 1e-3 else np.r_[s, pad], IN / "src" / f"film-{i:04d}.wav")
        clean(f[:3], meta[f]["raw_text"], f"clean-{f}.wav")
        for src in (f"corp-{f}", f"film-{i:04d}"):
            for v, ref in (("clean", f"clean-{f}"), ("film", f"film-{g}")):
                items.append({"src": f"src/{src}.wav", "ref": f"ref/{ref}.wav", "out": f"{src}__{v}.wav"})
    print(g, "film sample", round(len(film_ref) / SR, 1), "s; corpus lines", corp)
(IN / "manifest.json").write_text(json.dumps({"items": items}, indent=1))
print(len(items), "items")
