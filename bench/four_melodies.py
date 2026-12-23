"""Four melodies on the same film lines; everything else equal (Edge's own syllable lengths x one factor per line, the
same voice sample, VC seed 0). Which melody source is worth keeping? (2026-12-23)
  edge   Edge's own melody            nn     the single nearest corpus sentence, no averaging
  wide   the current corpus blend widened to a normal range (p5-p95 = WIDE st)
  actor  the actor's contour from the English clip, stretched over the Polish line with the actor's peak placed on the
         nearest Polish stressed syllable; range capped at CAP st, every value within +-8 st
(venv/od) four_melodies.py BENCH_DIR -> learn/four/vc-in/{src,ref} + manifest.json, learn/four/targets.json"""
import json, os, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
import abs_loop as AL, teach_retrieve as TR  # noqa: E401,E402
from pitch_track import track  # noqa: E402
from word_prosody import load_edge, LINE_EMOTION  # noqa: E402

B = Path(sys.argv[1]).expanduser()
K, L = B / "out/film/word-prosody-corpus", B / "learn/four"
WIDE, CAP, SR = 7.5, 12.0, 24000
LINES = [5, 6, 7, 10, 20, 27, 32, 38, 42, 48, 52, 54, 57, 59]
for d in ("src", "ref"):
    (L / "vc-in" / d).mkdir(parents=True, exist_ok=True)
director = json.load(open(B / "out/film/word-prosody/director.json"))
plan = {l["id"]: l for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
pool = TR.load_bank()
rng = lambda v: float(np.percentile(v, 95) - np.percentile(v, 5))
flat = lambda sc: np.array([x for s in sc for x in s[:2]], dtype=float)


def mono(s):
    return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)


def widen(sc, target):
    v = flat(sc)
    g = target / max(rng(v), 0.5)
    m = np.median(v)
    return [[float((a - m) * g), float((b - m) * g)] for a, b, *_ in sc]


def actor(i, syl):
    """[[st0, st1]] per syllable from the actor's clip."""
    t, hz, db = track(mono(parselmouth.Sound(str(B / f"listen/rezyser/{i:04d}-0-oryginal.wav"))))
    v = (hz > 0) & (db > -30)
    st = 12 * np.log2(hz[v] / np.median(hz[v]))
    grid = np.arange(t[v][0], t[v][-1], 0.01)
    y = np.convolve(np.pad(np.interp(grid, t[v], st), 3, mode="edge"), np.ones(7) / 7, "valid")
    if rng(y) > CAP:
        y = y * CAP / rng(y)
    a0, a1 = syl[0]["t0"], syl[-1]["t1"]
    u = (grid - grid[0]) / (grid[-1] - grid[0])
    pk = float(u[int(np.argmax(y))])
    cand = [((s["n0"] + s["n1"]) / 2 - a0) / (a1 - a0) for s in syl if s.get("stressed_")] or [pk]
    to = min(cand, key=lambda c: abs(c - pk))
    if 0.05 < pk < 0.95 and 0.05 < to < 0.95:
        u = np.interp(u, [0, pk, 1], [0, to, 1])
    f = lambda x: float(np.clip(np.interp((x - a0) / (a1 - a0), u, y), -8, 8))
    return [[f(s["t0"] + 0.2 * (s["t1"] - s["t0"])), f(s["t0"] + 0.8 * (s["t1"] - s["t0"]))] for s in syl]


items, targets = [], {}
for i in LINES:
    snd = mono(load_edge(K, i))
    words = json.load(open(K / f"{i:04d}-edge.json"))
    text = " ".join(w[0] for w in words)
    E = AL.analyse(snd, text)
    E["snd"] = snd
    sy = TR.syllabify(text)
    base = json.load(open(K / f"score-{i:04d}.json"))["score"]
    has = [any(c in AL.LANG["vowels"] for c in s["syl"]) for s in E["syl"]]
    if sum(has) != len(sy) or len(base) != len(sy):
        print("skip", i, sum(has), len(sy), len(base))
        continue
    k, idx = 0, []
    for h in has:
        idx.append(min(k, len(sy) - 1))
        k += h
    for s, j in zip(E["syl"], idx):
        s["stressed_"] = bool(sy[j]["stressed"])
    pr = TR.predict(sy, LINE_EMOTION[str(i)], pool, k=5, mode="nn",
                    gender="female" if "Zofia" in plan[i]["voice"] else "male")["score"]
    mel = {"nn": [pr[j][:2] for j in idx], "wide": [widen(base, WIDE)[j] for j in idx], "actor": actor(i, E["syl"])}
    want = parselmouth.Sound(str(K / f"{i:04d}-dirg.wav"))
    x = mono(want).values[0]
    nz = np.where(np.abs(x) > 1e-3)[0]
    q = float(np.clip((nz[-1] - nz[0]) / SR / (E["syl"][-1]["t1"] - E["syl"][0]["t0"]), 0.8, 1.25))
    P = {**AL.DEFAULT, "pitch": "slope", "dur": "none", "smooth": 0.04, "trust": False}
    dur = [(snd.xmin, q), (snd.xmax, q)]
    ref = f"ref/{i:04d}.wav"
    mono(parselmouth.Sound(str(K / f"bank-dirg/{i:04d}-pool.wav"))).save(str(L / "vc-in" / ref), "WAV")
    targets[i] = {"text": text, "q": round(q, 2), "stressed": [s["stressed_"] for s in E["syl"]], "mel": mel,
                  "edge": [[s["st0"], s["st1"]] for s in E["syl"]]}
    for v in ("edge", "nn", "wide", "actor"):
        if v == "edge":
            out = AL.resynth_full(snd, lambda t, o: o, dur)
        else:
            H = {**E, "syl": [{**s, "st0": a, "st1": b, "st": (a + b) / 2, "voiced": 1.0} for s, (a, b) in zip(E["syl"], mel[v])]}
            tx, ty = AL.pitch_target(E, H, P)
            med = float(np.median(ty))
            out = AL.resynth_full(snd, lambda t, o: E["med_hz"] * 2 ** ((float(np.interp(t, tx, ty)) - med) / 12), dur)
        y = np.r_[mono(out).values[0], np.zeros(int(0.3 * SR))]
        parselmouth.Sound(np.clip(y, -0.99, 0.99), SR).save(str(L / f"vc-in/src/{i:04d}-{v}.wav"), "WAV")
        items.append({"src": f"src/{i:04d}-{v}.wav", "ref": ref, "out": f"{i:04d}-{v}.wav"})
    print(i, text, "| q", round(q, 2), "| range", {v: round(rng(flat(m)), 1) for v, m in mel.items()}, flush=True)
(L / "vc-in/manifest.json").write_text(json.dumps({"items": items}, indent=1))
(L / "targets.json").write_text(json.dumps(targets, ensure_ascii=False))
print(len(items), "items")
