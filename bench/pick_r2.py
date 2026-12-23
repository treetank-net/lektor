"""Round 2 choice: drop takes that stop mid-sound or lose a word, rank the rest by distance to the model melody, keep the two best.
(venv/od) pick_r2.py pick BENCH_DIR ID,ID r2 -> learn/xvc/pick/NNNN-{n1,n2}.wav"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import analyse, words_of  # noqa: E402
from build_xv import B, L, SR, model_of, rd, say, shape, warp  # noqa: E402
from pitch_track import track  # noqa: E402
from xv_melody import anchors, curve  # noqa: E402

(L / "pick").mkdir(exist_ok=True)
T, intent = json.load(open(L / "vc-out/stt.json")), json.load(open(L / "intent.json"))


def level(s):
    h = int(0.01 * SR)
    x = s.values[0]
    e = 20 * np.log10(np.sqrt((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1)) + 1e-9)
    return e - e.max()


def tail(s):
    """The part after the longest pause inside the line (59: "Spadam stąd")."""
    e = level(s)
    v = np.where(e > -35)[0]
    q = [k for k in range(v[0], v[-1]) if e[k] < -30]
    if not q:
        return s
    run = max(np.split(np.array(q), np.where(np.diff(q) > 1)[0] + 1), key=len)
    return s.extract_part((run[-1] + 1) * 0.01, s.duration)


def edge_dist(i, s, C={}):
    t = " ".join(words_of(say[i]))
    if i not in C:
        es = rd(L / f"edge/{i:04d}.mp3")
        E = analyse(es, t)
        C[i] = (E, anchors(E, es.duration), curve(E))
    E, ea, (et, ey, _, _) = C[i]
    X = analyse(s, t)
    if len(X["syl"]) != len(E["syl"]):
        return 99.0
    xt, xy, _, xv = curve(X)
    return float(np.mean(np.abs(xy - np.interp(np.interp(xt, anchors(X, s.duration), ea), et, ey))[xv]))


for i in map(int, sys.argv[3].split(",")):
    who, c = model_of(i, intent), []
    act = shape(rd(B / f"listen/rezyser/{i:04d}-0-oryginal.wav"))
    for f in sorted((L / "vc-out").glob(f"{i:04d}-*.wav")):
        s = rd(f)
        if i == 59:  # the owner: this tone, with the melody of today's chain on "Spadam stąd"
            try:
                who, d = "v2 tail", warp(shape(tail(rd(B / "learn/v2/pick/0059.wav"))), shape(tail(s)))
            except ValueError:  # the part after the pause has no voice
                d = 99.0
        else:
            d = warp(act, shape(s)) if who == "actor" else edge_dist(i, s)
        c.append({"f": f.name, "d": float(d), "end": float(level(s)[-3:].mean()), "word": T[f.name]["min"], "s": s})
    best = max(x["word"] for x in c)
    ok = [x for x in c if x["word"] > best - 2]
    ok = [x for x in ok if x["end"] < -30] or sorted(ok, key=lambda x: x["end"])[:2]
    ok.sort(key=lambda x: x["d"])
    print(i, who, [(x["f"][5:-4], round(x["d"], 1), "END" if x["end"] >= -30 else "", round(x["word"], 1)) for x in ok], "of", len(c), flush=True)
    for n, x in zip(("n1", "n2"), ok):
        y = x["s"].values[0].copy()
        m = int(0.03 * SR)
        y[-m:] *= np.linspace(1, 0, m)
        parselmouth.Sound(0.9 * y / np.abs(y).max(), SR).save(str(L / f"pick/{i:04d}-{n}.wav"), "WAV")
