"""Dub build with X-Voice (2026-12-23): Polish text straight to the actor's voice, two kinds of sample, 3 takes each; the take
whose melody is closest to the model wins (Edge's reading for plain lines, the actor for played ones), nothing is changed on the clip (the owner's blind ratings:
changing it spoils the sound).
(venv/edge) build_xv.py edge BENCH | (venv/od) ... prep BENCH | (jmpc) xvoice_run.py | (venv/od) ... pick BENCH ID,ID"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[2]).expanduser()
R3 = sys.argv[-1] == "r3"  # third round, after the choices of 14:18
R2 = sys.argv[-1] == "r2" or R3  # second round, after the owner's choices of 13:31
L, K, SR = B / ("learn/xvd" if R3 else "learn/xvc" if R2 else "learn/xvb"), B / "out/film/word-prosody-corpus", 24000
LINES = [5, 6, 7, 10, 20, 27, 32, 38, 42, 48, 52, 54, 57, 59]
# owner 11:29 + the intent test: attitude in the words; plain words for the chant, the spare time goes into the drawl
NEW = {20: "No ale dojechaliśmy, prawda, Dżoni?", 32: "Przyjeżdżamy tu, a zeszłorocznego już nie ma.",
       52: "Idą po ciebie, Barbaro.", 54: "Idą po ciebie, Barbaro.", 6: "Gdyby to ciebie naprawdę wkurzało, nie robiłbyś tego."}
TAIL = 0.1
ROUND2 = {6: ("own pool", 3), 7: ("own pool", 3), 10: ("pool", 4), 20: ("own pool", 3), 27: ("own", 4), 38: ("own pool", 3),
          42: ("pool", 4), 48: ("own", 4), 52: ("own", 6), 59: ("own", 4)}  # 5, 32, 54, 57 are settled
if R2:
    LINES, TAIL = list(ROUND2), 0.35  # speech ran to the last sample in round 1
    NEW |= {6: "Cóż, gdyby cię to naprawdę wkurzało, nie robiłbyś tego.", 27: "No patrz, już straciłem godzinę snu przez zmianę czasu.",
            38: "Daj spokój... Msza była rano.", 7: "Myślisz, że chcę marnować niedzielę na coś takiego?"}
# line -> (whose line is the voice sample, seeds): a better played line of the same actor may lend its acting
ROUND3 = {52: ((54, range(8)), (52, range(6, 10))), 7: ((32, range(4)), (7, range(3, 6))), 27: ((32, range(6)),), 42: ((42, range(4, 8)),),
          20: ((20, range(3, 7)),), 6: ((6, range(4)),), 59: ((59, range(4, 8)),)}
if R3:
    LINES = list(ROUND3)
    NEW |= {6: "Cóż, gdyby cię to naprawdę wkurzało, to byś tego nie robił."}  # the stress he wants falls on "nie robił"
HEARD = {59: "Here he comes now. I'm getting out of here.", 38: "Come on, Barb, church was this morning, huh?"}  # as spoken in the sample
POOL, TAKES = {"S0": (6, 28), "S1": (7, 27)}, 3
P = {l["id"]: l for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
say = {int(k): v["say"] for k, v in json.load(open(K / "length.json")).items()} | NEW


def edge():
    import asyncio
    from word_prosody import edge_words
    (L / "edge").mkdir(parents=True, exist_ok=True)

    async def go():
        s = asyncio.Semaphore(5)

        async def one(i):
            async with s:
                w = await edge_words(say[i], P[i]["voice"], L / f"edge/{i:04d}.mp3")
                (L / f"edge/{i:04d}.json").write_text(json.dumps(w, ensure_ascii=False))
        await asyncio.gather(*map(one, LINES))
    asyncio.run(go())


def rd(p):
    import parselmouth
    s = parselmouth.Sound(str(p))
    return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)


def prep():
    import numpy as np, parselmouth
    (L / "vc-in/ref").mkdir(parents=True, exist_ok=True)

    def save(n, x):
        parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(L / f"vc-in/ref/{n}.wav"), "WAV")
        return round(len(x) / SR, 2)
    old = B / "learn/xv/vc-in/ref"
    for s in POOL:
        print(s, save(f"pool-{s}", rd(old / f"pool-{s}.wav").values[0]))
    items = []
    span = lambda x: np.ptp(np.where(np.abs(x) > 0.02 * np.abs(x).max())[0]) / SR
    for i in LINES:
        o = rd(old / f"own-{i}.wav" if (old / f"own-{i}.wav").exists() else B / f"listen/rezyser/{i:04d}-0-oryginal.wav").values[0]
        own = save(f"own-{i}", o)
        w = json.load(open(L / f"edge/{i:04d}.json"))
        natural = w[-1][2] - w[0][1] - sum(max(b[1] - a[2] - 0.1, 0) for a, b in zip(w, w[1:]))
        dur = max(span(rd(B / f"listen/rezyser/{i:04d}-0-oryginal.wav").values[0]), 0.88 * natural)
        dur = round(min(dur, (1.6 if i in (52, 54) else 1.15) * natural) + TAIL, 2)
        print(i, say[i], "| actor sample", own, "s | Edge", round(natural, 2), "s | length", dur, "s")
        if R3:
            for j, seeds in ROUND3[i]:
                f = old / f"own-{j}.wav"
                save(f"own-{j}", rd(f if f.exists() else B / f"listen/rezyser/{j:04d}-0-oryginal.wav").values[0])
                items += [{"ref": f"ref/own-{j}.wav", "ref_text": HEARD.get(j, P[j]["text"]), "ref_lang": "en", "text": say[i], "dur": dur,
                           "seed": k, "out": f"{i:04d}-{'own' if i == j else f'as{j}'}-{k}.wav"} for k in seeds]
            continue
        for r, t in ((f"pool-{P[i]['spk']}", " ".join(P[j]["text"] for j in POOL[P[i]["spk"]])), (f"own-{i}", HEARD.get(i, P[i]["text"]))):
            if R2 and r.split("-")[0] not in ROUND2[i][0]:
                continue
            for k in range(ROUND2[i][1] if R2 else TAKES):
                items.append({"ref": f"ref/{r}.wav", "ref_text": t, "ref_lang": "en", "text": say[i], "dur": dur, "seed": k,
                              "out": f"{i:04d}-{r.split('-')[0]}-{k}.wav"})
    items.sort(key=lambda x: x["seed"] % 4 if R3 else x["seed"])  # an interrupted run still leaves every line covered
    (L / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "items")


def model_of(i, intent):
    """Whose melody to follow. Edge reads neutrally, so it is only right for plain lines; where the subtitles alone say the
    line is played (chant, shout) or is a question that does not ask, the actor is the model (owner, 12:35)."""
    x = intent[str(i)]
    return "actor" if x["voice"] != "normal" or x["real_question"] is False else "edge"


def shape(s, n=60):
    """Pitch over the spoken part, time 0-1, semitones around the median."""
    import numpy as np
    from pitch_track import track
    t, hz, db = track(s)
    on = np.where(db > -35)[0]
    v = hz > 0
    st = 12 * np.log2(hz[v])
    y = np.interp(np.linspace(t[on[0]], t[on[-1]], n), t[v], st - np.median(st))
    return np.convolve(np.pad(y, 2, "edge"), np.ones(5) / 5, "valid")


def warp(a, b, band=9):
    """Mean difference (st) of two shapes, one may run up to 15 % of the line ahead of the other: the Polish words fall
    elsewhere than the English ones."""
    import numpy as np
    n = len(a)
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j - 1], D[i - 1, j] + 0.3, D[i, j - 1] + 0.3)
    return D[n, n] / n


def pick():
    import numpy as np, parselmouth
    from abs_loop import analyse, words_of
    from xv_melody import anchors, curve
    (L / "pick").mkdir(exist_ok=True)
    intent = json.load(open(L / "intent.json"))
    for i in map(int, sys.argv[3].split(",")):
        text = " ".join(words_of(say[i]))
        es = rd(L / f"edge/{i:04d}.mp3")
        E = analyse(es, text)
        ea, (et, ey, _, _) = anchors(E, es.duration), curve(E)
        who = model_of(i, intent)
        act = shape(rd(B / f"listen/rezyser/{i:04d}-0-oryginal.wav"))
        for r in ("pool", "own"):
            c = []
            for f in sorted((L / "vc-out").glob(f"{i:04d}-{r}-*.wav")):
                s = rd(f)
                if who == "actor":
                    c.append((float(warp(act, shape(s))), f.name, s))
                    continue
                X = analyse(s, text)
                if len(X["syl"]) != len(E["syl"]):
                    continue
                xa = anchors(X, s.duration)
                xt, xy, _, xv = curve(X)
                w = np.interp(np.interp(xt, xa, ea), et, ey)
                q = np.diff(ea)[1:-1:2] / np.maximum(np.diff(xa)[1:-1:2], 0.02)
                q = np.log2(np.clip(q, 0.25, 4))
                c.append((float(np.mean(np.abs(xy - w)[xv])) + 2 * float(np.mean(np.abs(q - np.median(q)))), f.name, s))
            if not c:
                print(i, r, "no usable take")
                continue
            d, n, s = min(c, key=lambda x: x[0])
            x = s.values[0]
            m = min(int(0.02 * SR), len(x))
            x[-m:] *= np.linspace(1, 0, m)
            parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(L / f"pick/{i:04d}-{r}.wav"), "WAV")
            print(i, n, "model:", who, "| distance", [round(v[0], 1) for v in c])


if __name__ == "__main__":
    globals()[sys.argv[1]]()
