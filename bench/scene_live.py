"""Livelier takes for the whole scene, one fixed voice per character (after scene_one.py; nothing there is changed).
(venv/od) scene_live.py pilot BENCH_DIR -> learn/livep/vc-in: three ways to a livelier reading, six speeches
          scene_live.py pilotreport BENCH_DIR
          scene_live.py heights BENCH_DIR  -> learn/live/heights.json: the actor's height per speech, and our own zero per character
          scene_live.py heights2 BENCH_DIR -> learn/live/heights-words.json: the same, only while words are spoken (for the full scene)
          scene_live.py pilot2 | pilot2report BENCH_DIR -> learn/liveh: the stretched sample against the same sample moved to the actor's height
          scene_live.py prep BENCH_DIR ARM -> learn/live/vc-in: 4 takes of every speech (the owner's own clips and the radio stay as they are)
          scene_live.py pick BENCH_DIR     -> learn/live/pick, pick.json (rule: see pick)
          scene_live.py mixes BENCH_DIR one -> learn/live/mix/{old,new}: both builds through one and the same mixer, equal loudness
          scene_live.py verdict BENCH_DIR  -> learn/live/verdict.json, before anyone listens
          scene_live.py page BENCH_DIR     -> listen/porownanie (blind), key in learn/live/key.json"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import parselmouth
import scene_full
from scene_full import B, SR, T, VOC, rd, syl
from scene_one import D as ONE, GLUED, KEEP, LEAD, NAMES, TAIL, db, pieces, place, speech_level, units
LV = B / "learn/live"
TOP = {"S0": 777, "S1": 500, "R": 500}  # pitch ceiling, Hz: 3 times the usual height, at least 500 (waves.py); her shouts pass 500
FIXED = (*KEEP, "58")  # 58: the third build's own clip, which the owner heard as good (23 December); the same in both scenes
NEW42 = "Pamiętasz, jak byliśmy tu kiedyś, jeszcze jako małe dzieci?"  # the owner: the old text left out part of the original

LIVE = {"S1": (("44", "45"), "S1"), "S0": (("53", "55"), "S0")}  # played film lines as the sample
PILOT = ("10", "26", "33", "14", "31", "47")
N = lambda x: x / np.sqrt(np.mean(x ** 2))


def widen(x, k, up=0.0):
    """The same voice sample with its melody stretched K times around its median and moved by UP semitones (PSOLA), nothing else changed."""
    s = parselmouth.Sound(x, SR)
    m = parselmouth.praat.call(s, "To Manipulation", 0.01, 70, 450)
    t = parselmouth.praat.call(m, "Extract pitch tier")
    f = s.to_pitch(pitch_floor=70, pitch_ceiling=450).selected_array["frequency"]
    med = float(np.median(f[f > 0]))
    parselmouth.praat.call(t, "Formula", f"{med * 2 ** (up / 12)} * (self / {med}) ^ {k}")
    parselmouth.praat.call([m, t], "Replace pitch tier")
    return parselmouth.praat.call(m, "Get resynthesis (overlap-add)").values[0]


def rng(x):
    """Melody range (5th to 95th percentile, semitones) and mean movement (st per 10 ms frame, times 100 = st/s)."""
    f = parselmouth.Sound(np.asarray(x, float), SR).to_pitch(pitch_floor=70, pitch_ceiling=450).selected_array["frequency"]
    s = 12 * np.log2(np.where(f > 0, f, np.nan))
    q = np.abs(np.diff(s))
    return float(np.nanpercentile(s, 95) - np.nanpercentile(s, 5)), float(np.nanmean(q[q < 1.5]) * 100)


def save_ref(p, x):
    m = int(0.03 * SR)
    x = x.copy()
    x[-m:] *= np.linspace(1, 0, m)
    parselmouth.Sound(np.r_[0.9 * x / np.abs(x).max(), np.zeros(int(0.35 * SR))], SR).save(str(p), "WAV")


def pilot():
    O = B / "learn/livep/vc-in"
    (O / "ref").mkdir(parents=True, exist_ok=True)
    text = {t[0]: t for t in T}
    en = {}
    for s in ("S0", "S1"):
        shutil.copy(ONE / f"vc-in/ref/{s}.wav", O / f"ref/{s}.wav")
        x = rd(ONE / f"vc-in/ref/{s}.wav")[:-int(0.35 * SR)]
        save_ref(O / f"ref/{s}-wide.wav", widen(x, 1.5))
        ids = LIVE[s][0]
        y = np.concatenate([np.r_[N(rd(VOC, text[i][2] - 0.05, text[i][3] + 0.08)), np.zeros(int(0.12 * SR))] for i in ids])
        save_ref(O / f"ref/{s}-play.wav", y)
        en[s] = " ".join(text[i][4] for i in ids)
        print(s, *[(n, [round(v, 1) for v in rng(rd(O / f"ref/{s}{n}.wav"))]) for n in ("", "-wide", "-play")])
    base = {x["out"][:4]: x for x in json.load(open(ONE / "vc-in/manifest.json"))["items"] if x["seed"] == 0}
    items = []
    for i in PILOT:
        b, s = base[f"{int(i):04d}"], text[i][1]
        for arm, ch in (("wide", {"ref": f"ref/{s}-wide.wav"}), ("free", {"cfg": 1.2, "cfg2": 2.5}), ("play", {"ref": f"ref/{s}-play.wav", "ref_text": en[s]})):
            items.append({**b, **ch, "out": f"{int(i):04d}-{arm}-0.wav"})
    (O / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "clips", [x["text"] for x in items[::3]])


def pilotreport():
    from spk_sim import Spk
    K, P = Spk(B), np.load(B / "learn/spk-profile.npz")
    o, one = B / "learn/livep/vc-out", ONE / "vc-out"
    W = json.load(open(one / "stt.json")) | (json.load(open(o / "stt.json")) if (o / "stt.json").exists() else {})
    text, R = {t[0]: t for t in T}, {}
    C = {s: N(np.mean([K.emb(rd(f), SR) for u in units() if u[0][1] == s for f in one.glob(f"{int(u[0][0]):04d}-one-0.wav")][:12], 0)) for s in ("S0", "S1")}
    C = {s: v / np.linalg.norm(v) for s, v in C.items()}
    for i in PILOT:
        s = text[i][1]
        for f in sorted(one.glob(f"{int(i):04d}-one-*.wav")) + sorted(o.glob(f"{int(i):04d}-*.wav")):
            x = rd(f)
            e, r = K.emb(x, SR), rng(x)
            v = (*r, float(e @ C[s]), float(e @ P[s]), min(q for _, q in W[f.name]["words"]) if f.name in W else np.nan)
            R.setdefault(f.stem[5:-2], []).append(v)
            print(f.stem, *[round(q, 2) for q in v])
    print("arm: range st, movement st/s, voice against the third build, against the film, worst word")
    for a, v in R.items():
        print(a, len(v), np.round(np.nanmean(v, 0), 2))


def liveliness(x, top=450):
    """Melody range, 5th to 95th percentile in semitones, after a 50 ms median filter (single-frame octave errors must not count)."""
    from scipy.signal import medfilt
    f = parselmouth.Sound(np.asarray(x, float), SR).to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=top).selected_array["frequency"]
    s = 12 * np.log2(medfilt(f, 5)[medfilt(f, 5) > 0])
    return float(np.percentile(s, 95) - np.percentile(s, 5)) if len(s) > 10 else 0.0


def text42():
    k = next(k for k, t in enumerate(T) if t[0] == "42")
    T[k] = (*T[k][:5], NEW42)


def prep():
    arm, O = sys.argv[3], LV / "vc-in"
    O.mkdir(parents=True, exist_ok=True)
    shutil.copytree(B / "learn/livep/vc-in/ref", O / "ref", dirs_exist_ok=True)
    if arm == "up":  # its own folder of takes: run "prep B up" only after pilot2report says PASS
        O = B / "learn/liveup/vc-in"
        (O / "ref").mkdir(parents=True, exist_ok=True)
        high_refs(O, [u[0][0] for u in units() if u[0][1] != "R" and u[0][0] not in FIXED], "heights-words.json")
    who = {t[0]: t for t in T}
    base = [x for x in json.load(open(ONE / "vc-in/manifest.json"))["items"] if x["seed"] == 0 and "/R." not in x["ref"] and str(int(x["out"][:4])) not in FIXED]
    items = []
    for q in range(4):
        for x in base:
            i, s = str(int(x["out"][:4])), who[str(int(x["out"][:4]))][1]
            x = {**x, "seed": 100 + q, "out": f"{x['out'][:4]}-{arm}-{q}.wav"}
            if i == "42":
                x |= {"text": NEW42, "dur": round(syl(NEW42) / 5.6 + LEAD + TAIL, 2)}
            if "wide" in arm:
                x["ref"] = f"ref/{s}-wide.wav"
            if arm == "up":
                x["ref"] = f"ref/{s}-up{i}.wav"
            if "free" in arm:
                x |= {"cfg": 1.2, "cfg2": 2.5}
            if "play" in arm:
                x |= {"ref": f"ref/{s}-play.wav", "ref_text": " ".join(who[k][4] for k in LIVE[s][0])}
            items.append(x)
    (O / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "clips")


SRC = B / "learn/liveup/vc-out" if (B / "learn/liveup/vc-out/stt.json").exists() else LV / "vc-out"
MAXRANGE = 18  # above the owner's own widest edit (18.4 st): a tracking error or a broken voice


def pick():
    """Rule fixed before any livelier take of the full scene existed. A take is clean when: no word below -3.5 in Whisper's word score (names
    excepted), its end is not cut (last frames at least 22 dB under the peak), its sentences do not run together, it ends at most 0.15 s
    after the next speech starts, its voice is at most 0.05 further from the character's centre in the third build than the
    third build's own take, and its range is at most MAXRANGE. Of the clean takes and the third build's take, the liveliest wins."""
    from spk_sim import Spk
    K, E1, W1, W = Spk(B), np.load(ONE / "vc-out-voice.npz"), json.load(open(ONE / "vc-out/stt.json")), json.load(open(SRC / "stt.json"))
    U0 = units()
    who = {f"{int(u[0][0]):04d}": u[0][1] for u in U0}
    C = {s: (lambda m: m / np.linalg.norm(m))(np.mean([E1[f] for f in E1.files if who[f[:4]] == s and f in W1], 0)) for s in ("S0", "S1", "R")}

    def rate(f, u, end, ws, e):
        x = rd(f)
        P, lv = pieces(x, u)
        at, stop = place(P, u)
        v, w, cut = float(e @ C[u[0][1]]), min([q for t, q in ws if not t.lower().startswith(NAMES)] or [0]), float(db(x)[-8:-2].max())
        why = [n for n, q in (("CUT", cut > -22), ("WORD", w < -3.5), ("GLUED", any(q > GLUED for q in lv)), ("LATE", stop > end + 0.15)) if q]
        cost = 3 * (1 - v) + max(-w - 2, 0) * 0.5 + (2 if cut > -22 else 0) + max(stop - end, 0) * 3 + sum(0.5 for q in lv if q > GLUED)
        return {"f": str(f.relative_to(B)), "P": P, "at": at, "voice": round(v, 3), "word": round(w, 2), "range": round(liveliness(x, TOP[u[0][1]]), 1), "why": why, "cost": cost}
    end = lambda j: U0[j + 1][0][2] if j + 1 < len(U0) else 268.0
    old = {}
    for j, u in enumerate(U0):  # the third build's choice, by its own cost
        if u[0][0] not in FIXED and u[0][1] != "R":
            c = [rate(f, u, end(j), W1[f.name]["words"], E1[f.name]) for f in sorted((ONE / "vc-out").glob(f"{int(u[0][0]):04d}-*.wav")) if f.name in W1]
            old[u[0][0]] = min(c, key=lambda q: q["cost"])
    text42()
    U1 = units()
    (LV / "pick").mkdir(parents=True, exist_ok=True)
    times, R = json.load(open(ONE / "pick/times.json")), {}
    for f in (ONE / "pick").glob("*.wav"):
        shutil.copy(f, LV / "pick" / f.name)
    for j, u in enumerate(U1):
        i = u[0][0]
        if i not in old:
            continue
        o = old[i]
        c = [rate(f, u, end(j), W[f.name]["words"], K.emb(rd(f), SR)) for f in sorted((SRC).glob(f"{int(i):04d}-*.wav"))]
        for z in c:
            z["why"] += [n for n, q in (("VOICE", z["voice"] < o["voice"] - 0.05), ("RANGE", z["range"] > MAXRANGE)) if q]
        clean = [z for z in c if not z["why"]]
        if i == "42":
            z = max(clean, key=lambda z: z["range"]) if clean else min(c, key=lambda z: (len(z["why"]), z["cost"]))
        else:
            z = max(clean + [o], key=lambda z: z["range"])
        R[i] = {"lines": [t[0] for t in u], "who": u[0][1], "new": z is not o, "clean": len(clean), "takes": len(c),
                "old": {k: o[k] for k in ("f", "voice", "word", "range", "why")}, "use": {k: z[k] for k in ("f", "voice", "word", "range", "why")},
                "rejected": [z["why"] for z in c if z["why"]]}
        print(i, u[0][1], "NEW" if z is not o else "old", f"clean {len(clean)}/{len(c)}", f"range {o['range']} -> {z['range']}, voice {o['voice']} -> {z['voice']}", *z["why"], "| rejected", *["+".join(y["why"]) for y in c if y["why"]])
        if z is o:
            continue
        g = 0.05 / speech_level(np.concatenate([x for x in z["P"] if x is not None]))
        for t, x, q in zip(u, z["P"], z["at"]):
            x = np.zeros(int(0.05 * SR)) if x is None else x
            parselmouth.Sound(np.clip(x * g, -0.99, 0.99), SR).save(str(LV / f"pick/{int(t[0]):04d}.wav"), "WAV")
            times[t[0]] = {"at": q, "loud": [u[0][2], u[-1][3]]}
    json.dump(times, open(LV / "pick/times.json", "w"))
    json.dump(R, open(LV / "pick.json", "w"), ensure_ascii=False, indent=1)
    n = [r for r in R.values() if r["new"]]
    print(len(n), "of", len(R), "speeches are new; range, all speeches, old -> new:", *[round(float(np.mean([r[k]["range"] for r in R.values()])), 1) for k in ("old", "use")])


def lufs(p):
    import re, subprocess
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", e)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", e)[-1])


def mixes():
    """Same mixer for both; only the folder of clips differs. Needs "one" on the command line (scene_full.mix reads it)."""
    import subprocess
    M = {}
    for name, src in (("old", "learn/one/pick"), ("new", "learn/live/pick")):
        scene_full.OUT, scene_full.ONE = f"learn/live/mix/{name}", src
        O = B / scene_full.OUT
        O.mkdir(parents=True, exist_ok=True)
        if not (O / "obraz.mp4").exists():
            shutil.copy(B / "listen/cala/obraz.mp4", O / "obraz.mp4")
        scene_full.mix()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "12", "-to", "268", "-i", str(O / "dubbing.wav"), str(O / "cut.wav")], check=True)
        M[name] = lufs(O / "cut.wav")
    goal = min(min(i for i, _ in M.values()), min(i - p - 1.5 for i, p in M.values()))  # the same loudness, peaks at most -1.5 dBFS
    for name, (i, p) in M.items():
        O = B / f"learn/live/mix/{name}"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(O / "obraz.mp4"), "-i", str(O / "cut.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f"volume={goal - i:.2f}dB",
                        "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-shortest", "-movflags", "+faststart", str(O / "final.mp4")], check=True)
        print(name, "loudness and peak before", (i, p), "after", lufs(O / "final.mp4"))


def verdict():
    """The primary measure of notes/dub-measure.md section 8 on every line of both builds."""
    import datetime
    from measure_feats import Embedder, load
    E, X = Embedder(), {}
    P = [t for t in T if t[1] != "R"]
    for t in P:
        for v, a in (("orig", (VOC, t[2] - 0.05, t[3] + 0.05)), ("old", (ONE / f"pick/{int(t[0]):04d}.wav",)), ("new", (LV / f"pick/{int(t[0]):04d}.wav",))):
            x = load(*a)
            if np.any(x) and len(x) > 3000:
                h, g = E(x)
                X[t[0], v] = (h[9], g)
    P = [t for t in P if all((t[0], v) in X for v in ("orig", "old", "new"))]
    un = lambda v: v / np.linalg.norm(v)
    mean = {(s, v, e): np.mean([X[t[0], v][e] for t in P if t[1] == s], 0) for s in ("S0", "S1") for v in ("orig", "old", "new") for e in (0, 1)}
    val = lambda t, v: sum(float(un(X[t[0], "orig"][e] - mean[t[1], "orig", e]) @ un(X[t[0], v][e] - mean[t[1], v, e])) for e in (0, 1))
    changed = {i for r in json.load(open(LV / "pick.json")).values() if r["new"] for i in r["lines"]}
    R, rg = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "scale": "sum of two cosines, -2 to 2, higher = closer to the actor's delivery"}, np.random.default_rng(0)
    d = {t[0]: (val(t, "old"), val(t, "new")) for t in P}
    for name, ids in (("all lines", list(d)), ("lines that differ", [i for i in d if i in changed])):
        z = np.array([d[i][1] - d[i][0] for i in ids])
        b = [np.mean(rg.choice(z, len(z))) for _ in range(5000)]
        R[name] = {"n": len(z), "old": round(float(np.mean([d[i][0] for i in ids])), 3), "new": round(float(np.mean([d[i][1] for i in ids])), 3), "new minus old": round(float(z.mean()), 3),
                   "interval95": [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])], "new better on": int((z > 0).sum())}
    R["trusted"], R["lines"] = len(sys.argv) > 3 and sys.argv[3] == "trusted", {i: [round(v, 3) for v in q] for i, q in d.items()}
    f = LV / "verdict.json"
    assert not f.exists(), "a verdict is already saved; it is never replaced"
    json.dump(R, open(f, "w"), indent=1)
    print({k: v for k, v in R.items() if k != "lines"})


def page():
    import datetime, secrets
    O = B / "listen/porownanie"
    assert (LV / "verdict.json").exists(), "the verdict comes first"
    assert not (LV / "key.json").exists(), "the order is already drawn"
    O.mkdir(parents=True, exist_ok=True)
    order = ["old", "new"] if secrets.randbelow(2) else ["new", "old"]
    for k, n in enumerate(order, 1):
        (O / f"wersja{k}.mp4").write_bytes((LV / f"mix/{n}/final.mp4").read_bytes())
    json.dump({"drawn": datetime.datetime.now().isoformat(timespec="seconds"), **{f"wersja{k}": n for k, n in enumerate(order, 1)}}, open(LV / "key.json", "w"))
    shutil.copy(Path(__file__).with_name("scene_live.html"), O / "index.html")
    print("page", O / "index.html")


HIGH, CALM = ("55", "56", "58", "59"), ("10", "38")
EXTRA = ("60",)  # described only, not part of the acceptance rule
CAP, IGNORE = 5.0, 10.0  # the sample moves at most this far (st); an actor's height beyond IGNORE is taken for a tracking error


def heights():
    """bench/line_height.py's measure: median pitch of a speech against the median over the character's speeches."""
    from concurrent.futures import ProcessPoolExecutor
    from line_height import med
    U = [u for u in units() if u[0][1] in ("S0", "S1")]
    with ProcessPoolExecutor(2) as ex:
        a = list(ex.map(med, [(None, u[0][2], u[-1][3], TOP[u[0][1]]) for u in U]))
        o = list(ex.map(med, [(ONE / f"pick/{int(u[0][0]):04d}.wav", 0, 0, TOP[u[0][1]]) for u in U]))
    z = lambda v, s: float(np.nanmedian([q for q, u in zip(v, U) if u[0][1] == s]))
    R = {"zero": {s: z(o, s) for s in ("S0", "S1")}, "actor": {u[0][0]: round(float(q - z(a, u[0][1])), 1) for q, u in zip(a, U)},
         "third build": {u[0][0]: round(float(q - z(o, u[0][1])), 1) for q, u in zip(o, U)}}
    LV.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(LV / "heights.json", "w"), indent=1)
    print({i: (h, round(shift(h), 1)) for i, h in R["actor"].items()})


POOLED_EN = {"6": "Well, if it really bugged you, Johnny, you wouldn't do it.", "28": "I think you complain just to hear yourself talk.",
             "7": "You think I wanna blow Sunday on a scene like this?", "27": "Oh, look, I already lost an hour's sleep in the time change."}


def actor(u):
    from said import english, said
    return said(parselmouth.Sound(rd(VOC, u[0][2], u[-1][3]), SR), english(" ".join(t[4] or POOLED_EN[t[0]] for t in u)), TOP[u[0][1]])


def ours(f, u):
    from abs_loop import words_of
    from said import said
    return said(parselmouth.Sound(rd(f), SR), " ".join(" ".join(words_of(t[5])) for t in u), TOP[u[0][1]])


def heights2():
    """Height targets for the full scene, measured only while words are spoken. The pilot keeps heights.json, which its rule was written with."""
    U, old = [u for u in units() if u[0][1] in ("S0", "S1")], json.load(open(LV / "heights.json"))["actor"]
    M = {u[0][0]: actor(u) for u in U}
    z = {s: float(np.nanmedian([M[u[0][0]]["height"] for u in U if u[0][1] == s])) for s in ("S0", "S1")}
    R = {"actor zero Hz": {s: round(2 ** (v / 12)) for s, v in z.items()}, "actor": {u[0][0]: round(M[u[0][0]]["height"] - z[u[0][1]], 1) for u in U}}
    json.dump(R, open(LV / "heights-words.json", "w"), indent=1)
    print("actor's usual height, Hz", R["actor zero Hz"])
    for i, h in R["actor"].items():
        a, b = shift(old[i]), shift(h)
        print(f"{i:>3s} height {old[i]:+5.1f} -> {h:+5.1f}, sample moves {a:+.1f} -> {b:+.1f}", *(["fixed clip, not used"] if i in FIXED else []), *(["OVER 2 st"] if abs(a - b) > 2 or not np.isfinite(h) else []))


def shift(h):
    return 0.0 if not np.isfinite(h) or abs(h) > IGNORE else float(np.clip(h, -CAP, CAP))


def high_refs(O, ids, src="heights.json"):
    H, who = json.load(open(LV / src))["actor"], {t[0]: t[1] for t in T}
    for i in ids:
        save_ref(O / f"ref/{who[i]}-up{i}.wav", widen(rd(ONE / f"vc-in/ref/{who[i]}.wav")[:-int(0.35 * SR)], 1.5, shift(H[i])))


def pilot2():
    O, who = B / "learn/liveh/vc-in", {t[0]: t[1] for t in T}
    (O / "ref").mkdir(parents=True, exist_ok=True)
    for s in ("S0", "S1"):
        shutil.copy(B / f"learn/livep/vc-in/ref/{s}-wide.wav", O / "ref")
    high_refs(O, HIGH + CALM + EXTRA)
    base = {x["out"][:4]: x for x in json.load(open(ONE / "vc-in/manifest.json"))["items"] if x["seed"] == 0}
    items = [{**base[f"{int(i):04d}"], "seed": 200 + q, "ref": f"ref/{who[i]}-{'wide' if arm == 'wide' else 'up' + i}.wav", "out": f"{int(i):04d}-{arm}-{q}.wav"}
             for ids in (HIGH + CALM, EXTRA) for q in range(2) for i in ids for arm in ("wide", "up")]  # the rule's clips first
    (O / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "clips")


def pilot2report():
    """Acceptance rule: notes/learning/naturalness.md, "Livelier sample plus height"."""
    from line_height import med
    from spk_sim import Spk
    K, P, H, o = Spk(B), np.load(B / "learn/spk-profile.npz"), json.load(open(LV / "heights.json")), B / "learn/liveh/vc-out"
    W, E1, who = json.load(open(o / "stt.json")), np.load(ONE / "vc-out-voice.npz"), {f"{int(t[0]):04d}": t[1] for t in T}
    C = {s: (lambda m: m / np.linalg.norm(m))(np.mean([E1[f] for f in E1.files if who[f[:4]] == s], 0)) for s in ("S0", "S1")}
    U, R = {u[0][0]: u for u in units()}, {}
    two = lambda q: [round(q["slope"], 1), round(q["moves"], 1)]
    for i in HIGH + CALM + EXTRA:
        s = who[f"{int(i):04d}"]
        for arm in ("wide", "up"):
            for q in range(2):
                f = o / f"{int(i):04d}-{arm}-{q}.wav"
                if not f.exists() and i in EXTRA:
                    continue
                x = rd(f)
                e = K.emb(x, SR)
                w = min([v for t, v in W[f.name]["words"] if not t.lower().startswith(NAMES)] or [0])
                R[i, arm, q] = (float(med((f, 0, 0, TOP[s]))) - H["zero"][s], float(e @ C[s]), float(e @ P[s]), w, liveliness(x, TOP[s]))
            print(i, s, arm, f"actor {H['actor'][i]:+.1f}, sample moved {shift(H['actor'][i]) if arm == 'up' else 0:+.1f}: height, voice (third build, film), word, range", *[[round(v, 2) for v in R[i, arm, q]] for q in range(2) if (i, arm, q) in R])
        print("   description only, while words are spoken: slope st/s and movement st, actor", two(actor(U[i])), "third build", two(ours(ONE / f"pick/{int(i):04d}.wav", U[i])),
              *[f"{arm}-{q} {two(ours(o / f'{int(i):04d}-{arm}-{q}.wav', U[i]))}" for arm in ("wide", "up") for q in range(2) if (i, arm, q) in R])
    m = lambda ids, arm, k: np.array([np.nanmean([R[i, arm, q][k] for q in range(2)]) for i in ids])
    goal = np.array([shift(H["actor"][i]) for i in HIGH])
    up, wide = m(HIGH, "up", 0), m(HIGH, "wide", 0)
    dv = m(HIGH + CALM, "up", 1) - m(HIGH + CALM, "wide", 1)
    lost = [sum(R[i, a, q][3] < -3.5 for i in HIGH + CALM for q in range(2)) for a in ("wide", "up")]
    ok = {"height: high lines at least 2 st above the stretched sample": float((up - wide).mean()) >= 2,
          "height: nearer the goal": float(np.abs(up - goal).mean()) < float(np.abs(wide - goal).mean()),
          "voice: mean loss at most 0.05": float(dv.mean()) >= -0.05, "voice: no speech loses over 0.15": float(dv.min()) >= -0.15,
          "words: at most one more bad take": lost[1] <= lost[0] + 1}
    print("height gain", np.round(up - wide, 1), "voice change", np.round(dv, 2), "bad takes", lost)
    print(*[f"{'yes' if v else 'NO '} {k}" for k, v in ok.items()], "PASS" if all(ok.values()) else "FAIL: the stretched sample alone is used", sep="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
