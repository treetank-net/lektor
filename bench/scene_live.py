"""Livelier takes for the whole scene, one fixed voice per character (after scene_one.py; nothing there is changed).
(venv/od) scene_live.py pilot BENCH_DIR -> learn/livep/vc-in: three ways to a livelier reading, six speeches
          scene_live.py pilotreport BENCH_DIR"""
import json, shutil, sys
import numpy as np
import parselmouth
from scene_full import B, SR, T, VOC, rd
from scene_one import D as ONE, units

LIVE = {"S1": (("44", "45"), "S1"), "S0": (("53", "55"), "S0")}  # played film lines as the sample
PILOT = ("10", "26", "33", "14", "31", "47")
N = lambda x: x / np.sqrt(np.mean(x ** 2))


def widen(x, k):
    """The same voice sample with its melody stretched K times around its median (PSOLA), nothing else changed."""
    s = parselmouth.Sound(x, SR)
    m = parselmouth.praat.call(s, "To Manipulation", 0.01, 70, 450)
    t = parselmouth.praat.call(m, "Extract pitch tier")
    f = s.to_pitch(pitch_floor=70, pitch_ceiling=450).selected_array["frequency"]
    med = float(np.median(f[f > 0]))
    parselmouth.praat.call(t, "Formula", f"{med} * (self / {med}) ^ {k}")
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


if __name__ == "__main__":
    globals()[sys.argv[1]]()
