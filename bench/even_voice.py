"""Even out the voice of finished Polish clips with Chatterbox VC (melody and timing stay). Two kinds of example speech: "en" the
actor's film lines, "pl" the X-Voice takes closest to the actor's voice (Polish, so no English sounds should leak in).
(venv/od) even_voice.py prep BENCH_DIR -> learn/even/vc-in ; score BENCH_DIR after the run (jmpc, vc_variants.py)"""
import glob, json, os, re, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
sys.argv = sys.argv + []
from scene_full import B, SR, T, rd  # noqa: E402
from spk_sim import Spk  # noqa: E402
import parselmouth  # noqa: E402
D, K = B / "learn/even", Spk(B)
P = np.load(B / "learn/spk-profile.npz")
WHO = {int(t[0]): t[1] for t in T}
SAY = {int(t[0]): t[5] for t in T}
src = open(Path(__file__).parent / "scene_mix.py").read()
src = src[src.index("PICK = {") + 7:]
PICK = eval(src[:src.index("}") + 1])


def sim(x, who):
    return float(K.emb(x, SR) @ P[who])


def prep():
    (D / "vc-in/ref").mkdir(parents=True, exist_ok=True)
    (D / "vc-in/src").mkdir(exist_ok=True)
    for s in ("S0", "S1"):
        shutil.copy(B / f"learn/xv/vc-in/ref/pool-{s}.wav", D / f"vc-in/ref/en-{s}.wav")
        c = {}
        for d in ("xvb", "xvc", "xvd"):
            W = json.load(open(B / f"learn/{d}/vc-out/stt.json")) if (B / f"learn/{d}/vc-out/stt.json").exists() else {}
            for f in glob.glob(str(B / f"learn/{d}/vc-out/*.wav")):
                i = int(os.path.basename(f)[:4])
                if WHO[i] != s or i in (38, 52, 54, 57, 59) or W.get(os.path.basename(f), {"mean": 0})["mean"] < -0.3:
                    continue
                c[i] = max(c.get(i, (0, "")), (sim(rd(f), s), f))
        best = sorted(c.values(), reverse=True)[:3]
        x = np.concatenate([np.r_[(y := rd(f)) / np.sqrt(np.mean(y ** 2)), np.zeros(int(0.15 * SR))] for _, f in best])
        parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(D / f"vc-in/ref/pl-{s}.wav"), "WAV")
        print(s, [(round(a, 2), f[-26:]) for a, f in best], "joined", round(len(x) / SR, 1), "s, similarity", round(sim(x, s), 2))
    items = []
    for i, f in PICK.items():
        shutil.copy(B / f"learn/{f}.wav", D / f"vc-in/src/{i:04d}.wav")
        for r in ("en", "pl"):
            for k in (0, 1):
                items.append({"src": f"src/{i:04d}.wav", "ref": f"ref/en-{WHO[i]}.wav", "prompt": f"ref/{r}-{WHO[i]}.wav", "seed": k,
                              "out": f"{i:04d}-{r}-{k}.wav", "text": SAY[i]})
    (D / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "items")


def score():
    from build_xv import shape
    W = json.load(open(D / "vc-out/stt.json"))
    R = {r: [] for r in ("before", "en", "pl")}
    for i in PICK:
        x = rd(D / f"vc-in/src/{i:04d}.wav")
        a, o = shape(parselmouth.Sound(x, SR)), [f"{sim(x, WHO[i]):.2f}"]
        R["before"].append((sim(x, WHO[i]), 0, np.nan))
        for r in ("en", "pl"):
            v = []
            for k in (0, 1):
                y = rd(D / f"vc-out/{i:04d}-{r}-{k}.wav")
                v.append((sim(y, WHO[i]), float(np.mean(np.abs(shape(parselmouth.Sound(y, SR)) - a))), W[f"{i:04d}-{r}-{k}.wav"]["mean"]))
            R[r].append(np.mean(v, 0))
            o.append(f"{r}: voice {v[0][0]:.2f} {v[1][0]:.2f}, melody moved {v[0][1]:.1f} {v[1][1]:.1f} st, words {v[0][2]:.2f} {v[1][2]:.2f}")
        print(i, " | ".join(o))
    for r, v in R.items():
        v = np.array(v)
        print(r, "voice mean %.2f worst %.2f spread %.2f | melody moved %.2f st | words %.2f" % (v[:, 0].mean(), v[:, 0].min(), v[:, 0].std(), v[:, 1].mean(), v[:, 2].mean()))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
