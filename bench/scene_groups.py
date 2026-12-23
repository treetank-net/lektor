"""Lines one character says in one go are spoken in one go: one clip for the whole run, so the voice cannot change inside it.
Two samples: "base" (the same recording for every run) and "mix" (base + the first line of the run, for the acting).
(venv/od) scene_groups.py prep|score BENCH_DIR -> learn/runs"""
import json, sys
import numpy as np
import parselmouth
from scene_full import B, L, POOLT, SR, T, VOC, level, rd, syl
D = B / "learn/runs"
RUNS = [("3", "4", "5"), ("7", "8"), ("11", "12"), ("14", "15"), ("17", "18"), ("31", "32"), ("35", "36", "37"), ("42", "43"), ("44", "45")]
X = {t[0]: t for t in T}


def prep():
    (D / "vc-in/ref").mkdir(parents=True, exist_ok=True)
    r = lambda x: x / np.sqrt(np.mean(x ** 2))
    q = lambda s: np.zeros(int(s * SR))
    items = []
    for g in RUNS:
        who, a, b = X[g[0]][1], X[g[0]][2], X[g[-1]][3]
        k = [t[0] for t in T].index(g[-1])
        end = T[k + 1][2] if k + 1 < len(T) else 268
        text = " ".join(X[n][5] for n in g)
        d = min(max(b - a, syl(text) / 6.0), end - a - 0.05)
        pool = r(rd(B / f"learn/xv/vc-in/ref/pool-{who}.wav"))
        own = X[g[0]]
        for kind in ("base", "mix"):
            if kind == "mix" and own[0] in ("7", "27"):
                continue
            y = pool if kind == "base" else np.r_[pool, q(0.12), r(rd(VOC, own[2] - 0.08, own[3] + 0.08))]
            y = np.r_[y, q(0.35)]
            parselmouth.Sound(0.9 * y / np.abs(y).max(), SR).save(str(D / f"vc-in/ref/{g[0]}-{kind}.wav"), "WAV")
            items.append({"ref": f"ref/{g[0]}-{kind}.wav", "ref_text": POOLT[who] + ("" if kind == "base" else " " + own[4]), "ref_lang": "en",
                          "text": text, "dur": round(d + 0.35, 2), "seed": 0, "out": f"{int(g[0]):04d}-{kind}-0.wav"})
        print(g, f"film {b - a:.1f} s, room {end - a:.1f} s, {syl(text)} syl -> {d:.1f} s ({syl(text) / d:.1f}/s)")
    items.sort(key=lambda x: not x["out"].endswith("base-0.wav"))
    (D / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "items")


def score():
    from spk_sim import Spk
    K, P = Spk(B), np.load(B / "learn/spk-profile.npz")
    W = json.load(open(D / "vc-out/stt.json"))
    E = {}
    for it in json.load(open(D / "vc-in/manifest.json"))["items"]:
        f = it["out"]
        x = rd(D / "vc-out" / f)
        E[f] = K.emb(x, SR)
        print(f, "voice %.2f" % (E[f] @ P[X[str(int(f[:4]))][1]]), "end %.0f" % level(x)[-3:].mean(), "| weak words:",
              " ".join(f"{w}{p}" for w, p in W[f]["words"] if p < -2.5))
    G = {"one clip per line (now in the scene)": [K.emb(rd(L / f"pick/{int(n):04d}.wav"), SR) for g in RUNS for n in g]}
    for k in ("base", "mix"):
        G["runs, " + k] = [e for f, e in E.items() if k in f]
    for k, v in G.items():
        M = np.array(v) @ np.array(v).T
        print(k, "n", len(v), "| like each other %.2f" % M[np.triu_indices(len(v), 1)].mean(), "| like Johnny %.2f" % np.mean(np.array(v) @ P["S1"]))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
