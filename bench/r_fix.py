"""Ways to keep the Polish r through VC, on Edge's own melody (film lines with an r). prep BENCH_DIR | report BENCH_DIR
  film     the actor's English sample (now)       polish   voice from the actor, prompt = Polish clips in his voice
  polish2  prompt AND voice from those clips      slow     film, source slowed 1.35x, output brought back by PSOLA
  longr    polish, each r slowed 2x in the source          (each with seeds 0-2)"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[2]).expanduser()
L, F, SR = B / "learn/rfix", B / "learn/four", 24000
T = json.load(open(F / "targets.json"))
plan = {str(l["id"]): l["spk"] for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
IDS = [i for i in T if "r" in T[i]["text"].lower()]
VARS, SEEDS, SLOW = ["film", "polish", "polish2", "slow", "longr"], 3, 1.35


def rd(p):
    s = parselmouth.Sound(str(p))
    return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)


def wr(x, p):
    parselmouth.Sound(np.clip(x, -0.99, 0.99), SR).save(str(p), "WAV")


def prep():
    from gop import gop
    from abs_loop import resynth_full
    for d in ("src", "ref"):
        (L / "vc-in" / d).mkdir(parents=True, exist_ok=True)
    # clips of the actor's voice speaking Polish, best pronounced first
    J = [((i, v), F / f"vc-out/{i.zfill(4)}-{v}.wav", T[i]["text"]) for i in T for v in ("edge", "nn", "wide")]
    G = gop(J)
    sc = lambda k: G[k]["gop"] + 0.1 * (np.mean([min(x[1], 10) for x in G[k]["r"]]) if G[k]["r"] else 3)
    items = []
    PR = {}
    for spk in sorted({plan[i] for i in T}):
        ks, used = [], set()
        for k in sorted((k for k in G if plan[k[0]] == spk), key=sc, reverse=True):
            if k[0] not in used:
                used.add(k[0]); ks.append(k)
        for hold in [i for i in IDS if plan[i] == spk]:  # never the line itself in its own prompt
            x, names = np.zeros(0), []
            for i, v in [k for k in ks if k[0] != hold]:
                if len(x) > 8.5 * SR:
                    break
                y = rd(F / f"vc-out/{i.zfill(4)}-{v}.wav").values[0]
                x = np.r_[x, y[:len(y) - int(0.15 * SR)]]
                names.append(f"{i}{v}")
            wr(x[:int(9.6 * SR)], L / f"vc-in/ref/pl-{hold}.wav")
            PR[hold] = names
    E = gop([(i, F / f"vc-in/src/{i.zfill(4)}-edge.wav", T[i]["text"]) for i in IDS])
    for i in IDS:
        s = rd(F / f"vc-in/src/{i.zfill(4)}-edge.wav")
        wr(s.values[0], L / f"vc-in/src/{i}.wav")
        wr(rd(F / f"vc-in/ref/{i.zfill(4)}.wav").values[0], L / f"vc-in/ref/en-{i}.wav")
        wr(resynth_full(s, lambda t, o: o, [(0, SLOW), (s.duration, SLOW)]).values[0], L / f"vc-in/src/{i}-slow.wav")
        pts = [(0, 1.0)]
        for _, _, a, b in E[i]["r"]:
            a, b = a - 0.015, b + 0.015
            if a > pts[-1][0] + 0.01:
                pts += [(a, 1.0), (a + 0.004, 2.0), (b, 2.0), (b + 0.004, 1.0)]
        wr(resynth_full(s, lambda t, o: o, pts).values[0], L / f"vc-in/src/{i}-longr.wav")
        en, pl = f"ref/en-{i}.wav", f"ref/pl-{i}.wav"
        for v, (src, ref, pr) in {"film": ("", en, en), "polish": ("", en, pl), "polish2": ("", pl, pl), "slow": ("-slow", en, en),
                                  "longr": ("-longr", en, pl)}.items():
            for k in range(SEEDS):
                items.append({"src": f"src/{i}{src}.wav", "ref": ref, "prompt": pr, "seed": k, "out": f"{i}-{v}-{k}.wav"})
    (L / "vc-in/manifest.json").write_text(json.dumps({"items": items}))
    (L / "edge.json").write_text(json.dumps(E))
    print(len(items), "items; lines", IDS, "prompts", PR)


def report():
    from gop import gop
    from abs_loop import resynth_full
    for p in (L / "vc-out").glob("*-slow-*.wav"):
        q = L / "vc-out" / p.name.replace("-slow-", "-slowb-")
        if not q.exists():
            s = rd(p)
            wr(resynth_full(s, lambda t, o: o, [(0, 1 / SLOW), (s.duration, 1 / SLOW)]).values[0], q)
    V = ["film", "polish", "polish2", "slowb", "longr"]
    G = gop([((i, v, k), L / f"vc-out/{i}-{v}-{k}.wav", T[i]["text"]) for i in IDS for v in V for k in range(SEEDS)])
    E = json.loads((L / "edge.json").read_text())
    rs = lambda g: [x[1] for x in g["r"]]
    print("edge before VC: r", round(np.mean([x for i in IDS for x in rs(E[i])]), 1), "gop", round(np.mean([E[i]["gop"] for i in IDS]), 2))
    for v in V:
        a = [x for i in IDS for k in range(SEEDS) for x in rs(G[(i, v, k)])]
        b = [x for i in IDS for x in rs(max((G[(i, v, k)] for k in range(SEEDS)), key=lambda g: min(rs(g))))]
        d = [np.mean([np.mean(rs(G[(i, v, k)])) - np.mean(rs(G[(i, "film", k)])) for k in range(SEEDS)]) for i in IDS]
        print(f"{v:8} r mean {np.mean(a):5.1f} weak (<3) {np.mean([x < 3 for x in a]):.0%} | best take of 3: {np.mean(b):5.1f} weak {np.mean([x < 3 for x in b]):.0%}"
              f" | gop {np.mean([G[(i, v, k)]['gop'] for i in IDS for k in range(SEEDS)]):.2f} | lines better than film {sum(x > 0 for x in d)}/{len(d)}")
    for i in IDS:
        print(i, T[i]["text"][:40], "edge", np.round(rs(E[i]), 1), {v: [round(float(min(rs(G[(i, v, k)]))), 1) for k in range(SEEDS)] for v in V})
    (L / "gop.json").write_text(json.dumps({"|".join(map(str, k)): v for k, v in G.items()}))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
