"""Where in the sentence does the melody live? The owner on generated speech (2026-12-29): calm = monotone beginning, more melodic end; angry = melody can run over the whole sentence. Usage: x BENCH -> table
Movement = distance between the 10th and 90th percentile of the pitch, st, in the first and in the second half of the voiced time; share = first / (first + second), .5 = as much in both, lower = the melody waits for the end.
CREMA-D: the same actor saying the same English sentence angry and neutral, so only the feeling differs; intervals over actors. Generated: anger_ref.py, 4 sentences x 2. Dulska: her pieces judged angry against judged plain (few).
Pitch slips of an octave are cut (more than 9 st from the middle); clips with under .3 s of voice in a half are left out."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
B = Path(sys.argv[2]) if len(sys.argv) > 2 else None


def halves(x, sr):
    import parselmouth
    s = parselmouth.Sound(np.asarray(x, float), float(sr)); P = s.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=600.); f = P.selected_array["frequency"]; st = 12 * np.log2(f[f > 0] / 100)
    if len(st) < 60: return None
    st = st[abs(st - np.median(st)) < 9]; m = len(st) // 2
    if m < 30: return None
    r = lambda v: np.percentile(v, 90) - np.percentile(v, 10); a, b = r(st[:m]), r(st[m:]); return a, b, a / (a + b + 1e-9), r(st)


def clip(p):
    import soundfile as sf
    try: x, sr = sf.read(str(p))
    except RuntimeError: return None
    return halves(x if x.ndim == 1 else x.mean(1), sr)


if __name__ == "__main__":
    W = sorted((B / "corpora/crema/data").rglob("*.wav"))
    with ProcessPoolExecutor(4) as ex: R = dict(zip([p.stem for p in W], ex.map(clip, W, chunksize=50)))
    G = {}
    for k, v in R.items():
        a, s, e, lv = k.split("_")
        if v: G.setdefault((a, s), {}).setdefault(e, []).append(v)
    P = {k: np.mean(v["ANG"], 0) - np.mean(v["NEU"], 0) for k, v in G.items() if len(v) == 2}; act = sorted({k[0] for k in P}); D = np.array([np.mean([v for k, v in P.items() if k[0] == a], 0) for a in act]); g = np.random.default_rng(0); bt = np.array([D[g.integers(0, len(D), len(D))].mean(0) for _ in range(2000)]); N = ("movement first half", "movement second half", "share of the first", "movement whole")
    mean = lambda e: np.mean([np.mean(v[e], 0) for v in G.values() if len(v) == 2], 0); A, C = mean("ANG"), mean("NEU"); print(f"CREMA-D: {len(P)} pairs, {len(act)} actors ({sum(v is None for v in R.values())} of {len(R)} clips left out)")
    for i, n in enumerate(N): print(f"  {n:22s} angry {A[i]:.2f}  neutral {C[i]:.2f}  difference {D[:, i].mean():+.2f} [{np.percentile(bt[:, i], 2.5):+.2f} {np.percentile(bt[:, i], 97.5):+.2f}]  same direction in {np.mean(np.sign(D[:, i]) == np.sign(D[:, i].mean())) * 100:.0f} % of actors")
    print("generated"); Q = []
    for n in range(4):
        for q in range(2): a, c = (clip(B / f"out/anger_ref/out/{n}-{k}-{q}.wav") for k in ("gniew", "spokoj")); Q.append((a, c)); print(f"  {n + 1} take {q}{' (heard)' if q == 0 else '':8s} angry {a[0]:4.1f} +{a[1]:5.1f} share {a[2]:.2f} | calm {c[0]:4.1f} +{c[1]:5.1f} share {c[2]:.2f}")
    print("  mean share: angry %.2f, calm %.2f" % tuple(np.mean([[a[2], c[2]] for a, c in Q], 0)))
    import subprocess
    from play_openers import C as PC, F
    U = json.load(open(PC / "unclear.json")); V = {1: [], 0: []}
    for l in open(Path(__file__).parent.parent / "notes/learning/heard-dulska.jsonl"):
        v = json.loads(l); h = v["heard"].lower()
        if not isinstance(v.get("at"), (int, float)) or not v["act"]: continue
        y = 1 if h.startswith(("anger", "angry", "definitely anger", "all of it angry", "held-back anger")) else 0 if h.startswith(("not angry", "no anger", "neutral", "without emotion")) else None; u = min((u for u in U if u["act"] == v["act"] - 1), key=lambda u: abs(u["t0"] - v["at"]))
        if y is None or abs(u["t0"] - v["at"]) > .3: continue
        x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(u["t0"]), "-to", str(u["t1"]), "-i", str(PC.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32); r = halves(x, 16000)
        if r: V[y].append(r)
    for y, n in ((1, "judged angry"), (0, "judged plain")): print(f"play, {n}: {len(V[y])} pieces, first {np.mean([r[0] for r in V[y]]):.1f} second {np.mean([r[1] for r in V[y]]):.1f} share {np.mean([r[2] for r in V[y]]):.2f} (spread {np.std([r[2] for r in V[y]]):.2f})")
