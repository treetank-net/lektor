"""Does he speak Polish like a Pole? (the owner, 2026-12-30 21:36: learn to detect a foreign accent; clean Polish is the aim in 99 % of cases). Usage (from bench/):
venv/edge: accent_ear.py make BENCH      the same 30 sentences by 2 Polish and 6 foreign voices of Edge ("a strong foreign accent", the owner) -> corpora/accent/VOICE/NN.mp3 (generic sentences, nothing of the film)
venv/od:   accent_ear.py hear BENCH DIR|corpora  what the inside of a many-language speech model (MMS) holds, mean over the clip, every other layer -> DIR/accent.npz
venv/od:   accent_ear.py test BENCH      learn on some voices, try on voices never heard; then the clips the owner has judged
Watch out: natives here are 2 made voices and 9 real actors (nEMO), foreigners are all made voices, so "made or real" can pass for "foreign or not": the numbers which count are the left-out MADE Polish voice and the owner's own clips."""
import json, sys
from pathlib import Path
import numpy as np
B = Path(sys.argv[2]).expanduser(); C = B / "corpora/accent"; LAY = range(1, 24, 2)
FOREIGN = "en-US-Andrew en-US-Ava en-US-Brian en-US-Emma en-AU-William ko-KR-Hyunsu".split(); NATIVE = "pl-PL-Marek pl-PL-Zofia".split()


def make():
    import asyncio, edge_tts
    async def go():
        for v in NATIVE + FOREIGN:
            (C / v).mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(l.strip() for l in open(B / "src/corpus-pl.txt", encoding="utf8") if l.strip()):
                f = C / v / f"{i:02d}.mp3"
                if not f.exists():
                    try: await edge_tts.Communicate(t, v + ("Multilingual" if v in FOREIGN else "") + "Neural").save(str(f))
                    except Exception as e: print(f, repr(e)[:80]); f.exists() and f.rename(f.with_suffix(".bad"))
            print(v, len(list((C / v).glob("*.mp3"))), flush=True)
    asyncio.run(go())


def sound(f):
    import subprocess
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-af", "highpass=f=70,lowpass=f=7000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32); i = np.where(abs(x) > .03 * abs(x).max())[0]; x = x[i[0]:i[-1] + 1]; return x * .08 / (np.sqrt((x ** 2).mean()) + 1e-9)


def inside(F, out):
    import torch, abs_loop as AL
    torch.set_num_threads(2); m = AL._fa()["model"]; m = getattr(m, "model", m); old = dict(np.load(out)) if out.exists() else {}
    for n, f in enumerate(F):
        k = str(f.relative_to(B))
        if k in old: continue
        with torch.inference_mode(): H = m.extract_features(torch.from_numpy(sound(f).copy())[None])[0]
        old[k] = np.stack([np.r_[H[l][0].mean(0).numpy(), H[l][0].std(0).numpy()] for l in LAY]).astype("float32")
        if n % 40 == 0: print(n, "of", len(F), flush=True); np.savez(out, **old)
    np.savez(out, **old); return old


def hear():
    if sys.argv[3] != "corpora": D = Path(sys.argv[3]).expanduser(); inside(sorted(D.glob("*.wav")), D / "accent.npz"); return
    F = [f for v in NATIVE + FOREIGN for f in sorted((C / v).glob("*.mp3"))]; W = {}
    for f in sorted((B / "corpora/nEMO/wav").rglob("*.wav")): W.setdefault(f.name.split("_")[0], []).append(f)
    F += [f for w in W.values() for f in w[::max(len(w) // 20, 1)][:20]]; print(len(F), "clips,", {w: len(q) for w, q in W.items()}); inside(F, C / "accent.npz")


def fit(X, y, G):  # the same weight for every voice; ridge, few hundred clips against 2048 numbers
    m, s = X.mean(0), X.std(0) + 1e-6; Z = (X - m) / s; w = np.array([1 / sum(G == g) for g in G]); w *= np.where(y > 0, 1 / w[y > 0].sum(), 1 / w[y < 0].sum()); b0 = (w * y).sum() / w.sum(); K = Z @ Z.T; a = np.linalg.solve(K + 300 * np.diag(1 / (w * len(w))), y - b0); u = Z.T @ a; return lambda Q: (Q - m) / s @ u + b0


def auc(p, n): return float(np.mean([(a > b) + .5 * (a == b) for a in p for b in n]))


def test():
    D = dict(np.load(C / "accent.npz")); K = list(D); G = np.array([Path(k).parent.name if "accent/" in k else Path(k).name.split("_")[0] for k in K]); y = np.array([1. if g in FOREIGN else -1. for g in G]); A = np.stack([D[k] for k in K]); T = {}
    for d in sys.argv[3:]: T |= {k: v for k, v in np.load(Path(d).expanduser() / "accent.npz").items()}
    way = lambda k: Path(k).stem[5:]; print({w: sum(way(k) == w for k in T) for w in sorted({way(k) for k in T})})
    for j, l in enumerate(LAY):
        X = A[:, j]; r = []
        for v in NATIVE:
            for q in FOREIGN: o = (G == v) | (G == q); s = fit(X[~o], y[~o], G[~o])(X[o]); r.append((auc(s[y[o] > 0], s[y[o] < 0]), np.mean((s > 0) == (y[o] > 0))))
        f = fit(X, y, G); S = {}
        for k, v in T.items(): S.setdefault(way(k), []).append(float(f(v[None, j])[0]))
        print(f"layer {l:2}: voices never heard, AUC {np.mean([a for a, _ in r]):.2f} (worst pair {min(a for a, _ in r):.2f}), right {np.mean([b for _, b in r]):.0%} | judged clips, + = foreign:", {w: round(float(np.mean(s)), 2) for w, s in sorted(S.items())})


if __name__ == "__main__": globals()[sys.argv[1]]()
