"""Does the actor keep ONE voice over his lines? (the owner, 2026-12-31: measure likeness not against the original, but every line against every other line; the same for the other characters)
Cosine of ERes2Net embeddings (voice_like.py) between clips of DIFFERENT lines, higher = more the same voice. Polish against Polish, so a change of language costs nothing; it says nothing of whether that voice is the actor's.
same(clips) -> mean over all pairs of different lines, the weakest line, and each clip against the mean of the OTHER lines. clips = [(line, file or (sound, rate))].
Usage (venv/od, from bench/): voice_same.py NAME=GLOB ...   the line is the first 4 characters of the file name"""
import glob, sys
from pathlib import Path
import numpy as np, soundfile as sf
from voice_like import embed


def same(clips):
    V = [(k, embed(*(sf.read(f, dtype="float32") if isinstance(f, (str, Path)) else f))) for k, f in clips]; K = [k for k, _ in V]; E = np.array([v for _, v in V]); C = E @ E.T; other = np.array([[a != b for b in K] for a in K])
    each = []
    for i, k in enumerate(K): m = E[[j for j, q in enumerate(K) if q != k]].mean(0); each.append(float(E[i] @ m / np.linalg.norm(m)))
    by = {k: float(np.mean([e for e, q in zip(each, K) if q == k])) for k in dict.fromkeys(K)}
    return dict(pairs=round(float(C[other].mean()), 2), lines=len(by), clips=len(K), by={k: round(v, 2) for k, v in by.items()}, each=[round(e, 2) for e in each], mean=E.mean(0) / np.linalg.norm(E.mean(0)))


def say(n, r): return f"{n:34} pairs of lines {r['pairs']:.2f} | {r['clips']} clips of {r['lines']} lines | weakest: " + ", ".join(f"{k} {v}" for k, v in sorted(r["by"].items(), key=lambda q: q[1])[:3])


if __name__ == "__main__":
    for a in sys.argv[1:]:
        n, g = a.split("=", 1); F = sorted(glob.glob(str(Path(g).expanduser())))
        if len({Path(f).name[:4] for f in F}) > 1: print(say(n, same([(Path(f).name[:4], f) for f in F])), flush=True)
