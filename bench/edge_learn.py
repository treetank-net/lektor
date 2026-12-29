"""Learn anger from Edge's pairs (edge_pairs.py), try it on real speech. Usage: x BENCH hear FOLDER (jmpc: the emotion model's 1024 numbers for every wav of out/FOLDER -> heard.npz) | x BENCH score FOLDER (laptop)
Three questions: is there any difference left after the lead-in is cut; does what was learned on one voice hold for the other; does it tell the owner's angry places in Dulska."""
import json, subprocess, sys
import numpy as np
from emo_ready import C, hear, model
O = C.parent.parent / "out" / sys.argv[4]
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)


def ridge(X, y, lam=1): K = X @ X.T; return X.T @ np.linalg.solve(K + lam * np.trace(K) / len(y) * np.eye(len(y)), y)


if __name__ == "__main__":
    J = json.load(open(O / "list.json")); wav = lambda j: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(O / j["file"]), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    if sys.argv[3] == "hear": m = model(); R = [hear(m, wav(j)) for j in J]; np.savez(O / "heard.npz", h=np.array([r[0] for r in R]), y=np.array([r[1] for r in R])); print(len(R), "heard"); sys.exit()
    from play_deep import auc
    H = np.load(O / "heard.npz"); a = np.array([j["angry"] for j in J]); v = np.array([j["voice"] for j in J]); s = np.array([j["i"] for j in J]); X = H["h"].astype(float); ix = {(j["voice"], j["i"], j["angry"]): k for k, j in enumerate(J)}; PR = [(ix[n, i, 1], ix[n, i, 0]) for n, i, g in ix if g and (n, i, 0) in ix]; print(len(PR), "pairs")
    x = [wav(j) for j in J]; M = {"length, s": [len(q) / 16000 for q in x], "loudness, dB": [20 * np.log10(np.sqrt((q ** 2).mean()) + 1e-9) for q in x], "arousal": H["y"][:, 0], "dominance": H["y"][:, 1], "valence": H["y"][:, 2]}
    for n in sorted(set(v)):
        for k, z in M.items(): d = np.array([z[p] - z[q] for p, q in PR if v[p] == n]); print(f"  {n:6s} {k:13s} angry minus calm {d.mean():+.3f} +- {d.std() / len(d) ** .5:.3f}   higher in {np.mean(d > 0):.0%} of pairs")
    N = np.array([X[v == n].mean(0) for n in v]); sd = (X - N).std(0) + 1e-6; Z = unit((X - N) / sd); t = 2 * a - 1; same = np.zeros(len(a)); other = np.zeros(len(a))
    for f in range(8): q = s % 8 == f; same[q] = Z[q] @ ridge(Z[~q], t[~q])
    for n in set(v): q = v == n; other[q] = Z[q] @ ridge(Z[~q], t[~q])
    win = lambda r: np.mean([r[p] > r[q] for p, q in PR]); print(f"angrier of the two rightly picked: sentences not learned {win(same):.0%}, voice not learned {win(other):.0%} (chance 50 %)")
    PL = json.load(open(C / "places.json")); U = json.load(open(C / "unclear.json")); y = np.array([p[3] for p in PL]); D = np.load(C / "emo_ready.npz")["h"].astype(float); n = len(y); who = np.array([u["who"] for u in U]); own = [max(U, key=lambda u: (u["act"] == b) * (min(u["t1"], q) - max(u["t0"], p)) - 1e6 * (u["act"] != b))["who"] for b, p, q, _ in PL]
    G = unit(np.array([(D[i] - np.median(D[n:][who == own[i]], 0)) / (D[n:][who == own[i]].std(0) + 1e-6) for i in range(n)])); r = G @ ridge(Z, t); g = np.random.default_rng(0); I, K = np.flatnonzero(y == 1), np.flatnonzero(y == 0); b = [auc(r[i], y[i]) for i in (np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000))]
    print(f"Dulska, {len(I)} angry against {len(K)} others, learned ONLY on Edge: AUC {auc(r, y):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}]")
