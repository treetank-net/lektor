"""Hypothesis A: naturalness = how hard a clip is to tell from real speech of the language (notes/dub-measure.md).
(venv/od) measure_natural.py feats | test      -> measure/natural.json + natural-model.npz
Real: nEMO (acted, 9 speakers, one studio) and FLEURS pl dev (read, many microphones). Synthetic: Piper x3 on the SAME 90
nEMO sentences. Test half = sentences never trained on. Features: XLSR layer 9 mean, and layer 3
(the best layer for Polish system ratings in arXiv 2509.04830; added before any score was seen). Three judges:
  knn        minus mean cosine distance to the 5 nearest real clips (no synthetic speech needed)
  clf        logistic regression, clean training clips, real = nEMO only
  clf-aug    the same with nEMO + FLEURS as real, and every training clip of BOTH classes also in one damaged copy (random
             low-pass, noise, MP3), so the channel cannot tell the classes apart
Shortcut controls (what a naturalness measure must NOT react to, and must): see test()."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from measure_feats import M, Embedder, load
B, N = M.parent, M / "natural.npz"
rng = np.random.default_rng(0)


def damage(x, kind, r):
    if kind == "mp3":
        k = str(r.choice([24, 32, 48]))
        p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-", "-b:a", k + "k", "-f", "mp3", "-"],
                           input=x.tobytes(), capture_output=True, check=True).stdout
        return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                            input=p, capture_output=True, check=True).stdout, np.float32).copy()
    if kind == "lowpass":
        from scipy.signal import butter, sosfilt
        return sosfilt(butter(6, r.uniform(2800, 5000), fs=16000, output="sos"), x).astype(np.float32)
    n = r.normal(size=len(x)).astype(np.float32)
    return x + n * np.sqrt((x ** 2).mean()) * 10 ** (-r.uniform(12, 28) / 20)


def items():
    """name -> path; group|sentence|clip"""
    I = {}
    meta = [json.loads(l) for l in open(B / "corpora/nEMO/meta.jsonl")]
    sent = {s: k for k, s in enumerate(open(M / "synth/sent.txt").read().split("\n"))}
    by, held = {}, {p.stem for p in (B / "learn/abs/transplant/human").glob("*.wav")} | set(json.load(open(B / "learn/focus.json")))
    for m in meta:
        if m["file_id"] in held:  # test clips, also the owner's
            continue
        by.setdefault((sent[m["raw_text"]], m["speaker_id"]), []).append(m["file_id"])
    for (s, sp), f in sorted(by.items()):
        if rng.random() < 0.27:
            f = rng.choice(f)
            I[f"nemo|{s}|{f}"] = B / f"corpora/nEMO/wav/{f}.wav"
    for v in ("gosia", "darkman", "mc_speech"):
        for s in range(90):
            if rng.random() < 0.3:
                continue
            I[f"piper|{s}|{v}"] = M / f"synth/piper-{v}/{s:03d}.wav"
    for k, d in enumerate(("pocket-WR0", "pocket-EB0")):
        for s in range(45):
            I[f"pocket|{45 * k + s}|{d}"] = M / f"synth/{d}/{s:03d}.wav"
    for k, p in enumerate(sorted((M / "fleurs/wav").rglob("*.wav"))[:110]):
        I[f"fleurs|{1000 + k}|{p.stem}"] = p
    T = B / "learn/abs/transplant"
    for v in ("human", "edge", "c_self", "pitch", "p_flat", "cur", "vc"):
        for p in sorted((T / v).glob("*.wav")):
            I[f"{v}|{2000}|{p.stem}"] = p
    return {k: p for k, p in I.items() if p.exists()}


def feats():
    I, D, E = items(), dict(np.load(N)) if N.exists() else {}, Embedder(hubert=False)
    for n, (k, p) in enumerate(I.items()):
        g, s, _ = k.split("|")
        x, new = None, False
        kinds = ("clean",) if g not in ("nemo", "piper", "fleurs") else ("clean", "mp3", "lowpass", "noise") if g == "nemo" and int(s) % 3 == 0 else (
            "clean", ("mp3", "lowpass", "noise")[n % 3])
        for kind in kinds:
            if f"{kind}|{k}" in D:
                continue
            x = (load(p)[16000:80000] if g == "fleurs" else load(p)) if x is None else x  # FLEURS lines are long: 4 s of each
            r = np.random.default_rng(n * 7 + len(kind))
            new = True
            D[f"{kind}|{k}"] = E(x if kind == "clean" else damage(x, kind, r))[0][[3, 9]]
        if new and n % 40 == 39:
            np.savez(N, **D)
            print(n + 1, "of", len(I), flush=True)
    np.savez(N, **D)


class Judge:
    """knn + classifier on layer 9. pool/real/synth: arrays of vectors."""
    def __init__(self, pool, real=None, synth=None):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = pool.mean(0), pool.std(0) + 1e-6
        self.pool = self.n((pool - self.mu) / self.sd)
        if real is not None:
            X = np.r_[real, synth]
            self.m2, self.s2 = X.mean(0), X.std(0) + 1e-6
            self.c = LogisticRegression(C=0.003, class_weight="balanced", max_iter=3000).fit((X - self.m2) / self.s2, np.r_[np.ones(len(real)), np.zeros(len(synth))])

    n = staticmethod(lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))

    def knn(self, X, k=5):
        s = self.n((np.atleast_2d(X) - self.mu) / self.sd) @ self.pool.T
        return np.sort(s, 1)[:, -k:].mean(1) - 1

    def clf(self, X):
        return self.c.decision_function((np.atleast_2d(X) - self.m2) / self.s2)


def judges(layer=1):
    D = dict(np.load(N))
    tr = lambda k: int(k.split("|")[2]) % 3 or k.split("|")[1] == "fleurs" and int(k.split("|")[2]) % 2
    get = lambda g, kinds, train: np.stack([v[layer] for k, v in D.items() if k.split("|")[1] == g and k.split("|")[0] in kinds and bool(tr(k)) == train])
    al, cl = ("clean", "mp3", "lowpass", "noise"), ("clean",)
    J = {"clf": Judge(get("nemo", cl, True), get("nemo", cl, True), get("piper", cl, True)),
         "clf-aug": Judge(np.r_[get("nemo", cl, True), get("fleurs", cl, True)], np.r_[get("nemo", al, True), get("fleurs", al, True)], get("piper", al, True))}
    return D, J, get


def auc(a, b):
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])), 3)


def test():
    for layer, name in ((1, 9), (0, 3)):
        print('### XLSR layer', name)
        one(layer, name)


def one(layer, name):
    D, J, get = judges(layer)
    S = {"knn nEMO": J["clf"].knn, "knn nEMO+FLEURS": J["clf-aug"].knn, "clf": J["clf"].clf, "clf-aug": J["clf-aug"].clf}
    cl = ("clean",)
    G = lambda g, train=False, kinds=cl: get(g, kinds, train)
    X = {g: np.stack([v[layer] for k, v in sorted(D.items()) if k.startswith(f"clean|{g}|")]) for g in ("pocket", "human", "edge", "c_self", "pitch", "p_flat", "cur", "vc")}
    nm = {g: [k.split("|")[3] for k in sorted(D) if k.startswith(f"clean|{g}|")] for g in ("human", "edge", "c_self", "pitch", "p_flat", "cur", "vc")}
    R = {}
    for s, f in S.items():
        r = R[s] = {}
        r["AUC real nEMO > Piper (seen synthesiser, new sentences)"] = auc(f(G("nemo")), f(G("piper")))
        r["AUC real nEMO > Pocket (unseen, clones a nEMO voice and room)"] = auc(f(G("nemo")), f(X["pocket"]))
        r["AUC human > Edge (unseen, same sentences)"] = auc(f(X["human"]), f(X["edge"]))
        r["AUC real FLEURS > Piper (other microphones, read)"] = auc(f(G("fleurs")), f(G("piper")))
        r["AUC real FLEURS > Pocket"] = auc(f(G("fleurs")), f(X["pocket"]))
        for d in ("mp3", "lowpass", "noise"):
            r[f"AUC damaged real nEMO ({d}) > clean Piper"] = auc(f(G("nemo", kinds=(d,))), f(G("piper")))
        for a, b in (("human", "edge"), ("edge", "c_self"), ("c_self", "p_flat"), ("pitch", "p_flat"), ("edge", "vc"), ("human", "vc")):
            c = [n for n in nm[a] if n in nm[b]]
            A, Z = (dict(zip(nm[g], f(X[g]))) for g in (a, b))
            r[f"pairs {a} > {b}"] = f"{sum(A[n] > Z[n] for n in c)}/{len(c)}"
    json.dump(R, open(M / f"natural-{name}.json", "w"), indent=1)
    keys = list(next(iter(R.values())))
    print(" " * 66 + " | ".join(R))
    for k in keys:
        print(f"{k:66s}" + " | ".join(str(R[s][k]).rjust(len(s)) for s in R))
    print({g: len(v) for g, v in X.items()}, {g: (len(G(g, True)), len(G(g))) for g in ("nemo", "piper", "fleurs")})


if __name__ == "__main__":
    globals()[sys.argv[1]]()
