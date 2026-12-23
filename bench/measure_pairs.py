"""Hypothesis B: does a measure rank the true dub of a line above another line of the same actor? (notes/dub-measure.md)
(venv/od) measure_pairs.py seg | feats | test     -> measure/pairs.json
Pairs (no ratings anywhere):
  DRAL (CC0): spontaneous dialogue, the same person says it again in the other language: en-es, en-bn, en-ja, en-fr
  open animations (CC-BY-SA), human voice actors in both languages, same picture timing: en-ru (Morevna 3 and 4, Pepper&Carrot 6);
    speech cleaned with Demucs because both versions share music; a segment = speech in both versions, overlap >= 60 %
Negatives: other lines of the same speaker (ECAPA cosine of the first-language clips >= TH within the film/conversation) whose
translated clip is within +-30 % of the true one's length, so neither voice nor length gives the answer away.
AUC = how often the true dub beats a negative (0.5 = chance, higher = better), averaged over lines; 95 % interval by
bootstrap over films/conversations (over lines for the films). Learned head: trained ONLY on en-es, tested on the other pairs."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from measure_feats import M, load, shapes
B, TH = M.parent, 0.45
FR = M / "dral/DRAL16kHz"
FILMS = {"ep3": ("ep3-en.mp4", "ep3-ru.mp4"), "ep4": ("ep4-en.mp4", "ep4-ru.ogv"), "pc6": ("pc6-en.mp4", "pc6-ru.mp4")}
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def seg():
    """Voice activity on both mixtures, spans where both versions speak, then Demucs only on those (laptop: 1.5 s per s)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    import soundfile as sf
    out = json.load(open(M / "dubs/pairs.json")) if (M / "dubs/pairs.json").exists() else {}
    for f, vs in FILMS.items():
        if f in out:
            continue
        T = []
        for v in vs:
            w = M / f"dubs/{Path(v).stem}.wav"
            if not w.exists():
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(M / "dubs" / v), "-vn", "-ac", "2", "-ar", "44100", str(w)], check=True)
            x = load(w, trim=False)
            T.append((w, [(t["start"] / 16000, t["end"] / 16000) for t in get_speech_timestamps(x, VadOptions(min_silence_duration_ms=250, speech_pad_ms=60, min_speech_duration_ms=300))], len(x)))
        n = max(t[2] for t in T) // 160 + 1
        a, b = np.zeros(n), np.zeros(n)
        for z, t in zip((a, b), T):
            for s, e in t[1]:
                z[int(s * 100):int(e * 100)] = 1
        lag = max(range(-1500, 1501, 5), key=lambda k: float((a[max(0, k):n + min(0, k)] * b[max(0, -k):n - max(0, k)]).sum())) / 100
        P = [(s, e, q, r) for s, e in T[0][1] for q, r in T[1][1] if e - s >= 0.6 and r - q >= 0.6
             and (min(e, r + lag) - max(s, q + lag)) / (max(e, r + lag) - min(s, q + lag)) >= 0.6]
        print(f, "segments", [len(t[1]) for t in T], "lag s", lag, "pairs", len(P), flush=True)
        R = []
        for side, (w, _, _) in enumerate(T):
            y, sr = sf.read(w)
            pos, parts, spans = 0, [], []
            for p in P:
                s, e = p[2 * side], p[2 * side + 1]
                c = y[max(int((s - 0.3) * sr), 0):int((e + 0.3) * sr)]
                parts.append(c)
                spans.append((pos / sr + 0.3, pos / sr + 0.3 + e - s))
                pos += len(c)
            voc, x = M / f"dubs/{Path(w).stem}-voice.wav", np.concatenate(parts)
            done = []
            for k in range(0, len(x), 60 * sr):  # one minute at a time, so a stopped run goes on where it was
                j = M / f"dubs/{Path(w).stem}-speech{k // sr}.wav"
                o = M / f"dubs/htdemucs/{j.stem}/vocals.wav"
                if not o.exists():
                    sf.write(j, x[k:k + 60 * sr], sr)
                    subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "--overlap", "0.1", "-j", "1", "-o",
                                    str(M / "dubs"), str(j)], check=True, stderr=subprocess.DEVNULL)
                done.append(sf.read(o)[0])
            sf.write(voc, np.concatenate(done), sr)
            R.append((str(voc), spans))
            print("  speech", round(pos / sr), "s", flush=True)
        out[f] = [[R[0][0], *s, R[1][0], *q] for s, q in zip(R[0][1], R[1][1])]
        json.dump(out, open(M / "dubs/pairs.json", "w"))


def pairs():
    """-> list of {set, group, a, b}: a = first-language clip key, b = translated clip key (keys as in measure_feats lists)."""
    P = []
    for L in ("ES", "BN", "JA", "FR"):
        for p in sorted((FR / "fragments-long").glob(f"{L}_*.wav")):
            q = p.with_name("EN" + p.name[2:])
            if q.exists():
                P.append({"set": "en-" + L.lower(), "group": p.name[3:6], "a": str(q), "b": str(p)})
    if (M / "dubs/pairs.json").exists():
        for f, v in json.load(open(M / "dubs/pairs.json")).items():
            P += [{"set": "en-ru", "group": f, "a": f"{a}\t{s:.2f}\t{e:.2f}", "b": f"{b}\t{s2:.2f}\t{e2:.2f}"} for a, s, e, b, s2, e2 in v]
    r = np.random.default_rng(1)
    es = sorted({p["group"] for p in P if p["set"] == "en-es"})
    keep = set(sorted(r.permutation(es)[:24])[:14])  # laptop: 24 drawn, cut to the first 14 for time before any result was seen
    return [p for p in P if p["set"] != "en-es" or p["group"] in keep]


def feats():
    P = pairs()
    (M / "pairs.txt").write_text("\n".join(k for p in sorted(P, key=lambda p: p["set"] == "en-es") for k in (p["a"], p["b"])))  # unseen pairs first
    subprocess.run([sys.executable, str(Path(__file__).parent / "measure_feats.py"), str(M / "pairs.npz"), str(M / "pairs.txt")], check=True)
    extra()


def extra():
    """Speaker vectors, lengths, pitch shapes."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    shape, _ = shapes()
    import parselmouth
    torch.set_num_threads(6)
    enc, X = EncoderClassifier.from_hparams(str(B / "models/ecapa"), savedir=str(M / "ecapa-link")), {}
    part = M / "pairs-extra.part.npz"  # resumes
    X = dict(np.load(part)) if part.exists() else {}
    for k in [k for p in pairs() for k in (p["a"], p["b"])]:
        if "d|" + k in X:
            continue
        if len(X) % 300 > 296:
            np.savez(part, **X)
        x = load(*k.split("\t"))
        X["s|" + k], X["d|" + k] = enc.encode_batch(torch.tensor(np.pad(x, (0, max(0, 8000 - len(x)))))[None])[0, 0].numpy(), np.array(len(x) / 16000)
        try:
            X["p|" + k] = shape(parselmouth.Sound(x.astype(float), 16000).resample(24000))
        except Exception:
            pass
    np.savez(part, **X)
    part.rename(M / "pairs-extra.npz")


def test():
    import torch
    _, warp = shapes()
    from measure_owner import pcp
    D, X, P, comp = dict(np.load(M / "pairs.npz")), dict(np.load(M / "pairs-extra.npz")), pairs(), pcp()
    P = [p for p in P if min(X["d|" + p["a"]], X["d|" + p["b"]]) > 0.5]
    for p in P:
        for s in "ab":
            p[s + "x"], p[s + "h"], p[s + "s"], p[s + "d"], p[s + "p"] = D["x|" + p[s]][9], D["h|" + p[s]], X["s|" + p[s]], float(X["d|" + p[s]]), X.get("p|" + p[s])
    G = {}
    for p in P:
        G.setdefault((p["set"], p["group"]), []).append(p)
    un = lambda v: v / np.linalg.norm(v)
    for g in G.values():
        for p in g:
            p["same"] = [q for q in g if cos(p["as"], q["as"]) >= TH]
        for p in g:
            near = [q for q in p["same"] if q is not p and abs(np.log(q["bd"] / p["bd"])) < 0.3]
            p["neg"] = near
            for s in "ab":
                for e in "xh":  # minus the speaker's own mean in that language: takes out voice and channel
                    p[s + e + "c"] = p[s + e] - np.mean([q[s + e] for q in p["same"]], 0)
    rng = np.random.default_rng(0)
    es = sorted({k[1] for k in G if k[0] == "en-es"})
    hold = set(rng.permutation(es)[:len(es) // 3])

    def head(e, dim=48, steps=400):
        """Linear projection of speaker-centred vectors, contrastive, trained on en-es conversations outside hold."""
        tr = [p for k, g in G.items() if k[0] == "en-es" and k[1] not in hold for p in g if len(p["same"]) > 4]
        A, Z = (np.stack([un(p[s + e + "c"]) for p in tr]) for s in "ab")
        U = np.linalg.svd(np.r_[A, Z] - np.r_[A, Z].mean(0), full_matrices=False)[2][:128]
        A, Z = (torch.tensor(v @ U.T, dtype=torch.float32) for v in (A, Z))
        grp = torch.tensor([hash(id(p["same"][0])) % (2 ** 31) for p in tr])
        torch.manual_seed(0)
        W = torch.nn.Parameter(torch.randn(128, dim) * 0.1 + torch.eye(128, dim))
        opt = torch.optim.AdamW([W], lr=3e-3, weight_decay=0.05)
        for _ in range(steps):
            a, z = (torch.nn.functional.normalize(v @ W, dim=1) for v in (A, Z))
            S = (a @ z.T) / 0.1
            S = S.masked_fill(grp[:, None] != grp[None], -1e4)  # negatives: the same speaker only
            y = torch.arange(len(S))
            loss = (torch.nn.functional.cross_entropy(S, y) + torch.nn.functional.cross_entropy(S.T, y)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
        V = (U.T @ W.detach().numpy())
        np.save(M / f"head-{e}.npy", V)
        return lambda p, q: cos(un(p["a" + e + "c"]) @ V, un(q["b" + e + "c"]) @ V)
    F = {"autopcp": lambda p, q: float(comp(p["ax"], q["bx"])[0]),
         "xlsr9 cosine": lambda p, q: cos(p["ax"], q["bx"]), "hubert24 cosine": lambda p, q: cos(p["ah"], q["bh"]),
         "xlsr9 centred": lambda p, q: cos(p["axc"], q["bxc"]), "hubert24 centred": lambda p, q: cos(p["ahc"], q["bhc"]),
         "pitch shape (ours)": lambda p, q: -float(warp(p["ap"], q["bp"])) if p["ap"] is not None and q["bp"] is not None else np.nan,
         "length only": lambda p, q: -abs(np.log(p["ad"] / q["bd"])),
         "head xlsr9 (en-es)": head("x"), "head hubert24 (en-es)": head("h")}
    F["mean of both heads"] = lambda p, q, a=F["head xlsr9 (en-es)"], b=F["head hubert24 (en-es)"]: a(p, q) + b(p, q)
    R = {}
    for s in ("en-es", "en-bn", "en-ja", "en-fr", "en-ru"):
        T = [p for k, g in G.items() if k[0] == s and (s != "en-es" or k[1] in hold) for p in g if p["neg"]]
        if not T:
            continue
        row = {"lines": len(T), "groups": len({p["group"] for p in T}), "negatives per line": round(float(np.mean([len(p["neg"]) for p in T])), 1)}
        for n, f in F.items():
            v = []
            for p in T:
                t, o = f(p, p), np.array([f(p, q) for q in p["neg"]])
                v.append(np.nanmean((t > o) + 0.5 * (t == o)) if np.isfinite(t) and np.isfinite(o).any() else np.nan)
            v, u = np.array(v), [p["group"] for p in T]
            gs = sorted(set(u))
            bs = []
            for _ in range(1000):
                ix = np.concatenate([[j for j, w in enumerate(u) if w == c] for c in rng.choice(gs, len(gs))]).astype(int) if len(gs) > 5 else rng.integers(0, len(v), len(v))
                bs.append(np.nanmean(v[ix]))
            row[n] = [round(float(np.nanmean(v)), 3), *[round(float(c), 2) for c in np.percentile(bs, [2.5, 97.5])]]
        R[s] = row
    json.dump(R, open(M / "pairs.json", "w"), indent=1)
    for n in next(iter(R.values())):
        print(f"{n:24s}" + " | ".join(str(r[n]).ljust(20) for r in R.values()))
    print(" " * 24 + " | ".join(s.ljust(20) for s in R))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
