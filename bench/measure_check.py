"""Do automatic melody measures predict the owner's blind ratings? (venv/od) measure_check.py BENCH_DIR
Reads learn/owner/ratings-*.txt (condition clip rating) and pairs-*.txt (clip versionA versionB choice)."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path("~/.cache/lektor-bench").expanduser()
NAMES = ["critic", "range", "step", "UTMOS-free end"]


def measure(job):
    """(key, path, text) -> measures of one clip, cached by path + mtime."""
    key, p, text = job
    import parselmouth, torch
    torch.set_num_threads(2)
    import abs_loop as AL, melody_critic as MC, teach_retrieve as TR
    c = B / "learn/owner/cache"
    c.mkdir(exist_ok=True)
    f = c / (str(p).replace("/", "_")[-120:] + f"-{int(p.stat().st_mtime)}.json")
    if f.exists():
        a = json.loads(f.read_text())
    else:
        s = parselmouth.Sound(str(p))
        s = s.convert_to_mono() if s.n_channels > 1 else s
        a = AL.analyse(s, text)["syl"]
        a = [{k: x[k] for k in ("syl", "t0", "t1", "st", "st0", "st1", "voiced")} for x in a]
        f.write_text(json.dumps(a))
    sy = TR.syllabify(text)
    a = [x for x in a if any(ch in AL.LANG["vowels"] for ch in x["syl"])]
    if len(a) != len(sy):
        return key, None
    P = MC.arr(a)
    if P is None:
        return key, None
    v = P[:, :2].ravel()
    return key, {"critic": MC.score(MC.load(B / "learn/critic"), P, MC.text_feats(sy)),
                 "range": float(np.percentile(v, 95) - np.percentile(v, 5)),
                 "step": float(np.mean(np.abs(np.diff(P[:, :2].mean(1))))),
                 "end": float(P[-1, 1] - P[max(-3, -len(P)), 0])}


def rank(x):
    x = np.array(x, dtype=float)
    return np.array([((x < a).sum() + (x <= a).sum() - 1) / 2 for a in x])


def spear(a, b):
    a, b = rank(a), rank(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")


if __name__ == "__main__":
    meta = {d["file_id"]: d["normalized_text"] for d in map(json.loads, open(B / "corpora/nEMO/meta.jsonl"))}
    T, K = B / "learn/abs/transplant", B / "out/film/word-prosody-corpus"
    R = [l.split() for f in sorted((B / "learn/owner").glob("ratings-20261223.txt")) for l in open(f)]
    Q = [l.split() for l in open(B / "learn/owner/pairs-20261223.txt")]
    jobs = {}
    for g, i, _ in R:
        p = T / g / f"{i}.wav" if "__" not in g else B / f"learn/cross/vc-out/{g.split('__')[0]}-{i}__{g.split('__')[1]}.wav"
        jobs[(g, i)] = (p, meta[i] if i in meta else " ".join(w[0] for w in json.load(open(K / f"{i}-edge.json"))).lower())
    for i, a, b, _ in Q:
        for v in (a, b):
            jobs[(v, i)] = (T / v / f"{i}.wav", meta[i])
    os.environ["OMP_NUM_THREADS"] = "2"
    with ProcessPoolExecutor(3) as ex:
        M = dict(ex.map(measure, [(k, *v) for k, v in jobs.items()], chunksize=6))
    print("no measure:", [k for k, v in M.items() if v is None])
    ms = ["critic", "range", "step", "end"]
    groups = {"all": lambda g: True, "film": lambda g: g.startswith("film"), "corp": lambda g: g.startswith("corp"),
              "all VC": lambda g: "__" in g}
    for n, t in groups.items():
        x = [(M[(g, i)], int(r)) for g, i, r in R if t(g) and M[(g, i)]]
        print(f"spearman with rating, {n:7} n={len(x)}", {m: round(spear([a[m] for a, _ in x], [r for _, r in x]), 2) for m in ms})
    for m in ms:
        ok = [(M[(a, i)][m] > M[(b, i)][m]) == (c == "a") for i, a, b, c in Q if c != "=" and M[(a, i)] and M[(b, i)]]
        print("pairs", m, sum(ok), "of", len(ok))
    for g in ("human", "edge", "corp__clean", "corp__film", "film__clean", "film__film"):
        x = [(M[(h, i)], r) for h, i, r in R if h == g and M[(h, i)]]
        print(f"{g:12}", {m: round(float(np.mean([a[m] for a, _ in x])), 2) for m in ms}, "rating", np.mean([int(r) for _, r in x]).round(2))
