"""Melody critic: does this pitch + length pattern look like a human saying THIS sentence? No audio, no voice timbre.
Trained on the nEMO bank: real patterns vs fakes built from real ones, so the critic cannot win on smoothness alone:
  swap   another utterance's pattern (nearest syllable count) laid over this sentence
  flat   the real one with its movement scaled 0.25-0.6        wild   scaled 1.6-2.5
  mean   the per-syllable mean of 5 patterns of similar length (what our corpus blend does)
Every fake keeps the target's text features; swap/mean are resampled in syllables, so REAL patterns get the same
resampling half of the time (n -> m -> n syllables) to hide the operation itself.
(venv/od) melody_critic.py train OUT_DIR   -> critic.pt + held-out speaker AUC per fake type"""
import json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import teach_retrieve as TR  # noqa: E402

TYPES = ["swap", "flat", "wild", "mean"]


def arr(syl, med=None):
    """syllables with st0/st1 (None = unvoiced), t0/t1 -> P [n, 3] = st0, st1, log length/median, V voiced"""
    n = len(syl)
    p = np.array([[np.nan if s.get(k) is None else float(s[k]) for k in ("st0", "st1")] for s in syl])
    v = np.isfinite(p[:, 0])
    if v.sum() < 3:
        return None
    x = np.arange(n)
    for j in (0, 1):
        p[:, j] = np.interp(x, x[v], p[v, j])
    p -= np.median(p[v].mean(1))
    d = np.array([max(s["t1"] - s["t0"], 0.02) for s in syl])
    return np.c_[np.clip(p, -15, 15), np.log(d / np.median(d))]


def text_feats(sy):
    n = len(sy)
    return np.array([[s["stressed"], s["from_end"] == 0, s["clause_end"], s["letters"] / 3, i / max(n - 1, 1),
                      min(n - 1 - i, 5) / 5] for i, s in enumerate(sy)], dtype=float)


def resamp(p, m):
    n = len(p)
    return np.c_[[np.interp(np.linspace(0, n - 1, m), np.arange(n), p[:, j]) for j in range(p.shape[1])]].T


class Net(torch.nn.Module):
    def __init__(s, d=9, h=48):
        super().__init__()
        s.g = torch.nn.GRU(d, h, bidirectional=True, batch_first=True)
        s.o = torch.nn.Sequential(torch.nn.Linear(4 * h, 48), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(48, 1))

    def forward(s, x, m):
        y, _ = s.g(x)
        k = m[..., None]
        return s.o(torch.cat([(y * k).sum(1) / k.sum(1), (y - 99 * (1 - k)).max(1)[0]], 1))[:, 0]


def feat(p, t):
    return np.c_[p[:, 0] / 5, p[:, 1] / 5, p[:, 2], t].astype(np.float32)


def score(models, p, t):
    x = torch.from_numpy(feat(p, t))[None]
    with torch.no_grad():
        return float(np.mean([m(x, torch.ones(1, len(p))).item() for m in models]))


def auc(a, b):
    a, b = np.array(a), np.array(b)
    return float(((a[:, None] > b).mean() + (a[:, None] >= b).mean()) / 2)


def main():
    out = Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    D = []
    for u in TR.load_bank():
        p = arr(u["syl"])
        if p is not None and 4 <= len(p) <= 40:
            D.append((u["speaker_id"], u["text"], p, text_feats(u["syl"])))
    spk = sorted({d[0] for d in D})
    print(len(D), "utterances", spk, flush=True)
    rnd = random.Random(0)

    def fakes(pool_by, d, kind):
        p, n = d[2], len(d[2])
        if kind == "real":
            return resamp(resamp(p, max(4, n + rnd.choice([-2, -1, 1, 2]))), n) if rnd.random() < 0.5 else p
        if kind in ("flat", "wild"):
            q = p.copy()
            q[:, :2] *= rnd.uniform(0.25, 0.6) if kind == "flat" else rnd.uniform(1.6, 2.5)
            return q
        c = [x for m in (n, n - 1, n + 1, n - 2, n + 2) for x in pool_by.get(m, []) if x[1] != d[1]]
        k = rnd.sample(c, min(5 if kind == "mean" else 1, len(c)))
        return np.mean([resamp(x[2], n) for x in k], 0) if k else None

    def batch(L):
        n = max(len(x) for x in L)
        X, M = torch.zeros(len(L), n, 9), torch.zeros(len(L), n)
        for i, x in enumerate(L):
            X[i, :len(x)], M[i, :len(x)] = torch.from_numpy(x), 1
        return X, M
    models = []
    for held in ([spk[0], spk[1]], [spk[-1], spk[-2]]):  # two folds: two speakers out AND a fifth of the sentences out
        te = [d for d in D if d[0] in held]
        tx = sorted({d[1] for d in D})
        tx = set(random.Random(3 + len(models)).sample(tx, len(tx) // 5))
        te = [d for d in te if d[1] in tx]
        tr = [d for d in D if d[0] not in held and d[1] not in tx]
        by, byt = {}, {}
        for L, S in ((tr, by), (te, byt)):
            for d in L:
                S.setdefault(len(d[2]), []).append(d)
        torch.manual_seed(1)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
        for ep in range(9):
            net.train()
            rnd.shuffle(tr)
            tot = 0
            for i in range(0, len(tr), 48):
                X, Y = [], []
                for d in tr[i:i + 48]:
                    for kind, y in (("real", 1.0), (rnd.choice(["swap", "swap", "flat", "wild", "mean"]), 0.0)):
                        q = fakes(by, d, kind)
                        if q is not None:
                            X.append(feat(q, d[3])); Y.append(y)
                x, m = batch(X)
                l = torch.nn.functional.binary_cross_entropy_with_logits(net(x, m), torch.tensor(Y))
                opt.zero_grad(); l.backward(); opt.step()
                tot += l.item()
        net.eval()
        real = [score([net], d[2], d[3]) for d in te]
        res = {}
        for k in TYPES:
            f = [(fakes(byt, d, k), d) for d in te]
            res[k] = round(auc(real, [score([net], q, d[3]) for q, d in f if q is not None]), 2)
        print("held out", held, len(te), "loss", round(tot / (len(tr) / 48), 3), "AUC real > fake", res, flush=True)
        models.append(net)
    torch.save([m.state_dict() for m in models], out / "critic.pt")


def load(out):
    ms = []
    for sd in torch.load(Path(out).expanduser() / "critic.pt"):
        m = Net(); m.load_state_dict(sd); m.eval(); ms.append(m)
    return ms


if __name__ == "__main__":
    main()
