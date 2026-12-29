"""A ready emotion model, learned on English talk (audeering wav2vec2, MSP-Podcast: arousal, dominance, valence, about 0 to 1), on the places the owner judged in Dulska. Usage: x BENCH places (laptop) | hear (jmpc, card) | nothing else = score (laptop)
Shows whether it puts the angry places apart from the rest; nothing here was fitted to the owner's judgements. As a check of the instrument: the same on nEMO, anger against neutral, if the corpus is on disk."""
import json, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from transformers import Wav2Vec2Config
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel
N = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


class Head(nn.Module):
    def __init__(s, c): super().__init__(); s.dense = nn.Linear(c.hidden_size, c.hidden_size); s.out_proj = nn.Linear(c.hidden_size, c.num_labels)
    def forward(s, x): return s.out_proj(torch.tanh(s.dense(x)))


class Emo(Wav2Vec2PreTrainedModel):
    def __init__(s, c): super().__init__(c); s.wav2vec2 = Wav2Vec2Model(c); s.classifier = Head(c); s.post_init()
    def forward(s, x): h = s.wav2vec2(x)[0].mean(1); return h, s.classifier(h)


C = Path(sys.argv[2]).expanduser() / "corpora/play"; DEV = "cuda" if torch.cuda.is_available() else "cpu"
def model(): torch.set_num_threads(3); return Emo.from_pretrained(N, config=Wav2Vec2Config.from_pretrained(N)).eval().to(DEV)
@torch.inference_mode()
def hear(m, x): x = (x - x.mean()) / (x.std() + 1e-7); h, y = m(torch.tensor(x, dtype=torch.float32, device=DEV)[None]); return h[0].cpu().numpy(), y[0].cpu().numpy()


if __name__ == "__main__":
    if sys.argv[3] == "hear":  # on the machine with the card; places.json comes from "places"
        from play_embed import SR, load
        m = model(); W = [load(a) for a in range(3)]; Q = [q[:3] for q in json.load(open(C / "places.json"))] + [[u["act"], u["t0"], u["t1"]] for u in json.load(open(C / "unclear.json"))]
        R = [hear(m, W[int(a)][max(0, int((p - .05) * SR)):int((q + .1) * SR)][:12 * SR]) for a, p, q in Q]; np.savez(C / "emo_ready.npz", h=np.array([r[0] for r in R]), y=np.array([r[1] for r in R])); print(len(R), "pieces heard on", DEV); sys.exit()
    from play_deep import auc, places
    if sys.argv[3] == "places": A, O = places(); json.dump([[*map(float, p), 1] for p in A] + [[*map(float, p), 0] for p in O], open(C / "places.json", "w")); sys.exit()
    from play_deep import loo
    PL = json.load(open(C / "places.json")); U = json.load(open(C / "unclear.json")); y = np.array([p[3] for p in PL]); Z = np.load(C / "emo_ready.npz"); n = len(y); who = np.array([u["who"] for u in U]); g = np.random.default_rng(0); I, J = np.flatnonzero(y == 1), np.flatnonzero(y == 0); print(len(I), "angry,", len(J), "others; every number against the usual of the same character")
    own = [max(U, key=lambda u: (u["act"] == a) * (min(u["t1"], q) - max(u["t0"], p)) - 1e6 * (u["act"] != a))["who"] for a, p, q, _ in PL]
    def rel(v): return np.array([(v[i] - np.median(v[n:][who == own[i]], 0)) / (v[n:][who == own[i]].std(0) + 1e-6) for i in range(n)])
    def show(name, s): b = [auc(s[i], y[i]) for i in (np.r_[g.choice(I, len(I)), g.choice(J, len(J))] for _ in range(1000))]; print(f"{name:34s} angry {s[I].mean():+.2f}  others {s[J].mean():+.2f}  AUC {auc(s, y):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}]")
    R = rel(Z["y"]); [show(k, R[:, i]) for i, k in enumerate(("arousal", "dominance", "valence"))]; show("arousal minus valence", R[:, 0] - R[:, 2])
    dur = np.array([q - p for _, p, q, _ in PL]); show("(length of the place alone)", dur)
    X = rel(Z["h"]); X /= np.linalg.norm(X, axis=1, keepdims=True); near = np.array([[a[0] == b[0] and a[1] - 60 < b[2] and b[1] - 60 < a[2] for b in PL] for a in PL]); show("its inside, learned on the owner's", loo(X, y, near, 1))
    N = [auc(loo(X, z, near, 1), z) for z in (g.permutation(y) for _ in range(300))]; print(f"   labels shuffled: mean {np.mean(N):.2f}, best 5 % above {np.percentile(N, 95):.2f}, p {np.mean(np.array(N) >= auc(loo(X, y, near, 1), y)):.3f}")
