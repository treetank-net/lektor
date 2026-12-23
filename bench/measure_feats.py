"""Speech-model embeddings for the dub measures (notes/dub-measure.md). One vector per clip and layer: the mean over time.
  xlsr    facebook/wav2vec2-large-xlsr-53, 25 layers (0 = input) x 1024; layer 9 is what AutoPCP uses
  hubert  facebook/hubert-large-ll60k, layer 24 x 1024 (Ward et al. 2024 used layer 24 of "HuBert Large")
Clips are cut to the span louder than -35 dB below the peak frame, mono 16 kHz.
(venv/od) measure_feats.py OUT.npz LIST.txt   LIST = one wav path per line, or "path<TAB>start<TAB>end" (s); resumes."""
import subprocess, sys
from pathlib import Path
import numpy as np
M = Path("~/.cache/lektor-bench/measure").expanduser()


def load(p, a=None, b=None, trim=True):
    cut = ["-ss", str(a), "-t", str(float(b) - float(a))] if a is not None else []
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *cut, "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, check=True)
    x = np.frombuffer(r.stdout, np.float32).copy()
    if trim and len(x) > 800:
        n = len(x) // 160
        db = 10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-12)
        on = np.where(db > db.max() - 35)[0]
        x = x[max(on[0] - 2, 0) * 160:(on[-1] + 3) * 160]
    return x


def shapes():
    """build_xv.shape and warp (that script reads its own command line when imported)."""
    old, sys.argv = sys.argv, ["build_xv.py", "", str(M.parent)]
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from build_xv import shape, warp
    finally:
        sys.argv = old
    return shape, warp


class Embedder:
    def __init__(self, threads=6, hubert=True):
        import torch
        from transformers import HubertModel, Wav2Vec2Model
        torch.set_num_threads(threads)
        self.t = torch
        self.x = Wav2Vec2Model.from_pretrained(M / "models/xlsr53").eval()
        self.h = HubertModel.from_pretrained(M / "models/hubert").eval() if hubert else None
        if not hubert:  # measure_natural.py needs layers up to 9 only
            self.x.encoder.layers = self.x.encoder.layers[:10]

    def __call__(self, x):
        x = np.pad(x, (0, max(0, 4000 - len(x))))
        v = self.t.tensor((x - x.mean()) / (x.std() + 1e-7))[None]
        with self.t.inference_mode():
            a = self.x(v, output_hidden_states=True).hidden_states
            b = self.h(v).last_hidden_state if self.h else self.t.zeros(1, 1, 1)
        return np.stack([k[0].mean(0).numpy() for k in a]).astype(np.float32), b[0].mean(0).numpy().astype(np.float32)


if __name__ == "__main__":
    out, items = Path(sys.argv[1]), [l.rstrip("\n") for l in open(sys.argv[2]) if l.strip()]
    D = dict(np.load(out)) if out.exists() else {}
    todo = [i for i in items if "x|" + i not in D]
    print(len(todo), "of", len(items), flush=True)
    E = Embedder() if todo else None
    for n, i in enumerate(todo):
        D["x|" + i], D["h|" + i] = E(load(*i.split("\t")))
        if n % 20 == 19:
            np.savez(out, **D)
            print(n + 1, flush=True)
    np.savez(out, **D)
