"""A long recording -> letter probabilities every 20 ms (MMS_FA), so a whole act can be aligned to its text. On jmpc (venv/cbx): play_emit.py OUT_DIR FILE..."""
import subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torchaudio
O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True); b = torchaudio.pipelines.MMS_FA; m = b.get_model(with_star=False).eval().cuda(); SR = 16000; HOP = 320; N, C = 30 * SR, 2 * SR
for f in sys.argv[2:]:
    t = time.time(); x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32); out = []
    for a in range(0, len(x), N):
        l = min(a, C); y = x[a - l:a + N + C]; y = np.pad(y, (0, max(0, 4000 - len(y))))
        with torch.inference_mode(), torch.autocast("cuda", torch.float16): e = m(torch.from_numpy(y.copy()).cuda()[None])[0][0]
        e = torch.log_softmax(e.float(), -1).cpu().numpy(); k = l // HOP; n = (min(a + N, len(x)) - a) // HOP; e = e[k:k + n]; out.append(np.pad(e, ((0, n - len(e)), (0, 0)), "edge"))
    e = np.concatenate(out).astype(np.float16); np.savez(O / (Path(f).stem + ".npz"), e=e, letters=list(b.get_dict()), hop=HOP / SR); print(Path(f).stem, e.shape, "%.0f s of sound in %.0f s" % (len(x) / SR, time.time() - t), flush=True)
