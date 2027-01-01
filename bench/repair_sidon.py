"""Sidon v0.1 (MIT): makes the whole voice anew at 48 kHz from what it understood of the sound. Steps as in the authors' demo. Usage: (venv/od) BENCH IN_DIR OUT_DIR [cuda]"""
import sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio.functional as aF, transformers

if __name__ == "__main__":
    B, I, O = map(Path, sys.argv[1:4]); torch.set_num_threads(4); V = "cuda" if len(sys.argv) > 4 and sys.argv[4] == "cuda" and torch.cuda.is_available() else "cpu"; M = B / "models/sidon"; O.mkdir(parents=True, exist_ok=True); pre = transformers.SeamlessM4TFeatureExtractor.from_pretrained(str(M)); fe, dec = (torch.jit.load(str(M / f"{k}_{V}.pt"), map_location=V).eval() for k in ("feature_extractor", "decoder"))
    for f in [f for f in sorted(I.glob("*.wav")) if not (O / f.name).exists() or (O / f.name).stat().st_mtime < f.stat().st_mtime]:
        x, sr = sf.read(f, dtype="float32"); n = round(len(x) * 48000 / sr); t = time.time(); x = torch.from_numpy(.9 * x / abs(x).max())[None]; w = torch.nn.functional.pad(aF.resample(aF.highpass_biquad(x, sr, 50), sr, 16000), (0, 24000))
        with torch.inference_mode(): i = pre(torch.nn.functional.pad(w[0], (160, 160)).numpy(), sampling_rate=16000, return_tensors="pt"); y = dec(fe(i["input_features"].to(V))["last_hidden_state"].transpose(1, 2)).float().cpu().view(-1)[:n]
        sf.write(O / f.name, y.numpy(), 48000, subtype="FLOAT"); print(f.name, "%.1f s of sound in %.1f s" % (n / 48000, time.time() - t), flush=True)
