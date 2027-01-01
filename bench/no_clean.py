"""Cleaning switched off: the same files in the same form as repair_sidon.py gives (48 kHz, one channel, float, peak .9), with nothing done to the voice. Usage (venv/od): no_clean.py IN_DIR OUT_DIR"""
import sys
from math import gcd
from pathlib import Path
import soundfile as sf
from scipy.signal import resample_poly

if __name__ == "__main__":
    I, O = map(Path, sys.argv[1:3]); O.mkdir(parents=True, exist_ok=True); n = 0
    for f in sorted(I.glob("*.wav")):
        if (O / f.name).exists() and (O / f.name).stat().st_mtime >= f.stat().st_mtime: continue
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); g = gcd(sr, 48000); x = resample_poly(x, 48000 // g, sr // g); sf.write(O / f.name, .9 * x / (abs(x).max() + 1e-9), 48000, subtype="FLOAT"); n += 1
    print(n, "files passed on without cleaning")
