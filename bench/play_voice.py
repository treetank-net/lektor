"""Octave check and voice quality every 10 ms of a long recording. Usage: play_voice.py PITCH_DIR FILE... -> NAME.voice.npz
odd  = how much weaker the odd harmonics of the measured pitch f are than the even ones, dB; clearly positive = the true pitch is 2f (tracker one octave too low)
tilt = level 0-1 kHz minus 1-4 kHz, dB (higher = softer, less pressed voice); hiss = level 4-7.5 kHz minus 0-4 kHz, dB (higher = more breath or a hissing consonant); hnr = harmonics to noise, dB (lower = more breath or a rough voice)"""
import subprocess, sys
from pathlib import Path
import numpy as np, parselmouth
O, SR, N = Path(sys.argv[1]), 16000, 1024
for f in sys.argv[2:]:
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float)
    hz = np.load(O / (Path(f).stem + ".pitch.npz"))["hz"]; n = len(hz); y = np.pad(x, (N // 2 - 80, N)); w = np.hanning(N); fr = np.fft.rfftfreq(4 * N, 1 / SR); df = fr[1]; odd, tilt, hiss, hnr = (np.zeros(n, np.float32) for _ in range(4))
    for a in range(0, n, 2000):
        i = np.arange(a, min(n, a + 2000)); A = np.abs(np.fft.rfft(y[i[:, None] * 160 + np.arange(N)] * w, 4 * N)); p = A ** 2; band = lambda lo, hi: 10 * np.log10(p[:, (fr >= lo) & (fr < hi)].sum(1) + 1e-9)
        tilt[i] = band(60, 1000) - band(1000, 4000); hiss[i] = band(4000, 7500) - band(60, 4000)
        for k in np.flatnonzero(hz[i] > 0):
            q = 20 * np.log10([A[k, max(0, int(m * hz[i[k]] * .97 / df)):int(m * hz[i[k]] * 1.03 / df) + 2].max() + 1e-6 for m in range(1, 9)]); odd[i[k]] = q[1::2].mean() - (q[0::2].mean() + np.mean([q[2], q[4], q[6]])) / 2
    for a in range(0, n, 6000):
        s = parselmouth.Sound(x[a * 160:(a + 6000) * 160], SR)
        if s.xmax < .2: continue
        h = s.to_harmonicity_cc(.01, 75); k = np.clip(np.round((np.arange(min(6000, n - a)) * .01 - h.xs()[0]) / .01).astype(int), 0, h.values.shape[1] - 1); hnr[a:a + len(k)] = np.maximum(h.values[0][k], -20)
    np.savez(O / (Path(f).stem + ".voice.npz"), odd=odd, tilt=tilt, hiss=hiss, hnr=hnr); print(Path(f).stem, n, "frames")
