"""Pitch (Hz, 0 = no voice) and loudness (dB, voice band) every 10 ms of a long recording. Usage: play_pitch.py OUT_DIR FILE... Each minute apart, so octave slips do not spread; ceiling set twice: first 600 Hz, then 2.2 x the median of that minute's upper half."""
import subprocess, sys
from pathlib import Path
import numpy as np, parselmouth
O, SR = Path(sys.argv[1]), 16000; O.mkdir(parents=True, exist_ok=True)
for f in sys.argv[2:]:
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float); n = len(x) // 160; hz = np.zeros(n); g = np.arange(n) * .01
    for a in range(0, n, 6000):
        o = max(0, a - 50); s = parselmouth.Sound(x[o * 160:(a + 6050) * 160], SR)
        if s.xmax < .2: continue
        p = s.to_pitch_ac(time_step=.01, pitch_floor=75, pitch_ceiling=600).selected_array["frequency"]; v = p[p > 0]
        if len(v) > 50: p = s.to_pitch_ac(time_step=.01, pitch_floor=max(60, np.percentile(v, 5) * .75), pitch_ceiling=min(700, 2.2 * np.percentile(v, 75)))
        else: continue
        t = o * .01 + p.xs(); q = p.selected_array["frequency"]; k = np.clip(np.round((g[a:a + 6000] - t[0]) / .01).astype(int), 0, len(q) - 1); hz[a:a + 6000] = q[k]
    y = np.diff(x, prepend=0) * .5 + x * .5; e = np.convolve((y[:n * 160] ** 2).reshape(n, 160).mean(1), np.ones(3) / 3, "same"); np.savez(O / (Path(f).stem + ".pitch.npz"), hz=hz.astype(np.float32), db=(10 * np.log10(e + 1e-10)).astype(np.float32)); v = hz[hz > 0]
    print(Path(f).stem, "%.0f s" % (n * .01), "voiced %.2f" % (hz > 0).mean(), "Hz 5/50/95 %", np.percentile(v, [5, 50, 95]).round())
