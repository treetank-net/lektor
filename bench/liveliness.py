"""How lively is the melody of a clip? 5th to 95th percentile of the pitch, semitones: one number, no text needed, 10 ms a clip.
Higher = the voice moves more; natural Polish (Dulska, Rozmowy: actresses, sentences of 4-14 words) is the yardstick, not "more is better".
Usage (venv/od, from bench/): liveliness.py plays BENCH -> prints the quartiles of the plays | liveliness.py WAV..."""
import subprocess, sys
from pathlib import Path
import numpy as np
LOW, USUAL = 5.5, 10.5  # measured with `plays`, 152 sentences: a tenth is flatter than LOW, half than USUAL (2026-12-30)


def live(f, sr=None):
    import parselmouth
    M = parselmouth.Sound(np.asarray(f, float), float(sr)) if sr else parselmouth.Sound(str(f)).convert_to_mono()
    if M.duration < .2: return None
    q = M.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.).selected_array; h = q["frequency"][(q["strength"] > .5) & (q["frequency"] > 0)]
    if len(h) < 25: return None  # under .25 s of voice: nothing to say
    s = 12 * np.log2(h / np.median(h)); s = s[abs(s) < 12]; return round(float(np.ptp(np.percentile(s, [5, 95]))), 2)


def plays(B, step=4):
    sys.argv = ["x", "x", str(B)]; import main_word as m
    for play in ("dulska", "rozmowy"):
        src, o = {}, []
        for c, (S, g) in m.passages(play)[0].items():
            for s in [s for s in S if id(s) in g][::step]:
                key = s[0]["act"]; f = src.get(key) or src.setdefault(key, next(f for d in ("dulska", "wl", "play") for f in (B / "corpora" / d).rglob(m.F[play][key] + "*") if f.suffix in (".mp3", ".wav", ".ogg", ".flac"))); u, v = max(s[0]["t0"] - .05, 0), s[-1]["t1"] + .1
                x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{u:.3f}", "-t", f"{v - u:.3f}", "-i", str(f), "-ac", "1", "-ar", "24000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32); r = live(x, 24000)
                if r: o.append(r)
        print(play, len(o), "sentences; 10, 25, 50, 75, 90 % are flatter than", np.round(np.percentile(o, [10, 25, 50, 75, 90]), 1))


if __name__ == "__main__":
    if sys.argv[1] == "plays": plays(Path(sys.argv[2]).expanduser())
    else:
        for f in sys.argv[1:]: print(live(f), f)
