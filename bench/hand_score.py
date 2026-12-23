"""Fresh versions of a hand-drawn line against his own: hand_score.py BENCH 52 FILES... (venv/od)
melody = median distance (st) of syllable start/middle/end levels to his clip, each centred; shape = correlation of the middles; voice = likeness
to the actor's profile; jumps = pitch jumps > 2.5 st per voiced second; length of speech."""
import os, sys
from pathlib import Path
b, i, fs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
sys.argv = ["x", b, "0"]
sys.path.insert(0, str(Path(__file__).parent))
from curve_editor import B, CLIPS, O, TEXT, analyse, np, parselmouth, words_of  # noqa: E402
from abs_loop import jumps  # noqa: E402
from spk_sim import Spk  # noqa: E402
K, P, txt = Spk(B), np.load(B / "learn/spk-profile.npz"), " ".join(words_of(TEXT[i]))
who = "S0" if i in (5, 6, 10, 20, 38, 48) else "S1"
def v(f):
    s = parselmouth.Sound(f).convert_to_mono()
    a = analyse(s, txt)
    m = np.array([[np.nan if q[k] is None else q[k] for k in ("st0", "st", "st1")] for q in a["syl"]], float)
    x = s.resample(44100).values[0]
    return m - np.nanmedian(m[:, 1]), float(K.emb(x, 44100) @ P[who]), jumps(a["t"], a["hz"]), a["syl"][-1]["t1"] - a["syl"][0]["t0"], a["med_hz"]
T = v(str(O / f"{i:04d}-good.wav"))
for f in [str(B / f"learn/{CLIPS[i]}.wav"), str(O / f"{i:04d}-good.wav")] + fs:
    a = v(f)
    ok = np.isfinite(a[0][:, 1]) & np.isfinite(T[0][:, 1])
    print(f"{os.path.basename(f):20} melody {np.nanmedian(np.abs(a[0] - T[0])):.1f} st, shape {np.corrcoef(a[0][ok, 1], T[0][ok, 1])[0, 1]:+.2f}, voice {a[1]:.2f}, jumps {a[2]:.1f}/s, speech {a[3]:.2f} s, median {a[4]:.0f} Hz ", np.round(a[0][:, 1], 1))
