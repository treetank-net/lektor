"""Which existing takes of a line already come close to the curve the owner drew?  venv/od/bin/python bench/near_curve.py BENCH 52
Per take: mean distance (st) of syllable middles and of start/end levels to his version, both centred on their medians; lower = closer.
"bend" = the largest shift a syllable would still need."""
import glob, os, sys
from pathlib import Path
i, bench = int(sys.argv[2]), sys.argv[1]
sys.argv = ["x", bench, "0"]
sys.path.insert(0, str(Path(__file__).parent))
import pickle  # noqa: E402
from curve_editor import B, O, TEXT, analyse, np, parselmouth, words_of  # noqa: E402
cache = O.parent / f"near-{i:04d}.pkl"
C = pickle.loads(cache.read_bytes()) if cache.exists() else {}
txt = " ".join(words_of(TEXT[i]))
fs = [str(O / f"{i:04d}-good.wav")] + [f for f in sorted(glob.glob(str(B / f"learn/x*/vc-out/{i:04d}-*.wav")) + glob.glob(str(B / f"learn/v2/vc-out/{i:04d}-*.wav")) + glob.glob(str(B / f"learn/full/vc-out/{i:04d}-*.wav")))]
for f in fs:
    if f not in C or C[f][0] != os.path.getmtime(f):
        C[f] = (os.path.getmtime(f), analyse(parselmouth.Sound(f).convert_to_mono(), txt)["syl"])
        cache.write_bytes(pickle.dumps(C))
def v(f):
    s = C[f][1]
    a = np.array([[np.nan if s_[k] is None else s_[k] for k in ("st0", "st", "st1")] for s_ in s], float)
    return a - np.nanmedian(a[:, 1]), [x["t1"] - x["t0"] for x in s]
T, tl = v(fs[0])
R = []
for f in fs[1:]:
    a, l = v(f)
    if a.shape == T.shape:
        d = np.abs(a - T)
        R.append((np.nanmean(d), np.nanmax(d[:, 1]), f, a, np.corrcoef(np.nan_to_num(a[:, 1]), np.nan_to_num(T[:, 1]))[0, 1]))
print("his:", np.round(T[:, 1], 1))
for d, m, f, a, c in sorted(R, key=lambda r: r[0]):
    print(f"{d:.1f} st, bend {m:.1f}, same shape {c:+.2f} ", f.split("learn/")[1], np.round(a[:, 1], 1))
