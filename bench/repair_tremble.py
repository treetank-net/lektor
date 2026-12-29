"""How much the voice trembles. Usage: (venv/od) x BENCH VERSION... Two numbers, middle over four lines: pitch = movement faster than about 60 ms, st (pitch every 5 ms minus its own 60 ms smoothing, 90th percentile); steps = change of length from one vibration to the next, % (90th percentile; from the exact cut points, so it also shows cuts that jump)."""
import sys
K = sys.argv[3:]; sys.argv = sys.argv[:3]
from psola_marks import *
if __name__ == "__main__":
    torch.set_num_threads(2)
    for k in K:
        A, C2 = [], []
        for n in (0, 1, 2, 4):
            x = sf.read(O / k / f"{n}.wav")[0]; p = P.Sound(x, float(R)).to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=600.).selected_array["frequency"]; e = []
            for r in np.split(p, np.flatnonzero(np.diff(p > 0)) + 1):
                if r[0] > 0 and len(r) > 14: s = 12 * np.log2(r); w = np.convolve(np.pad(s, 6, "edge"), np.ones(13) / 13, "valid"); e += list(abs(s - w)[2:-2])
            A.append(np.percentile(e, 90)); m = np.unique(swings(x, pulses(x)[0])[1]); q = np.diff(m); g = (q[1:] < .0165) & (q[:-1] < .0165); C2.append(np.percentile(100 * abs(q[1:] / q[:-1] - 1)[g], 90))
        print(f"{k:15} pitch {np.round(A, 2).tolist()} middle {np.median(A):.2f} st | steps {np.round(C2).astype(int).tolist()} middle {np.median(C2):.0f} %")
