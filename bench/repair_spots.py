"""A close look at the three places where the owner heard a defect after Sidon ("paniCZa", "pokaŻę", "kamieNICą"). Usage: (venv/od) x BENCH PNG VERSION... -> picture, 0-16 kHz, the letter between the lines"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from repair_own import *
from robot_look import letters
from scipy.signal import resample_poly
SPOT = [(0, 4, 4, 2, "u paniCZa"), (1, 0, 4, 1, "pokaŻę"), (4, 6, 6, 2, "kamieNICą")]
if __name__ == "__main__":
    torch.set_num_threads(4); K = sys.argv[4:]; fig, ax = plt.subplots(len(K), 3, figsize=(13, 2.5 * len(K)))
    for j, (n, w, l, k, t) in enumerate(SPOT):
        s = LINES[n][2]
        for i, v in enumerate(K):
            x = level(sf.read(O / v / f"{n}.wav")[0]); q = letters(resample_poly(x, 1, 2), s)[w]; a, b = q[l], q[min(l + k, len(q) - 1)]; Q = db(np.stack([abs(np.fft.rfft(x[c:c + 480] * np.hanning(480), 1024)) ** 2 for c in range(max(int((a - .15) * R), 0), min(int((b + .15) * R), len(x) - 480), 96)])); ax[i, j].imshow(Q.T[:342], origin="lower", aspect="auto", extent=[max(a - .15, 0), max(a - .15, 0) + len(Q) * .002, 0, 16], vmin=-35, vmax=25, cmap="magma"); [ax[i, j].axvline(c, color="w", lw=.7) for c in (a, b)]; ax[i, j].set_title(f"{v}: {t}", fontsize=9)
            f = np.fft.rfftfreq(1024, 1 / R); z = Q[75:-75]; print(t, f"{v:12} {1000 * (b - a):.0f} ms", [round(float(db((10 ** (z[:, (f >= p) & (f < o)] / 10)).mean())), 0) for p, o in ((100, 1000), (1000, 3000), (3000, 5500), (5500, 8000), (8000, 12000))])
    fig.tight_layout(); fig.savefig(sys.argv[3], dpi=75)
