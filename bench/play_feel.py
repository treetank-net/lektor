"""Does the voice itself (not only its melody) tell the owner's words for a scene apart? Usage: x BENCH
Every number is a distance from the usual of the SAME character in the SAME recording, in that character's own spreads (z), because noise floor, microphone and mp3 cut-off look like breath."""
import sys
import numpy as np
from play_openers import C, F
from play_sheet import table
SAID = {"anger (with a sting, breath let out)": [(1747, 1762.5)], "tired, on the out-breath": [(1794, 1795.8), (1949, 1963), (1980, 2009), (2053, 2057)], "disbelief, sure of herself": [(1931, 1941)], "lecturing": [(1900, 1911.5)]}
K = ["tempo", "loud", "h", "range", "jumps", "hnr", "hiss", "tilt", "creak"]


def feats(play="dulska"):
    M = [np.load(C / f"{f}.melody.npz") for f in F[play]]; V = [np.load(C / f"{f}.voice.npz") for f in F[play]]; M = [(m["hz"], m["creak"]) for m in M]; V = [{k: v[k] for k in ("hnr", "hiss", "tilt")} for v in V]; A = table(play)
    for a in A:
        i, j = int(a["t0"] * 100), int(a["t1"] * 100); hz, cr = M[a["act"]]; v = hz[i:j] > 0; g = [w[1] for w in a["words"] if w[1] == w[1]]
        a["range"] = a["top"] - a["low"]; a["jumps"] = np.abs(np.diff(g)).mean() if len(g) > 2 else np.nan; a["creak"] = cr[i:j][v].mean()
        for k in V[0]: a[k] = float(np.median(V[a["act"]][k][i:j][v]))
    return A


if __name__ == "__main__":
    A = feats(); U = {}
    for w in {a["who"] for a in A}:
        for act in range(3):
            G = [a for a in A if a["who"] == w and a["act"] == act and a["n"] >= 2]
            if len(G) > 15: U[w, act] = {k: (np.nanmedian([a[k] for a in G]), np.nanstd([a[k] for a in G]) + 1e-6) for k in K}
    print("z against the character's usual; mean [95 % bootstrap over sentences]")
    for name, spans in SAID.items():
        G = [a for a in A if a["act"] == 0 and any(p <= a["t0"] < q for p, q in spans) and (a["who"] == "DULSKA") == (not name.startswith("tired"))]; print(f"{name}, n={len(G)}")
        for k in K:
            z = np.array([(a[k] - U[a["who"], 0][k][0]) / U[a["who"], 0][k][1] for a in G]); z = z[z == z]; b = [np.random.default_rng(i).choice(z, len(z)).mean() for i in range(1000)]; lo, hi = np.percentile(b, [2.5, 97.5]); print(f"   {k:6s} {z.mean():+.1f} [{lo:+.1f} {hi:+.1f}]" + ("  <--" if lo * hi > 0 and abs(z.mean()) > .4 else ""))
