"""Where the generator's voice breaks up for a moment: how badly one pulse of the voice repeats the one before (100 minus likeness in %, 0 = perfectly even), worst 30 ms of every vowel. Usage: (venv/od) x BENCH VERSION... Compared with the owner's ear: defects in paniCZA, pokAŻĘ, kamieNICĄ (heard after Sidon, 2026-12-29 19:25)."""
from repair_own import *
from robot_look import letters
from scipy.signal import resample_poly
V = "aąeęioóuy"


def uneven(x):
    """per 5 ms: 100 * (1 - best likeness of two neighbouring stretches one pitch period long, 80-3000 Hz, periods 1.8-10 ms), and loudness dB"""
    y = resample_poly(band(x, 80, 3000), 1, 4); r = R // 4; out, e = [], []
    for c in range(0, len(y), r // 200):
        best = 0; 
        for T in range(int(.0018 * r), int(.010 * r)):
            n = max(T, 48); a, b = y[max(c - n, 0):c], y[max(c - n, 0) + T:c + T]; m = min(len(a), len(b))
            if m >= 40: a, b = a[:m], b[:m]; best = max(best, (a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-9))
        out.append(100 * (1 - best)); w = y[max(c - 60, 0):c + 60]; e.append(10 * np.log10((w ** 2).mean() + 1e-9))
    return np.array(out), np.array(e)
def vowels(x, text):
    u, e = uneven(x); L = letters(resample_poly(x, 1, 2), text); out = []
    for w, t in zip(["".join(c for c in q.lower() if c.isalpha()) for q in text.split()], L):
        for i, c in enumerate(w):
            if c in V and not (c == "i" and i + 1 < len(w) and w[i + 1] in V):
                a, b = int(t[i] * 200), int(t[i + 1] * 200) + 1; z = u[a:b][e[a:b] > e.max() - 22]
                if len(z) > 3: out.append((float(np.convolve(z, np.ones(min(6, len(z))) / min(6, len(z)), "valid").max()), w[:i] + c.upper() + w[i + 1:]))
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    for k in sys.argv[3:]:
        for n in (0, 1, 2, 4): v = vowels(level(sf.read(O / k / f"{n}.wav")[0]), LINES[n][2]); print(f"{k:6}", n + 1, " ".join(f"{w}:{q:.0f}" for q, w in v))
