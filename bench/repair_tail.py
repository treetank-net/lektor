"""Does the voice break less on the last vowel of a line when the generator goes on talking ("... No właśnie.") and that is cut off? Usage: (venv/od) x BENCH 0|1|2|4. Same seeds 11-14, unevenness of the line's last vowel and of its worst vowel (repair_breaks.py, 0 = even)"""
from repair_breaks import *
if __name__ == "__main__":
    torch.set_num_threads(1); n = int(sys.argv[3]); s = LINES[n][2]; k = sum(c in V for c in "właśnie") ; out = []
    for d in range(11, 15):
        r = []
        for f, t in ((f"repair_takes/out/{n}-{d}.wav", s), (f"repair_tail/out/{n}-{d}.wav", s + " No właśnie.")):
            x, sr = sf.read(B / "out" / f); v = vowels(level(resample_poly(x, R, sr)), t); i = max(j for j, (_, w) in enumerate(v) if w.lower() == "".join(c for c in s.split()[-1].lower() if c.isalpha())); r += [round(v[i][0]), round(max(q for q, _ in v[:i + 1]))]
        out.append(r)
    print(n + 1, "last vowel alone/with more", [(a, c) for a, b, c, e in out], "| worst vowel", [(b, e) for a, b, c, e in out])
