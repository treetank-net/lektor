"""Sidon first, melody after (the owner, 2026-12-29 20:26: "maybe because we corrected the melody on low-quality clips?"). Usage: (venv/od) x BENCH make 0|1|2|4 -> out/repair/{after,gentle}/N.wav | x BENCH page -> listen/kolejnosc
after: her whole melody on the clip Sidon has already cleaned, 48 kHz; gentle: the same, but no moment goes more than about 4 st down or 6 up (tanh), and places where her pitch tracker jumps are passed over.
Suspect: moving DOWN with PSOLA leaves holes between the pulses. Line 1 (heard as very good) went mostly up, the others mostly down."""
from repair_melody import *


def moved(x, y, text, gentle):
    """x at 48 kHz, y at 24 kHz"""
    q = resample_poly(x, 1, 2); A, Z = np.concatenate(letters(q, text)), np.concatenate(letters(y, text)); d = len(x) / R; a, b = np.r_[0, A, d], np.r_[0, Z, len(y) / SR]; k = np.r_[True, np.diff(a) > .01]; a, b = a[k], np.maximum.accumulate(b[k]); (T, F), (U, G) = pitch(y), pitch(q)
    m = call(P.Sound(x, float(R)), "To Manipulation", .01, 75, 600); tier = call("Create PitchTier", "p", 0, d); t = np.arange(0, d, .01); own = np.interp(t, U, 12 * np.log2(G)); s = np.interp(np.interp(t, a, b), T, 12 * np.log2(F)) - own; s = s if not gentle else np.convolve(np.pad(np.where(s < 0, 4 * np.tanh(s / 4), 6 * np.tanh(s / 6)), 3, "edge"), np.ones(7) / 7, "valid")
    for u, h in zip(t, 2 ** ((own + s) / 12)): call(tier, "Add point", float(u), float(h))
    call([tier, m], "Replace pitch tier"); print("moved, st: 10%% %.1f, middle %.1f, 90%% %.1f" % tuple(np.percentile(s, [10, 50, 90]))); return call(m, "Get resynthesis (overlap-add)").values[0]


if __name__ == "__main__":
    torch.set_num_threads(2); down = lambda f: (lambda z: resample_poly(z[0], SR, z[1]))(sf.read(f))
    if sys.argv[3] == "make":
        for n in NS:
            for k in ("after", "gentle"): (O / k).mkdir(exist_ok=True); print(n + 1, k, end=" "); sf.write(O / k / f"{n}.wav", level(moved(sf.read(O / f"best_sidon/{n}.wav")[0], down(O / f"her/{n}.wav"), LINES[n][2], k == "gentle")), R, subtype="FLOAT")
    else:
        L = B / "listen/kolejnosc"; L.mkdir(parents=True, exist_ok=True); h = ""; V = (("her", "aktorka"), ("best_sidon", "generator z własną melodią"), ("mel_sidon", "poprzednio: najpierw melodia aktorki, potem Sidon"), ("after", "odwrotnie: najpierw Sidon, potem melodia aktorki"), ("gentle", "najpierw Sidon, potem melodia aktorki, ale przesunięta łagodniej"))
        for i, n in enumerate(NS, 1):
            h += f"<h2>{i}. {LINES[n][2]}</h2>"
            for k, t in V: x = level(sf.read(O / k / f"{n}.wav")[0]); assert abs(x).max() < 1; sf.write(L / f"{i}-{k}.wav", x, R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Kolejność napraw</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Najpierw Sidon czy najpierw melodia?</h1><p>Która wersja z melodią aktorki sypie się najmniej?</p>{h}""")
