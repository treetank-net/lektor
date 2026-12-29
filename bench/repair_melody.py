"""The actress's melody on the chosen take, put on BEFORE Sidon, which makes the voice anew and may clean what the melody tool spoils (the owner, 2026-12-29 20:08: "and with the melody of the original?"). Usage: (venv/od) x BENCH make [0|1|2|4] -> out/repair/{mel,meltime}/N.wav, then repair_sidon.py on both -> *_sidon | x BENCH page -> listen/melodia_sidon
mel: her pitch, letter by letter, in the generator's own timing (nothing stretched); meltime: her pitch and her timing (robot_look.onto).
Printed: middle distance of the pitch from hers at the same letters, semitones (0 = the same melody), and how far it was moved."""
from repair_own import *
from robot_look import letters, onto, pitch, SR
from scipy.signal import resample_poly
NS = [int(sys.argv[4])] if len(sys.argv) > 4 else [0, 1, 2, 4]


def melody(x, y, text):
    """her pitch at the matching point of every letter; the timing of x stays"""
    A, Z = np.concatenate(letters(x, text)), np.concatenate(letters(y, text)); a, b = np.r_[0, A, len(x) / SR], np.r_[0, Z, len(y) / SR]; k = np.r_[True, np.diff(a) > .01]; a, b = a[k], np.maximum.accumulate(b[k]); T, F = pitch(y); m = call(P.Sound(x, float(SR)), "To Manipulation", .01, 75, 600); tier = call("Create PitchTier", "p", 0, len(x) / SR)
    for t in np.arange(0, len(x) / SR, .01): call(tier, "Add point", float(t), float(np.interp(np.interp(t, a, b), T, F)))
    call([tier, m], "Replace pitch tier"); return call(m, "Get resynthesis (overlap-add)").values[0]
def away(x, y, text):
    A, Z = np.concatenate(letters(x, text)), np.concatenate(letters(y, text)); g = np.linspace(0, len(A) - 1, 300); (T, F), (U, G) = pitch(x), pitch(y); i = np.arange(len(A)); return float(np.median(abs(12 * np.log2(np.interp(np.interp(g, i, A), T, F) / np.interp(np.interp(g, i, Z), U, G)))))


if __name__ == "__main__":
    torch.set_num_threads(4); down = lambda f: (lambda z: resample_poly(z[0], SR, z[1]))(sf.read(f)); Y = {n: down(O / f"her/{n}.wav") for n in NS}
    if sys.argv[3] == "make":
        for n in NS:
            x = down(O / f"best/{n}.wav"); s = LINES[n][2]
            for k, v in (("mel", melody(x, Y[n], s)), ("meltime", onto(x, Y[n], s)[0])): (O / k).mkdir(exist_ok=True); sf.write(O / k / f"{n}.wav", level(resample_poly(v, 2, 1)), R, subtype="FLOAT")
    else:
        L = B / "listen/melodia_sidon"; L.mkdir(parents=True, exist_ok=True); h = ""; V = (("her", "aktorka"), ("best_sidon", "generator z własną melodią (wybrane ujęcie z poprzedniej strony)"), ("mel_sidon", "generator z melodią aktorki"), ("meltime_sidon", "generator z melodią i tempem aktorki"))
        for i, n in enumerate(NS, 1):
            h += f"<h2>{i}. {LINES[n][2]}</h2>"; print(i, "pitch from hers, st:", {k: round(away(down(O / k / f"{n}.wav"), Y[n], LINES[n][2]), 1) for k, _ in V[1:]})
            for k, t in V: sf.write(L / f"{i}-{k}.wav", level(sf.read(O / k / f"{n}.wav")[0]), R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Melodia aktorki</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Generator z melodią aktorki</h1><p>Melodia nałożona przed Sidonem, więc Sidon mógł posprzątać po jej nakładaniu. Która wersja jest najbliżej aktorki i czy coś się przy tym psuje?</p>{h}""")
