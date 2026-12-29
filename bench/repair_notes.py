"""The film's way of moving melody (scene_notes.py: one height per syllable, one flowing course, the clip keeps its own fine movement) instead of a 10 ms copy; asked by the owner, 2026-12-29 20:45. Usage: (venv/od) x BENCH 0|1|2|4 -> out/repair/notes/N.wav | x BENCH page -> listen/nuty
Height of a syllable = middle pitch of its vowel, st. The actress's heights are taken against HER own middle and put on the clip's own middle, so the voice as a whole does not move. Course through the vowels with PCHIP, at most 7 st (recipe.md, melody rule 7). Vowels where her voice is not found keep the clip's height. Cuts at the same point of every vibration (psola_marks.glue)."""
import sys
if sys.argv[3] == "page": sys.argv = sys.argv[:4]; PAGE = True; sys.argv[3] = "0"
else: PAGE = False
sys.argv[3:] = ["make", sys.argv[3]]
from psola_marks import *
from scipy.interpolate import PchipInterpolator
V = "aąeęioóuy"


def heights(x24, text):
    T, F = pitch(x24); st = 12 * np.log2(F); out = []
    for w, t in zip(["".join(c for c in q.lower() if c.isalpha()) for q in text.split()], letters(x24, text)):
        for i, c in enumerate(w):
            if c in V and not (c == "i" and i + 1 < len(w) and w[i + 1] in V): k = (T >= t[i] - .01) & (T <= max(t[i + 1], t[i] + .05)); out.append(((t[i] + min(t[i + 1], t[i] + .2)) / 2, float(np.median(st[k])) if k.sum() > 2 else np.nan, w[:i] + c.upper() + w[i + 1:]))
    return out


if __name__ == "__main__" and not PAGE:
    torch.set_num_threads(1); n = int(sys.argv[4]); s = LINES[n][2]; x = sf.read(O / f"best/{n}.wav")[0]; y = resample_poly(sf.read(O / f"her/{n}.wav")[0], 1, 2); q = resample_poly(x, 1, 2); a, b = heights(q, s), heights(y, s); assert len(a) == len(b); A, H = np.array([v[1] for v in a]), np.array([v[1] for v in b]); d = np.clip((H - np.nanmedian(H)) - (A - np.nanmedian(A)), -7, 7); d = np.where(np.isnan(d), 0, d); t = np.maximum.accumulate(np.array([v[0] for v in a]) + np.arange(len(a)) * 1e-4); print(n + 1, "moves, st:", " ".join(f"{v[2]}{m:+.0f}" for v, m in zip(a, d)))
    T, F = pitch(q); L = 12 * np.log2(F); f = PchipInterpolator(np.r_[-.01, t, len(x) / R + .01], np.r_[d[0], d, d[-1]]); ok, m, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(m, return_index=True); z = glue(x, u, per[i], lambda v: 2 ** ((np.interp(v, T, L) + float(f(min(v, len(x) / R)))) / 12)); (O / "notes").mkdir(exist_ok=True); sf.write(O / f"notes/{n}.wav", level(z), R, subtype="FLOAT")
if __name__ == "__main__" and PAGE:
    L = B / "listen/nuty"; L.mkdir(parents=True, exist_ok=True); h = ""; W = (("her", "aktorka"), ("best_sidon", "generator z własną melodią"), ("marks_sidon", "dokładna kopia jej melodii (równe cięcia)"), ("notes_sidon", "jej melodia metodą z filmu: jedna wysokość na sylabę, głos zostaje na swojej wysokości"))
    for i, n in enumerate([0, 1, 2, 4], 1):
        h += f"<h2>{i}. {LINES[n][2]}</h2>"
        for k, t in W: x = level(sf.read(O / k / f"{n}.wav")[0]); assert abs(x).max() < 1; sf.write(L / f"{i}-{k}.wav", x, R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Metoda z filmu</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Melodia metodą z filmu</h1><p>Czy ostatnia wersja jest czysta i czy słychać w niej jej melodię?</p>{h}""")
