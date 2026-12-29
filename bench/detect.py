"""Version 1 of the acting synthesizer, part 1: what does a clip do? (the owner's task, 2026-12-29 21:29: detect the stress and the kind of melody, then make them better)
describe(sound, text) -> per syllable: height (st from the clip's own middle), movement inside the vowel, vowel length, loudness; per word: how much it stands out; the main word; the kind of melody.
Vowel borders are read from the spectrum (auto_stress.Sound), not from the aligner, which let neighbouring words share a stretch.
Stand-out of a word, at its stressed vowel (after taking off the slow fall of the sentence) = height / 3 st + fall to the next vowel / 6 st + length against the usual vowel (log2) + loudness / 6 dB. Weights set by hand before any check.
Usage: (venv/od) x BENCH check K N -> the stressed word of the film lines as the automat made them (learn/hand/auto) and before (acc), against PLAN; chance = 1 / words | x BENCH takes N -> the actress and all takes of a line"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
from auto_stress import D, HOP, PLAN, Sound, T, nucleus, words_of
from waves import MED
B = Path(sys.argv[2])


def describe(M, text):
    p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); f, r, t = p.selected_array["frequency"], p.selected_array["strength"], p.xs(); med = float(np.median(f[f > 0])); MED["X", 1] = med; W = words_of(text); S = Sound(M, "X", W); k = (f > 0) & (r > .6); st = np.where(k, 12 * np.log2(np.maximum(f, 1) / med), np.nan); st[abs(st) > 11] = np.nan; H = []
    for (j, q, y, n, *_), (a, b) in zip(S.syl, S.vow):
        a, b = S.t[a], S.t[max(b, a + 4)]; z = (t >= a) & (t <= b); v = st[z]; ok = ~np.isnan(v); g = np.arange(ok.sum()) * .005; H.append(dict(word=j, syl=y, letter=n, a=float(a), b=float(b), clear=float(ok.mean()) if len(ok) else 0., st=float(np.median(v[ok])) if ok.sum() > 2 else np.nan, move=float(np.polyfit(g, v[ok], 1)[0] * g[-1]) if ok.sum() > 5 else 0., db=float(S.mid[(S.t >= a) & (S.t <= b)].max())))
    h = np.array([v["st"] for v in H]); i = np.arange(len(H)); ok = ~np.isnan(h); h = np.interp(i, i[ok], h[ok]); base = np.polyval(np.polyfit(i, h, 1), i) if len(H) > 3 else np.full(len(H), h.mean()); L = np.array([v["b"] - v["a"] for v in H]); E = np.array([v["db"] for v in H]); out = []
    for j, w in enumerate(W):
        own = [n for n in i if H[n]["word"] == j]
        if not own or len(w) < 3: out.append(-9.); continue
        v = nucleus(w)[0]; n = next((n for n in own if H[n]["letter"] == v), own[0]); nx = h[n + 1] if n + 1 < len(h) else h[n] + min(H[n]["move"], 0) / 2; out.append(float((h[n] - base[n]) / 3 + (h[n] - nx) / 6 + np.log2(L[n] / np.median(L)) + (E[n] - np.median(E)) / 6))
    end = h[-1] + H[-1]["move"] / 2 - np.median(h); kind = ("koniec w górę" if end > 2 else "koniec opada" if end < -2 else "koniec płaski") + (", melodia płaska" if np.ptp(h) < 4 else ", melodia żywa" if np.ptp(h) > 9 else ""); return dict(words=W, syl=H, h=h.tolist(), out=out, main=int(np.argmax(out)), end=float(end), span=float(np.ptp(h)), kind=kind)
def show(d): return " ".join(f"{'*' if j == d['main'] else ''}{w}({'/'.join('%+.0f%s' % (h, '' if s['clear'] > .5 else '?') for h, s in zip(d['h'], d['syl']) if s['word'] == j)};{d['out'][j]:.1f})" for j, w in enumerate(d["words"])) + " | " + d["kind"]


if __name__ == "__main__":
    import torch; torch.set_num_threads(1)
    if sys.argv[3] == "check":
        for i in list(PLAN)[int(sys.argv[4])::int(sys.argv[5])]:
            t = next(t for t in T if int(t[0]) == i); r = []
            for v in ("acc", "auto"):
                d = describe(parselmouth.Sound(str(D / v / f"{i:04d}.wav")).convert_to_mono(), t[5]); o = sorted(d["out"])[::-1]; r.append(f"{v}: {d['words'][d['main']]}, place of the wanted word {o.index(d['out'][d['words'].index(PLAN[i][0])]) + 1}/{sum(x > -9 for x in o)}")
            print(i, "wanted", PLAN[i][0], "|", " | ".join(r), flush=True)
    else:
        from robot_actress import LINES
        n = int(sys.argv[4]); s = LINES[n][2]
        for f in [B / f"out/repair/her/{n}.wav", *sorted((B / "out/repair_takes/out").glob(f"{n}-*.wav"))]: print(f.parent.name, f.stem, show(describe(parselmouth.Sound(str(f)).convert_to_mono(), s)), flush=True)
