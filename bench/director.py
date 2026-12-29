"""Version 1 of the acting synthesizer (the owner's task, 2026-12-29 21:29). Usage: (venv/od) x BENCH pick N -> which take (out/v1/pick-N.json) | x BENCH breaks N -> the same, voice breaks counted in | x BENCH fix N -> out/repair/{v0,v1a,v1b}/N.wav = the first take / the chosen one / corrected, if the detector agrees that it is better, both then through repair_sidon.py | x BENCH page -> listen/wersja1
1 detect (detect.py): stress, ending, clearness of every take. 2 decide: the main word and the ending, from the MEANING of the line (WANT, written before listening). 3 pick the take which already does it. 4 correct what is weak with the film's rules (auto_stress.recipe): climb on the main word, fall after it, the rest keeps the generator's own melody up to the syllable before the stress. 5 Sidon.
The actress is only printed for comparison, nothing is copied from her. Voice cut at the same point of every vibration (repair_film.perform), at most CAP st."""
import json, sys
from pathlib import Path
B = Path(sys.argv[2]); CMD, N = sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0; sys.argv = sys.argv[:3] + ["none"]
import numpy as np, parselmouth, soundfile as sf, torch
from scipy.signal import resample_poly
import auto_stress, scene_notes
from auto_stress import PLAN, Sound, pl_syllables, recipe, words_of
from detect import describe, show
from repair_film import O, R, level, perform, pulses, swings
from waves import MED
from robot_actress import LINES
CAP = 8.; Z = B / "out/v1"
# main word, smaller accents, ending: "dół" = a statement falls, "góra" = a question goes up
WANT = {0: ("panicza", ["hanka"], "dół"), 1: ("tok", ["przerobić"], "dół"), 2: ("uczciwą", ["nie"], "dół"), 4: ("hrabską", ["widziała"], "góra"), 5: ("pogotowie", ["hrabską"], "dół")}
real = scene_notes.call


def even_cuts(o, what, *a):
    """stands in for Praat inside scene_notes.play: takes over its pitch and length tiers, but glues with our own cuts"""
    m = o[0] if isinstance(o, list) else o
    if what == "To Manipulation": KEEP.update(snd=o, pt=None, dt=None)
    if what == "Replace pitch tier": KEEP["pt"] = o[1]
    if what == "Replace duration tier": KEEP["dt"] = o[1]
    if what != "Get resynthesis (overlap-add)": return real(o, what, *a)
    x = KEEP["snd"].values[0]; n = len(x); t = np.arange(0, n + 480, 480).clip(0, n); t = np.unique(t); mid = (t[1:] + t[:-1]) / 2 / R; d = np.array([real(KEEP["dt"], "Get value at time", float(u)) for u in mid]) if KEEP["dt"] else np.ones(len(mid)); dst = np.r_[0, np.cumsum(np.round(np.diff(t) * d))].astype(int); g = np.arange(0, n / R, .005); p = np.array([real(KEEP["pt"], "Get value at time", float(u)) for u in g]); ok, k, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(k, return_index=True)
    return parselmouth.Sound(perform(x, u, per[i], t, dst, lambda v: float(np.interp(np.interp(v * R, dst, t) / R, g, p)), []), float(R))
KEEP = {}


def cut(f):  # the clip stops while the voice still sounds: its last 40 ms are less than 45 dB below its loudest 20 ms (the generator given too little time)
    x, sr = sf.read(f); n = sr // 50; m = len(x) // n; e = 10 * np.log10((x[-m * n:].reshape(m, n) ** 2).mean(1) + 1e-12); return bool(e[-2:].max() > e.max() - 45)


def score(d, n):
    main, _, end = WANT[n]; o = sorted(d["out"])[::-1]; place = o.index(d["out"][d["words"].index(main)]) + 1; clear = float(np.mean([s["clear"] for s in d["syl"]])); return {1: 2., 2: 1.}.get(place, 0) + (d["end"] < -2 if end == "dół" else d["end"] > 2) + 2 * clear, place, clear


if __name__ == "__main__":
    torch.set_num_threads(1); Z.mkdir(parents=True, exist_ok=True); s = LINES[N][2]; mono = lambda f: parselmouth.Sound(str(f)).convert_to_mono()
    if CMD == "pick":
        r = []
        for f in sorted((B / "out/repair_takes/out").glob(f"{N}-*.wav")):
            if cut(f): print("CUT", f.stem); continue
            d = describe(mono(f), s); E = [v["db"] for v in d["syl"]]; quiet = [d["words"][v["word"]] for v in d["syl"] if v["db"] < np.median(E) - 35]
            if quiet: print("NOT SAID", f.stem, quiet); continue
            r.append((*score(d, N), f.stem, show(d)))
        r.sort(reverse=True); json.dump(r, open(Z / f"pick-{N}.json", "w"), ensure_ascii=False); print("HER ", show(describe(mono(O / f"her/{N}.wav"), s))); print("PICK", r[0]); print("LAST", r[-1][:4], "| all:", [(v[3], round(v[0], 1), v[1]) for v in r])
    elif CMD == "breaks":  # the four best: minus how badly the voice breaks (repair_breaks.py, 25 = one point)
        from repair_breaks import vowels
        r = json.load(open(Z / f"pick-{N}.json")); q = []
        for v in r[:4]: x, sr = sf.read(B / f"out/repair_takes/out/{v[3]}.wav"); w = max(vowels(level(resample_poly(x, R, sr)), s)); q.append([v[0] - w[0] / 25, *v[1:5], round(w[0]), w[1]])
        q.sort(reverse=True); json.dump(q + r[4:], open(Z / f"pick-{N}.json", "w"), ensure_ascii=False); print(N, [(v[3], round(v[0], 1), "place", v[1], "breaks", *v[5:]) for v in q])
    elif CMD == "fix":
        f = json.load(open(Z / f"pick-{N}.json"))[0][3]; x, sr = sf.read(B / f"out/repair_takes/out/{f}.wav"); x = level(resample_poly(x, R, sr)); M = parselmouth.Sound(x, float(R)); before = describe(M, s); W = words_of(s); main, minor, end = WANT[N]; PLAN[N] = (main, minor); S = Sound(M, "X", W); note, dur, _ = recipe(N, S, W, main + "," in s.lower()); at = lambda w: [q for q, r in enumerate(S.syl) if r[0] == W.index(w)]
        if N == 1: note[at("tok")[0]] = [4, 6, 1]  # one syllable, the climb and the fall both inside it
        if end == "góra": o = at(W[-1]); note[o[0]:] = [[-1.]] * (len(o) - 2) + [[-3.], [-1, 6]]  # a question: low on the stressed syllable, up on the last (recipe.md)
        for v in ("v1a", "v1b"): (O / v).mkdir(exist_ok=True)
        fix = {(r[0], r[3]): float(S.t[a]) + .02 for r, (a, b) in zip(S.syl, S.vow)}; ends = {q: float(S.t[b]) for q, (a, b) in enumerate(S.vow)}; scene_notes.CAP = CAP; scene_notes.call = even_cuts; dur = [(a, b, min(v, 1.8)) for a, b, v in dur]
        def make(note, dur, tag):
            o = Z / f"tmp-{N}-{tag}.wav"; scene_notes.play(M, "X", s, " ".join(f"{r[2]}:" + ">".join(map(str, p)) for r, p in zip(S.syl, note)), o, fix=fix, dur=dur, ends=ends); y = level(sf.read(o)[0]); d = describe(parselmouth.Sound(y, float(R)), s); return y, d
        # gentle: what the take already does, only more of it; everything else stays (nan)
        k = next(q for q in at(main) if S.syl[q][3] == auto_stress.nucleus(main)[0]); h = before["h"]; soft = [[float("nan")] for _ in h]; soft[k] = [round(h[k] + 2.5, 1)]; soft[-1] = [round(h[-1] + 2, 1)] if end == "góra" else [round(min(h[-1], -2) - 1.5, 1)]
        if k + 1 < len(h) - 1: soft[k + 1] = [round(h[k + 1] - 1.5, 1)]
        v = S.steady(*S.vow[k], voiced=True); versions = {"none": (x, before), "full": make(note, dur, "full"), "gentle": make(soft, [(*v, 1.3)] if v else [], "gentle")}
        def worth(d): o = sorted(d["out"])[::-1]; m = d["out"][d["words"].index(main)]; return (m == o[0]) * 2 + min(m - (o[1] if m == o[0] else o[0]), 3) / 3 + (2 if (d["end"] < -2 if end == "dół" else d["end"] > 2) else 0)
        q = {k: round(worth(d), 2) for k, (_, d) in versions.items()}; best = max(q, key=q.get); print("TAKE", f, "worth", q, "->", best); [print(k, show(d)) for k, (_, d) in versions.items()]; json.dump(dict(take=f, worth=q, chosen=best), open(Z / f"fix-{N}.json", "w")); b, sb = sf.read(next(f for f in sorted((B / "out/repair_takes/out").glob(f"{N}-*.wav")) if not cut(f)))
        for v, y in (("v0", level(resample_poly(b, R, sb))), ("v1a", x), ("v1b", versions[best][0])): (O / v).mkdir(exist_ok=True); sf.write(O / f"{v}/{N}.wav", y, R, subtype="FLOAT")
    elif CMD == "page":
        L = B / "listen/wersja1"; L.mkdir(parents=True, exist_ok=True); h = ""; kind = {"none": "bez poprawek, wykrywacz uznał ujęcie za dobre", "full": "z pełną poprawką akcentu i końca", "gentle": "z łagodną poprawką: akcent i koniec mocniejsze"}
        for i, n in enumerate([0, 1, 2, 4], 1):
            c = json.load(open(Z / f"fix-{n}.json"))["chosen"]; main, _, end = WANT[n]; h += f"<h2>{i}. {LINES[n][2]}</h2><p class='c'>Cel: najmocniejsze słowo „{main}”, koniec {'w górę (pytanie)' if end == 'góra' else 'opada'}.</p>"
            for k, t in (("her", "aktorka"), ("v0_sidon", "generator, pierwsze lepsze ujęcie"), ("v1a_sidon", "ujęcie wybrane przez program"), ("v1b_sidon", "wersja 1: " + kind[c])):
                if k == "v1b_sidon" and c == "none": h += "<p>wersja 1: to samo co wyżej, program nic nie poprawił</p>"; continue
                x = level(sf.read(O / k / f"{n}.wav")[0]); assert abs(x).max() < 1; sf.write(L / f"{i}-{k}.wav", x, R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Wersja 1</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}.c{{opacity:.75}}audio{{width:100%}}</style><h1>Syntezator aktorski, wersja 1</h1><p>Program wykrywa akcent i melodię, wybiera ujęcie i poprawia tylko to, co słabe. Która wersja brzmi najnaturalniej?</p>{h}""")
