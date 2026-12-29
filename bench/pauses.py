"""Pauses for version 1. Usage: (venv/od) x BENCH make N IN.wav OUT SILENCE TONE(0|1|2 = with the gentle stress on the main word) [text] -> out/repair/OUT/N.wav, then repair_sidon.py | x BENCH page -> listen/pauzy2
First choice: the generator says the pause itself (a full stop or "..." in its text), because then the word closes by itself; here only the silence is set (TONE 0). Second: a clip said without a pause gets the closing tone of the film's rule (TONE 1).
The first try (2026-12-29 22:20) drew out the LAST vowel before the pause, as the table of the play seemed to say: "HankaA", "toOk", "pogotowie-e" with a hole inside the word. The table's "word drawn out" does not say which syllable; the owner's rule does: the stressed one."""
import json, re, sys
from pathlib import Path
B = Path(sys.argv[2]); ARG = sys.argv[3:]; sys.argv = sys.argv[:3] + ["none"]
import numpy as np, parselmouth, soundfile as sf, torch
import scene_notes
from scipy.signal import resample_poly
from auto_stress import Sound, nucleus, words_of
from detect import describe
from director import WANT, even_cuts
from repair_film import O, R, level
from robot_actress import LINES
from waves import MED
SMALL = {"że", "żeby", "co", "który", "która", "które", "jak", "aby", "gdzie", "bo", "gdy", "jeśli", "czy"}


def marks_of(text):
    """[(number of the word before the mark, kind of mark)], the end of the line left out"""
    t = text.split(); out = []
    for i, (a, b) in enumerate(zip(t, t[1:])):
        m = (re.search(r"[^\w\s]+$", a) or [""])[0]; k = next((k for k in ("...", "!", "?", ".", ",") if k in m), None)
        if k: out.append((i, ", + że/co/bo" if k == "," and b.strip(".,!?").lower() in SMALL else k))
    return out


def silence(S, a, b, floor=30):
    """the stretch around the quietest moment between frames a and b that is already silent"""
    e = np.maximum(S.mid, np.maximum(S.low, S.hiss)); m = a + int(np.argmin(e[a:b + 1])); top = np.percentile(e, 95) - floor; lo = hi = m
    while lo > a and e[lo - 1] < top: lo -= 1
    while hi < b and e[hi + 1] < top: hi += 1
    return S.t[m], float(S.t[hi] - S.t[lo]) if e[m] < top else 0., float(S.t[lo])


def close(x, text, own=None, tone=True, main=None):
    """The film's rule for a word before a pause (auto_stress.recipe, "sensu,"): the stressed syllable higher and longer, the last one only falls and is NEVER lengthened. One syllable: the fall is inside it.
    Then the silence, into which the voice dies away. tone=False: the melody is left as the generator said it, only the silence is set. own = the first silence, s."""
    M = parselmouth.Sound(x, float(R)); p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); f = p.selected_array["frequency"]; MED["X", 1] = float(np.median(f[f > 0])); W = words_of(text); S = Sound(M, "X", W); table = json.load(open(B / "out/play_pauses.json")); marks = marks_of(text)
    if tone:
        note, dur = [[float("nan")] for _ in S.syl], []
        for j, _ in marks:
            own_syl = [q for q, r in enumerate(S.syl) if r[0] == j]; k = next(q for q in own_syl if S.syl[q][3] == nucleus(W[j])[0]); l = own_syl[-1]
            if k == l: note[k] = [3., 0., -4.]
            else: note[k], note[l] = [4.5, 4.5], [0., -2., -5.]
            v = S.steady(*S.vow[k], voiced=True); v and dur.append((*v, 1.4))
        if main:  # the gentle correction of director.py in the same pass: a clip is bent once, never twice
            h = describe(M, text)["h"]; k = next(q for q, r in enumerate(S.syl) if r[0] == W.index(main) and r[3] == nucleus(main)[0]); note[k], note[-1] = [round(h[k] + 2.5, 1)], [round(min(h[-1], -2) - 1.5, 1)]
            if k + 1 < len(h) - 1: note[k + 1] = [round(h[k + 1] - 1.5, 1)]
            v = S.steady(*S.vow[k], voiced=True); v and dur.append((*v, 1.3)); dur.sort()
        fix = {(r[0], r[3]): float(S.t[a]) + .02 for r, (a, b) in zip(S.syl, S.vow)}; ends = {q: float(S.t[b]) for q, (a, b) in enumerate(S.vow)}; o = B / "out/v1/tmp-close.wav"; scene_notes.CAP = 8.; scene_notes.call = even_cuts
        scene_notes.play(M, "X", text, " ".join(f"{r[2]}:" + ">".join(map(str, q)) for r, q in zip(S.syl, note)), o, fix=fix, dur=dur, ends=ends); x = level(sf.read(o)[0]); M = parselmouth.Sound(x, float(R)); S = Sound(M, "X", W)
    for n, (j, k) in reversed(list(enumerate(marks))):
        q = max(q for q, r in enumerate(S.syl) if r[0] == j); at, now, begin = silence(S, S.vow[q][1], S.vow[q + 1][0]); gap = own if own and n == 0 else table[k]["mid"]; print(f"  after {W[j]} ({k}): silence {now:.2f} -> {gap:.2f} s"); h = int(.012 * R)
        a, b = (int((begin + min(gap, now) / 2) * R), int((begin + now - min(gap, now) / 2) * R)) if now else (int(at * R),) * 2; y, z = x[:a].copy(), x[b:].copy(); y[-3 * h:] *= np.linspace(1, 0, 3 * h) ** .5; z[:h] *= np.linspace(0, 1, h); x = np.r_[y, np.zeros(int(max(gap - now, 0) * R)), z]
    return x


if __name__ == "__main__" and ARG[0] == "make":  # make N IN.wav OUT SILENCE TONE [text]
    torch.set_num_threads(1); n = int(ARG[1]); x, r = sf.read(ARG[2]); x = level(resample_poly(x, R, r)) if r != R else x; print(n, Path(ARG[2]).name, ARG[3]); s = ARG[6] if len(ARG) > 6 else LINES[n][2]; y = level(close(x, s, float(ARG[4]), ARG[5] != "0", WANT[n][0] if ARG[5] == "2" else None)); (O / ARG[3]).mkdir(exist_ok=True); sf.write(O / ARG[3] / f"{n}.wav", y, R, subtype="FLOAT"); print("  %.2f -> %.2f s" % (len(x) / R, len(y) / R))
elif __name__ == "__main__":  # page
    L = B / "listen/pauzy2"; L.mkdir(parents=True, exist_ok=True); h = ""
    def clip(k, n):  # from .1 s before the voice, so that the versions start alike
        x, r = sf.read(O / k / f"{n}.wav"); assert r == R; x = level(x); m = R // 100; e = np.sqrt((x[:len(x) // m * m].reshape(-1, m) ** 2).mean(1)); a = max(int(np.argmax(e > e.max() * .05)) - 10, 0) * m; return x[a:]
    WHAT = {0: (("q1_sidon", "nowe ujęcie, akcent na „panicza”"), ("q2_sidon", "nowe ujęcie, akcent na „Hanka”")), 1: (("q1_sidon", "nowe ujęcie, akcent na „przerobić”"), ("q2_sidon", "nowe ujęcie, akcent na „tok”"), ("q3_sidon", "akcent na „tok”, krótka przerwa jak u aktorki")),
            2: (("q1_sidon", "nowe ujęcie, pauzę zrobił sam generator"), ("q2_sidon", "Twoja ulubiona wersja, „to” opada przed pauzą")), 5: (("q1_sidon", "nowe ujęcie, cisza przed „Nie!” skrócona do długości aktorki"),)}
    for i, n in enumerate((0, 1, 2, 5), 1):
        h += f"<h2>{i}. {LINES[n][2]}</h2>"
        for k, t in (("her", "aktorka"), *WHAT[n]): sf.write(L / f"{i}-{k}.wav", clip(k, n), R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Pauzy</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}.c{{opacity:.75}}audio{{width:100%}}</style><h1>Pauzy, drugie podejście</h1><p>Nic nie jest już rozciągane przy pauzach. Melodia poprawiona tylko w jednym klipie: 3, druga wersja. Czy słowa przed pauzą się domykają?</p>{h}""")
