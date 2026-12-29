"""Pauses for version 1 (the owner, 2026-12-29 21:50: "I would work on natural pauses, like 'Hanka' with a longer break, or 'to, że...' with the break marked more clearly"). Usage: (venv/od) x BENCH make N IN OUT [gap stretch] -> out/repair/IN/N.wav to out/repair/OUT/N.wav, then repair_sidon.py
Where: every punctuation mark inside the line. How long: the middle value of the play for that mark (play_pauses.py): the silence there, and the word before it drawn out as much as she draws it out.
A given `gap stretch` replaces the table for the first mark. The silence goes to the quietest place between the two vowels, the length into the steadiest part of the last vowel before it; whole vibrations are repeated, the pitch stays."""
import json, re, sys
from pathlib import Path
B = Path(sys.argv[2]); ARG = sys.argv[3:]; sys.argv = sys.argv[:3] + ["none"]
import numpy as np, parselmouth, soundfile as sf, torch
from auto_stress import Sound, words_of
from repair_film import O, R, level, perform, pulses, swings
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


def add(x, text, own=None):
    M = parselmouth.Sound(x, float(R)); p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); f = p.selected_array["frequency"]; T = p.xs(); MED["X", 1] = float(np.median(f[f > 0])); W = words_of(text); S = Sound(M, "X", W); table = json.load(open(B / "out/play_pauses.json")); ev = []
    for n, (j, k) in enumerate(marks_of(text)):
        q = max(q for q, r in enumerate(S.syl) if r[0] == j); a, b = S.vow[q]; at, now, begin = silence(S, b, S.vow[q + 1][0]); gap, longer = own if own and n == 0 else (table[k]["mid"], table[k]["long"]); v = S.steady(a, b, voiced=True, most=.7); first = next(z for z, r in enumerate(S.syl) if r[0] == j); word = S.t[b] - S.t[S.vow[first][0]] + .05
        if v: ev.append((v[0], v[1], float(np.clip(1 + (longer - 1) * word / (v[1] - v[0]), 1, 3.)), 0))
        long = now > gap + .25  # the generator's own pause much too long: the surplus is cut out of its middle
        ev.append((begin + gap / 2, begin + gap / 2 + now - gap, 0, 0) if long else (at, at, 0, max(gap - now, 0))); print(f"  after {W[j]} ({k}): silence {now:.2f} -> {gap if long else max(gap, now):.2f} s, vowel part {v and round(v[1] - v[0], 3)} x{ev[-2][2] if v else 1:.2f}")
    src, dst, mute = [0], [0], []
    for u, v, r, g in sorted(ev):
        u, v = max(int(u * R), src[-1] + 1), int(v * R); dst.append(dst[-1] + u - src[-1]); src.append(u)
        if g > 0: mute.append((dst[-1], dst[-1] + int(g * R))); src.append(u + 1); dst.append(mute[-1][1])
        elif not r and v > u: src.append(v); dst.append(dst[-1] + 1)
        elif r and v > u: src.append(v); dst.append(dst[-1] + int((v - u) * r))
    dst.append(dst[-1] + len(x) - src[-1]); src.append(len(x)); _, m, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(m, return_index=True); ok = f > 0
    return perform(x, u, per[i], np.array(src), np.array(dst), lambda t: float(np.interp(np.interp(t * R, dst, src) / R, T[ok], f[ok])), mute)


if __name__ == "__main__" and ARG[0] == "make":
    torch.set_num_threads(1); n = int(ARG[1]); x, r = sf.read(O / ARG[2] / f"{n}.wav"); assert r == R; print(n, ARG[3]); y = level(add(x, LINES[n][2], tuple(map(float, ARG[4:6])) if len(ARG) > 5 else None)); (O / ARG[3]).mkdir(exist_ok=True); sf.write(O / ARG[3] / f"{n}.wav", y, R, subtype="FLOAT"); print("  %.2f -> %.2f s" % (len(x) / R, len(y) / R))
elif __name__ == "__main__":  # page
    L = B / "listen/pauzy"; L.mkdir(parents=True, exist_ok=True); h = ""
    def clip(k, n):  # from .1 s before the voice, so that the versions start alike
        x, r = sf.read(O / k / f"{n}.wav"); assert r == R; x = level(x); m = R // 100; e = np.sqrt((x[:len(x) // m * m].reshape(-1, m) ** 2).mean(1)); a = max(int(np.argmax(e > e.max() * .05)) - 10, 0) * m; return x[a:]
    WHAT = {0: "Po „Hanka!” dłuższa przerwa.", 1: "Nowe ujęcia, koniec nie jest już ucięty. Krótki oddech po „tok”.", 2: "Zaznaczone „To, że…”.", 5: "Pełne zdanie. Wcześniej uciąłem słowo „Pogotowie”, dlatego pytanie nie miało sensu. Generator sam zrobił przed „Nie!” 1,4 s ciszy, wersje z pauzami ją skracają."}
    for i, n in enumerate((0, 1, 2, 5), 1):
        h += f"<h2>{i}. {LINES[n][2]}</h2><p class='c'>{WHAT[n]}</p>"
        for k, t in (("her", "aktorka"), ("v1b_sidon", "bez dodanych pauz"), ("p1_sidon", "pauzy typowe dla tej sztuki"), ("p2_sidon", "pauza wyraźniejsza")):
            if (O / k / f"{n}.wav").exists(): sf.write(L / f"{i}-{k}.wav", clip(k, n), R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Pauzy</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}.c{{opacity:.75}}audio{{width:100%}}</style><h1>Wersja 1 z pauzami</h1><p>Która pauza brzmi naturalnie?</p>{h}""")
