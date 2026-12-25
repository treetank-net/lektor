"""The scene with the hand-made score (score_hand.py) put on our clips. Nothing here reads the actor.
Usage: scene_hand.py x BENCH clips K 4 (K = 0..3) | x BENCH one mix NAME (now, mine, other) | x BENCH page
mine = hills on the words of the score; other = hills of the same height on OTHER content words (control); now = the scene as it is.
A hill lifts the stressed vowel to a set height above the blue line; movement elsewhere is reduced to 0.6; a last unstressed syllable falls (or rises).
Lines the owner edited stay as they chose them, in all versions; their hills (10, 55, 56, 60) are in both mine and other."""
import json, shutil, sys
import numpy as np
import parselmouth
from parselmouth.praat import call
from abs_loop import words_of
from pl_syl import pl_syllables
from score_check import SMALL
from score_hand import S
from waves import B, MED, spans, wave
import scene_full
from scene_full import T
D, SRC = B / "learn/hand", B / "learn/one/pick"
TOP, END, GAIN, CAP = {1: 3., 2: 4.5, 3: 6.}, {1: 2., 2: 3., 3: 4.}, {1: 1., 2: 2., 3: 3.}, 7.  # by strength; st, st, dB, st
OWN = {5, 6, 7, 20, 27, 32, 38, 42, 48, 52, 54, 57, 59}
PICK = {10: "0010-hills", 55: "0055-ko-falls", 56: "0056-c-dramatic", 60: "0060-steeper"}
PLS = set("a i o u w z na do to się nie co jak że czy ten ta tym tu tam już no po za ja ty on ona go mu je jest z zza żeby bo albo inny ktoś nam nas cię ciebie byś by aż przed przez ze".split())
VOW = "aeiouyąęó"


def level(x, sr):
    h = int(.01 * sr); e = (x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1); return float(np.sqrt(e[e > e.max() * .01].mean()))


def nucleus(word):
    """index of the letter that carries the stress (last vowel of the last but one syllable), whether there is a syllable after it, start of the last syllable"""
    s = pl_syllables(word); k = max(len(s) - 2, 0); a = sum(map(len, s[:k])); v = [j for j, c in enumerate(s[k]) if c in VOW]
    return a + v[-1], len(s) > 1, sum(map(len, s[:-1]))


def quiet_ends(M, med):
    """Copy for measuring only: short bits of noise far above the voice, before its first or after its last real sound, are silenced
    (in line 3 a breath read as 371 Hz lifted the blue line by 17 st and made the accent on "światła" jump). -> copy, what was silenced"""
    p = M.to_pitch_ac(time_step=.005, pitch_floor=60, pitch_ceiling=600); x, f = p.xs(), p.selected_array["frequency"]; v = np.where(f > 0)[0]; A, cut = M.copy(), []
    if not len(v): return A, cut
    R = np.split(v, np.where(np.diff(v) > 2)[0] + 1); far = lambda r: len(r) < 24 and np.median(f[r]) > 2.8 * med and len(R) > 1
    while len(R) > 1 and far(R[-1]): r = R.pop(); A.values[0][M.xs() > x[R[-1][-1]] + .015] = 0; cut.append(("end", round(float(x[r[0]]), 2), int(np.median(f[r]))))
    while len(R) > 1 and far(R[0]): r = R.pop(0); A.values[0][M.xs() < x[R[0][0]] - .015] = 0; cut.append(("start", round(float(x[r[-1]]), 2), int(np.median(f[r]))))
    return A, cut


def render(M, who, text, hills, st, end, fn):
    wl = spans(M, " ".join(words_of(text)), "hand"); g0, c0, gap, _, b0 = wave(quiet_ends(M, MED[who, 1])[0], MED[who, 1], *wl, raw=text)[:5]; g = np.arange(0, M.xmax, .005)
    L, w = [], -1
    for ch, t, first in wl[1]:
        w += first
        if first: L.append([])
        L[w].append(t)
    W = words_of(text); assert len(W) == len(L), (W, len(L))
    c, b = np.interp(g, g0, c0), np.interp(g, g0, b0); keep, add, up = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
    for j, h in hills:
        n, more, _ = nucleus(W[j]); t = L[j][min(n, len(L[j]) - 1)]; half = .16
        u = np.where(abs(g - t) < half, .5 + .5 * np.cos(np.pi * (g - t) / half), 0); keep = np.maximum(keep, u)
        now = np.interp(t, g, c - b); add = np.maximum(add, u * max(0, h * TOP[st] - now)); up = np.maximum(up, u * h)
    d = -(1 - keep) * .4 * (c - b) + add  # elsewhere: own movement kept at 0.6
    n, more, last = nucleus(W[-1])
    if more:
        t0 = L[-1][min(last, len(L[-1]) - 1)]; y0 = np.interp(t0, g, c + d); y1 = b[np.searchsorted(g, min(g0[-1], M.xmax - .01))] + (END[st] if end == "rise" else -END[st]); k = g >= t0
        q = np.interp(g[k], [t0, g0[-1]], [y0, y1]) - c[k]; d[k] = np.maximum(d[k], q) if end == "rise" else np.minimum(d[k], q)
    d = np.convolve(np.pad(np.clip(d, -CAP, CAP), 4, "edge"), np.ones(9) / 9, "valid")
    m = call(M, "To Manipulation", .01, 70, 500); pt = call(m, "Extract pitch tier"); new = call("Create PitchTier", "n", 0, M.xmax)
    for k in range(1, call(pt, "Get number of points") + 1):
        x = call(pt, "Get time from index", k); call(new, "Add point", x, call(pt, "Get value at index", k) * 2 ** (np.interp(x, g, d) / 12))
    call([m, new], "Replace pitch tier"); s = call(m, "Get resynthesis (overlap-add)"); x = s.values[0] * 10 ** (np.interp(s.xs(), g, GAIN[st] * up) / 20)
    x *= level(M.values[0], M.sampling_frequency) / level(x, s.sampling_frequency)
    parselmouth.Sound(np.clip(x, -.99, .99), s.sampling_frequency).save(str(fn), "WAV"); return d


def clips(k, n):
    import torch; torch.set_num_threads(1)
    for v in ("now", "mine", "other"): (D / v).mkdir(parents=True, exist_ok=True)
    for t in T[k::n]:
        i = int(t[0]); f = f"{i:04d}.wav"
        for v in ("now", "mine", "other"): shutil.copy(SRC / f, D / v / f)
        if i in PICK:
            s = parselmouth.Sound(str(B / f"learn/owner/hills-20261224/{PICK[i]}.wav")).convert_to_mono(); o = parselmouth.Sound(str(SRC / f)); s.values[:] *= level(o.values[0], o.sampling_frequency) / level(s.values[0], s.sampling_frequency)
            for v in ("mine", "other"): s.save(str(D / v / f), "WAV")
            print(i, "owner's hills, length", round(o.xmax, 2), "->", round(s.xmax, 2)); continue
        if i in OWN and i != 5 or i not in S or i == 5: continue
        text, sc = t[5], dict(S[i][4]); M = parselmouth.Sound(str(SRC / f)).convert_to_mono()
        if i == 4: text += " Nie będzie nas w domu aż do północy."; sc |= S[5][4]  # one breath with line 5
        W = words_of(text); H = []
        for x, h in sc.items():
            w, _, q = x.partition("#"); H.append(([j for j, y in enumerate(W) if y == w][int(q or 0)], h))
        free = [j for j, y in enumerate(W) if y not in PLS and j not in [a for a, _ in H]]; rng = np.random.default_rng(i); rng.shuffle(free)
        hs = sorted([h for _, h in H], reverse=True); O = list(zip(free, hs))
        for v, hh in (("mine", H), ("other", O or H)):
            try: d = render(M, t[1], text, hh, S[i][3], S[i][5], D / v / f)
            except Exception as ex: print(i, v, "FAILED, left as is:", repr(ex)[:120]); continue
            print(i, v, [W[j] for j, _ in hh], "shift %.1f %.1f" % (d.min(), d.max()), "" if O else "(no other word: same as mine)")


def mix(v):
    shutil.copy(SRC / "times.json", D / v / "times.json"); scene_full.OUT, scene_full.ONE = f"learn/hand/mix/{v}", f"learn/hand/{v}"
    (B / scene_full.OUT).mkdir(parents=True, exist_ok=True); shutil.copy(B / "listen/cala/obraz.mp4", B / scene_full.OUT / "obraz.mp4"); scene_full.mix()


if __name__ == "__main__":
    clips(int(sys.argv[4]), int(sys.argv[5])) if sys.argv[3] == "clips" else mix(sys.argv[5])
