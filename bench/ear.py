"""An ear for Polish sentence stress, learned from an actress and not set by hand (2026-12-30). main_word.py showed on Dulska and Rozmowy: inside a phrase the carrying word has a long opening consonant, a wide movement of pitch INSIDE the word, a long vowel; standing high tells nothing. detect.py and direct.py had marked stress by height.
Here the same cues are read the way our tools read a clip (auto_stress.Sound: vowels from the spectrum), so the weights fit our own clips.
Usage (venv/od, from bench/): ear.py learn BENCH PART OF -> corpora/play/main/rows-PART.json | ear.py fit BENCH -> ear-weights.json (in bench/, only numbers) | ear.py check BENCH -> clips where the owner said which word he hears
heard(sound, text) -> {word: how much it stands out}: 0 = like the middle word of the clip, higher = more. Labels came from an LLM reading the text, so weights are as good as that; see notes/learning/ear.md."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; _a = sys.argv[:]
if __name__ == "__main__": sys.argv = ["x", "x", _a[2]]
NAMES = ["onset", "range", "long", "loud", "height", "slow", "pause"]
USUAL = dict(a=.085, e=.08, i=.07, o=.08, u=.07, y=.065, ą=.1, ę=.09, ó=.07)


def rows(S, W, f=None, t=None):  # one row a word; S = auto_stress.Sound; f, t = pitch, Hz, and its times
    from auto_stress import nucleus
    from play_openers import VOW
    V = [(S.t[a], S.t[max(b, a + 4)]) for a, b in S.vow]; X = np.full((len(W), len(NAMES)), np.nan); tt = np.array([a for a, _ in V]); hh = []
    st = np.where(f > 0, 12 * np.log2(np.maximum(f, 1) / np.median(f[f > 0])), np.nan); st[abs(st) > 12] = np.nan
    for a, b in V: z = st[(t >= a) & (t <= b)]; z = z[~np.isnan(z)]; hh.append(np.median(z) if len(z) > 2 else np.nan)
    hh = np.array(hh); ok = ~np.isnan(hh); base = np.polyval(np.polyfit(tt[ok], hh[ok], 1), tt) if ok.sum() > 3 else np.full(len(tt), np.nanmedian(hh) if ok.any() else 0.)
    for j, w in enumerate(W):
        o = [i for i, r in enumerate(S.syl) if r[0] == j]
        if not o: continue
        i = next((i for i in o if S.syl[i][3] == nucleus(w)[0]), o[0]); a, b = V[i]; y = S.syl[i][2]; c = [q for q, k in enumerate(y) if k in VOW][0]; before = max(V[i - 1][1] if i else S.syl[i][5], S.syl[i][5] - .03); first, last = S.syl[o[0]][5], V[o[-1]][1]
        z = st[(t >= first) & (t <= last)]; z = z[~np.isnan(z)]; nx = next((r[5] for r in S.syl if r[0] == j + 1), None); g = (S.t >= a) & (S.t <= b)
        X[j] = [np.log2(np.clip(a - before, .02, .4) / (.07 * c)) if c else 0., np.ptp(np.percentile(z, [10, 90])) / 6 if len(z) > 5 else np.nan, np.log2((b - a) / USUAL.get(y[c], .08)), S.mid[g].max() / 6 if g.any() else np.nan, (hh[i] - base[i]) / 3, np.log2(max(last - first, .05) / len(w) / .075), min(max(nx - last, 0), .5) * 3 if nx else np.nan]
    m = np.nanmedian(X, 0); return np.clip(np.where(np.isnan(X), 0, X - np.where(np.isnan(m), 0, m)), -4, 4)


def look(M, text):  # praat sound + text -> words, rows
    import parselmouth
    from auto_stress import Sound, words_of
    from waves import MED
    p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); f, r, t = p.selected_array["frequency"], p.selected_array["strength"], p.xs(); f = np.where(r > .5, f, 0); MED["X", 1] = float(np.median(f[f > 0])); W = words_of(text); return W, rows(Sound(M, "X", W), W, f, t)


def heard(M, text, seen=None):
    W, X = seen or look(M, text); from_ = json.load(open(HERE / "ear-weights.json")); u = X @ np.array(from_["w"]); return {(w if W.count(w) == 1 else f"{w}#{j}"): round(float(v), 2) for j, (w, v) in enumerate(zip(W, u))}


def function(w):
    from play_model import FUNC
    return w in FUNC


def learn(B, n, k):
    import parselmouth, soundfile as sf, subprocess, torch; torch.set_num_threads(1)
    import main_word as m
    out = []; src = {}
    for play in ("dulska", "rozmowy"):
        P, _ = m.passages(play)
        for c, (S, g) in P.items():
            R = json.load(open(m.O / f"{c}-sonnet.json"))
            for q, s in enumerate([s for s in S if id(s) in g]):
                if (q % k) != n: continue
                f = src.setdefault((play, s[0]["act"]), None) or src.update({(play, s[0]["act"]): next(f for d in ("dulska", "wl", "play") for f in (B / "corpora" / d).rglob(m.F[play][s[0]["act"]] + "*") if f.suffix in (".mp3", ".wav", ".ogg", ".flac"))}) or src[play, s[0]["act"]]; a, b = max(s[0]["t0"] - .08, 0), s[-1]["t1"] + .3
                x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(f), "-ac", "1", "-ar", "24000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).astype(float)
                try: W, X = look(parselmouth.Sound(x, 24000.), " ".join(w["w"] for w in s))
                except Exception as e: print("skipped", q, repr(e)[:80]); continue
                if len(W) == len(s): out.append(dict(chunk=c, play=play, act=s[0]["act"], W=W, X=X.tolist(), y=int(R[str(q)][0]) - 1, mark=[bool(w["mark"]) for w in s]))
    json.dump(out, open(m.O / f"rows-{n}.json", "w")); print(n, len(out))


def fit(B):
    from main_word import O, fit as soft
    D = [d for f in sorted(O.glob("rows-*.json")) for d in json.load(open(f))]; I = []
    for d in D:
        n = len(d["W"]); k = np.array([not function(w) and not d["mark"][j] and j < n - 1 for j, w in enumerate(d["W"])]); X = np.array(d["X"]); d["all"] = np.array([not function(w) for w in d["W"]])
        if 0 <= d["y"] < n and k[d["y"]] and k.sum() > 1: Z = X[k]; I.append((d, Z - np.median(Z, 0), int(np.cumsum(k)[d["y"]] - 1)))
    print(len(D), "sentences,", len(I), "with the carrying word inside a phrase"); hand = np.array([0, 0, 1, 1, 1, 0, 0.]); r = np.random.default_rng(0)
    def score(nm, pick): h = np.array([np.argmax(pick(d, X)) == y for d, X, y in I], float); q = [h[r.integers(0, len(h), len(h))].mean() for _ in range(500)]; print(f"{nm:36} {h.mean():.2f} [{np.percentile(q, 2.5):.2f} {np.percentile(q, 97.5):.2f}]")
    print("chance", round(float(np.mean([1 / len(X) for _, X, _ in I])), 2)); score("height + length + loudness, by hand", lambda d, X: X @ hand)
    for i, c in enumerate(NAMES): score("only " + c, lambda d, X: X[:, i])
    key = lambda d: (d["play"], d["act"]); M = {k: soft([(X, y, 1.) for d, X, y in I if key(d) != k], 2.) for k in {key(d) for d, _, _ in I}}; score("learned on the other acts and play", lambda d, X: X @ M[key(d)])
    w = soft([(X, y, 1.) for _, X, y in I], 2.); q = np.array([soft([(I[i][1], I[i][2], 1.) for i in r.integers(0, len(I), len(I))], 2.) for _ in range(200)]); print({c: (round(float(a), 2), round(float(l), 2), round(float(h), 2)) for c, a, l, h in zip(NAMES, w, *np.percentile(q, [2.5, 97.5], 0))}); json.dump(dict(names=NAMES, w=[round(float(v), 3) for v in w]), open(HERE / "ear-weights.json", "w"))


SAID = [("0000-gold", "powinna"), ("0028-auto-round1", "siebie"), ("0028-auto-round4", "siebie"), ("0031-auto-round1", "kupę"), ("0031-auto-round4", "kupę"), ("0037-auto-round1", "sam"), ("0037-auto-round2", "ile"), ("0037-auto-round4", "ile|razy"), ("0039-39-auto-as-heard", "kościele"), ("0039-auto", "modlić"), ("0041-auto-round2", "sensu"), ("0041-auto-round3", "sensu"), ("0044-gold", "wściekł"), ("0053-okropny-en-4b", "okropny"), ("0040-auto", "dawno"), ("0004-auto", "trzy")]  # from verdicts.jsonl: the word the owner said he hears stressed


def check(B):
    import parselmouth, scene_full, torch; from detect import describe; torch.set_num_threads(1); T = {int(t[0]): t[5] for t in scene_full.T}; r = [0, 0, 0, 0]
    for f, w in SAID:
        M = parselmouth.Sound(str(B / f"learn/verdicts/{f}.wav")).convert_to_mono(); t = T[int(f[:4])]; h = heard(M, t); a = sorted((k for k in h if not function(k.split("#")[0])), key=lambda k: -h[k]); d = describe(M, t); b = [d["words"][j] for j in np.argsort(-np.array(d["out"])) if d["out"][j] > -9]; ok = w.split("|"); r = [r[0] + (a[0] in ok), r[1] + bool({*a[:2]} & {*ok}), r[2] + (b[0] in ok), r[3] + bool({*b[:2]} & {*ok})]; print(f"{f:24} the owner: {w:10} the ear: {a[:3]} | detect.py: {b[:3]}")
    print(f"first word right: the ear {r[0]}, detect.py {r[2]} of {len(SAID)}; among the first two: {r[1]}, {r[3]}")


if __name__ == "__main__":
    B = Path(_a[2]).expanduser(); learn(B, *map(int, _a[3:5])) if _a[1] == "learn" else fit(B) if _a[1] == "fit" else check(B)
