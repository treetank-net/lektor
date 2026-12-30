"""How big are the movements of melody and rhythm in natural Polish, and in our clips? No labels needed: per sentence the biggest stand-out of any word, against the actresses of Dulska and Rozmowy (Polish to Polish).
Usage (venv/od, from bench/): natural_size.py measure BENCH PART OF NAME=DIR ... (DIR/NNNN.wav or NNNN-*.wav, first scene) -> corpora/play/main/size-PART.json; NAME "plays" = the plays themselves (alignments from ear.py learn) | natural_size.py table BENCH"""
import json, sys, os
from pathlib import Path
import numpy as np
_a = sys.argv[:]; B = Path(_a[2] if len(_a) > 2 else "~/.cache/lektor-bench").expanduser(); sys.argv = ["x", "x", str(B)]; O = B / "corpora/play/main"
KEYS = {"top": "highest stressed vowel over the sentence's slope, st", "span": "highest to lowest vowel, st", "step": "biggest step between neighbouring vowels, st", "word": "widest movement inside one word, st", "second": "the widest word against the next widest, st", "long": "longest vowel against the middle one, times", "cons": "longest opening consonant against the middle one, times", "loud": "loudest vowel against the middle one, dB", "slope": "fall over the whole sentence, st", "wob": "movement inside a vowel, middle, st"}


def size(M, text):
    import parselmouth
    from auto_stress import Sound, nucleus, words_of
    from play_openers import VOW
    from waves import MED
    p = M.to_pitch_ac(time_step=.005, pitch_floor=75., pitch_ceiling=500.); f, r, t = p.selected_array["frequency"], p.selected_array["strength"], p.xs(); f = np.where(r > .5, f, 0); m = np.median(f[f > 0]); MED["X", 1] = float(m); W = words_of(text); S = Sound(M, "X", W); st = np.where(f > 0, 12 * np.log2(np.maximum(f, 1) / m), np.nan); st[abs(st) > 10] = np.nan
    V = [(S.t[a], S.t[max(b, a + 4)]) for a, b in S.vow]; Z = [st[(t >= a) & (t <= b)] for a, b in V]; Z = [z[~np.isnan(z)] for z in Z]; h = np.array([np.median(z) if len(z) > 3 else np.nan for z in Z]); x = np.array([a for a, _ in V]); ok = ~np.isnan(h)
    if ok.sum() < 5: return None
    q = np.polyfit(x[ok], h[ok], 1); e = h - np.polyval(q, x); main = [next((i for i, s in enumerate(S.syl) if s[0] == j and s[3] == nucleus(w)[0]), None) for j, w in enumerate(W)]; main = [i for i in main if i is not None and ok[i]]
    wide = sorted((np.ptp(np.percentile(v, [5, 95])) for j in range(len(W)) if len(v := np.concatenate([Z[i] for i, s in enumerate(S.syl) if s[0] == j] or [np.zeros(0)])) > 6), reverse=True); L = np.array([b - a for a, b in V]); D = [S.mid[(S.t >= a) & (S.t <= b)].max() for a, b in V]
    c = [max(V[i][0] - max(V[i - 1][1] if i else s[5], s[5] - .03), .02) / next(n for n, k in enumerate(s[2]) if k in VOW) for i, s in enumerate(S.syl) if s[2][0] not in VOW]
    hh = h[ok]; return dict(n=len(W), sec=float(V[-1][1] - V[0][0]), top=float(max(e[i] for i in main)) if main else np.nan, span=float(np.ptp(hh)), step=float(abs(np.diff(hh)).max()), word=float(wide[0]), second=float(wide[0] - wide[1]) if len(wide) > 1 else np.nan, long=float(L.max() / np.median(L)), cons=float(max(c) / np.median(c)), loud=float(max(D) - np.median(D)), slope=float(q[0] * (x[-1] - x[0])), wob=float(np.median([np.ptp(np.percentile(z, [10, 90])) for z in Z if len(z) > 5])))


def measure(n, k, A):
    import parselmouth, subprocess, torch; torch.set_num_threads(1); out = []
    for a in A:
        nm, d = a.split("=", 1)
        if nm == "plays":
            import main_word as m
            for play in ("dulska", "rozmowy"):
                src = {}
                for c, (S, g) in m.passages(play)[0].items():
                    for q, s in enumerate([s for s in S if id(s) in g]):
                        if q % k != n: continue
                        key = s[0]["act"]; f = src.get(key) or src.setdefault(key, next(f for d_ in ("dulska", "wl", "play") for f in (B / "corpora" / d_).rglob(m.F[play][key] + "*") if f.suffix in (".mp3", ".wav", ".ogg", ".flac"))); u, v = max(s[0]["t0"] - .08, 0), s[-1]["t1"] + .3
                        x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{u:.3f}", "-t", f"{v - u:.3f}", "-i", str(f), "-ac", "1", "-ar", "24000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).astype(float)
                        try: r = size(parselmouth.Sound(x, 24000.), " ".join(w["w"] for w in s))
                        except Exception: continue
                        if r: out.append(dict(set=play, id=f"{c}-{q}", **r))
        else:
            import scene_full; T = {int(t[0]): t[5] for t in scene_full.T}
            for q, f in enumerate(sorted((B / d).glob("[0-9]*.wav"))):
                i = int(f.name[:4])
                if q % k != n or i not in T or not 4 <= len(T[i].split()) <= 14: continue
                try: r = size(parselmouth.Sound(str(f)).convert_to_mono(), T[i])
                except Exception as e: print(f.name, repr(e)[:60]); continue
                if r: out.append(dict(set=nm, id=f.stem, **r))
    json.dump(out, open(O / f"size-{os.environ.get('TAG', 'x')}-{n}.json", "w")); print(n, len(out))


def table():
    D = [d for f in sorted(O.glob("size-*.json")) for d in json.load(open(f))]; N = list(dict.fromkeys(d["set"] for d in D)); print("middle [quarter, three quarters]; last: share of the plays' sentences with less than our middle (50 = the same)\n" + " " * 60 + "".join(f"{n:>22}" for n in N) + "\n" + f"{'sentences':60}" + "".join(f"{sum(d['set'] == n for d in D):>22}" for n in N)); base = {k: np.array([d[k] for d in D if d["set"] in ("dulska", "rozmowy")]) for k in KEYS}
    for k, w in KEYS.items():
        o = f"{w:60}"
        for n in N: v = np.array([d[k] for d in D if d["set"] == n], float); v = v[~np.isnan(v)]; a, b, c = np.percentile(v, [25, 50, 75]); o += f"{b:6.1f} [{a:4.1f} {c:4.1f}] {np.nanmean(base[k] < b) * 100:3.0f}  "
        print(o)


if __name__ == "__main__": table() if _a[1] == "table" else measure(int(_a[3]), int(_a[4]), _a[5:])
