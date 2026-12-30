"""Does a voice changer bring our clips closer to the actor, and what does it cost? Usage (venv/od, from bench/): vc_check.py simple BENCH | table BENCH DIR... | words BENCH OUT.json DIR...
learn/vc/src/NNN.wav = our clips after melody and Sidon; learn/vc/NAME/NNN.wav = the same after a changer. like: voice_like.py, higher = closer (himself in another language about .53, somebody else .19).
melody: correlation of the pitch curves with src, and the middle difference in st. words: share of letters whisper hears wrong, lower = better."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
_a = sys.argv[:]; B = Path(_a[2]).expanduser(); W = B / "learn/vc"; sys.argv = ["x", "x", str(B)]


def curve(f):
    import parselmouth
    p = parselmouth.Sound(str(f)).convert_to_mono().to_pitch_ac(time_step=.01, pitch_floor=60., pitch_ceiling=400.); h = p.selected_array["frequency"]; return np.interp(np.arange(0, p.duration, .01), p.xs(), np.where(h > 0, 12 * np.log2(np.maximum(h, 1)), np.nan))


def simple():  # Praat, no model: the voice raised to the actor's usual height; and besides that a shorter or longer vocal tract
    import parselmouth; from parselmouth.praat import call; from voice_like import hz
    goal = hz(W / "target/S1.wav"); H = {f.name: hz(f) for f in (W / "src").glob("*.wav")}; up = goal / np.median([h for h in H.values() if h]); print("the actor %.0f Hz, ours %.0f Hz, all clips x %.2f" % (goal, goal / up, up))
    for name, tract, p in (("height", 1., up), ("tract094", .94, up), ("tract106", 1.06, up), ("tract112", 1.12, up)):
        (W / name).mkdir(exist_ok=True)
        for f in (W / "src").glob("*.wav"): s = parselmouth.Sound(str(f)).convert_to_mono(); y = call(s, "Change gender", 60, 400, tract, H[f.name] * p, 1., 1.); sf.write(W / name / f.name, y.values[0], int(y.sampling_frequency))


def table(N):
    import scene_full; from voice_like import like; WHO = {int(t[0]): t[1] for t in scene_full.T}
    for n in N:
        L, C, D = [], [], []
        for f in sorted((W / n).glob("*.wav")):
            L.append(like(B, WHO[int(f.stem)], f)["like"]); a, b = curve(W / "src" / f.name), curve(f); m = min(len(a), len(b)); a, b = a[:m], b[:m]; k = ~np.isnan(a) & ~np.isnan(b)
            if k.sum() > 20: C.append(np.corrcoef(a[k], b[k])[0, 1]); D.append(np.median(b[k] - a[k]))
        print(f"{n:10} {len(L):2} clips, like the actor {np.mean(L):.2f} {L}, melody kept {np.median(C):.2f}, moved {np.median(D):+.1f} st")


def words(o, N):
    import re, scene_full, difflib; from faster_whisper import WhisperModel
    T = {int(t[0]): t[5] for t in scene_full.T}; m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=4); q = lambda s: re.sub(r"[^\w ]", "", s.lower()); R = {}
    def wav(f): from scipy.signal import resample_poly; x, r = sf.read(f, dtype="float32"); g = np.gcd(r, 16000); return resample_poly(x if x.ndim == 1 else x.mean(1), 16000 // g, r // g).astype("float32")
    for n in N:
        for f in sorted((W / n).glob("*.wav")): h = q(" ".join(s.text for s in m.transcribe(wav(f), language="pl", beam_size=5)[0])).strip(); t = q(T[int(f.stem)]); R[f"{n}/{f.stem}"] = (round(1 - difflib.SequenceMatcher(None, t, h, autojunk=False).ratio(), 3), h, t)
        print(n, "letters wrong %.3f" % np.mean([v[0] for k, v in R.items() if k.startswith(n + "/")]))
    json.dump(R, open(o, "w"), ensure_ascii=False, indent=1)


def full(N):  # every way on the same lines: voice, melody, letters (gop.py: near 0 = clear, r higher = clearer), liveliness; per actor
    import scene_full, gop; from voice_like import like; from liveliness import live
    T = {int(t[0]): t for t in scene_full.T}; F = sorted(set.intersection(*({f.name for f in (W / n).glob("*.wav")} for n in N))); G = gop.gop([(f"{n}/{f}", W / n / f, T[int(f[:-4])][5]) for n in N for f in F]); R = {}
    for w in ("S1", "S0"):
        Q = [f for f in F if T[int(f[:-4])][1] == w]; print(w, len(Q), "lines")
        for n in N:
            L, C, D, r = [], [], [], [x[1] for f in Q for x in G[f"{n}/{f}"]["r"]]
            for f in Q:
                L.append(like(B, w, W / n / f)["like"]); a, b = curve(W / "src" / f), curve(W / n / f); m = min(len(a), len(b)); a, b = a[:m], b[:m]; k = ~np.isnan(a) & ~np.isnan(b)
                if k.sum() > 20: C.append(np.corrcoef(a[k], b[k])[0, 1]); D.append(np.median(b[k] - a[k]))
            g = [G[f"{n}/{f}"]["gop"] for f in Q]; R[f"{w}/{n}"] = dict(zip([f[:-4] for f in Q], zip(L, g))); print(f"  {n:8} voice {np.mean(L):.2f}, at .38: {sum(x >= .38 for x in L):2}  melody kept {np.median(C):.2f} ({np.median(D):+.1f} st)  letters {np.mean(g):.2f} (unclear under -.5: {sum(x < -.5 for x in g)})  r {np.mean(r):.1f}  lively {np.median([live(W / n / f) or 0 for f in Q]):.1f} st", flush=True)
    json.dump(R, open(W / "full.json", "w"), indent=1)


if __name__ == "__main__":
    if _a[1] == "simple": simple()
    elif _a[1] == "full": full(_a[3:])
    elif _a[1] == "table": table(_a[3:])
    else: words(_a[3], _a[4:])
