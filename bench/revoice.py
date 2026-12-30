"""The actor's own timbre put on the chosen, cleaned clips (vc_run.py on the card), and the judge which says whether each clip may be exchanged. Usage (venv/od, from bench/, DIRECT set as for the other steps):
revoice.py manifest PROJECT   -> learn/RUN/vc_in: every chosen clip x SEEDS, target = the actor's sample
revoice.py judge PROJECT K N  -> learn/RUN/voiced/judge-K.json: per try: like (voice_like.py, higher = closer), melody (correlation of the pitch curves), words (share of letters whisper hears wrong, lower = better), clear and r (gop.py: how sure an aligner is of every letter, near 0 = clear; and of r against l and w, higher = better; whisper is deaf to a foreign accent)
revoice.py choose PROJECT     -> learn/RUN/voiced/NAME.wav for the clips which gain; place() in scene_direct.py takes them from there. voice.json {"LINE": {"revoice": false}} forbids it."""
import json, os, re, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
_a = sys.argv[:]; B = Path(_a[2]).expanduser().resolve(); sys.argv = ["x", "x", str(B)]; import scene_full, direction
D = B / os.environ.get("DIRECT", "learn/run"); I, O, V = D / "vc_in", D / "vc_out", D / "voiced"; T = {int(t[0]): t for t in scene_full.T}; SEEDS = (0, 1, 2)
WORDS, MELODY, GAIN, CLEAR = .06, .6, .03, .5  # not more letters wrong than before by this much; the melody still the ordered one; closer to the actor by at least this; letters not less clear than before by more than CLEAR


def chosen(): C = json.load(open(D / "choice.json")); return {int(k): v for k, v in (C.get("llm") if "llm" in C else C).items()}
def target(who): return next(f for f in (B / f"targets/{who}.wav", B / f"out/{os.environ.get('NIGHT', 'run')}_in/ref/{who}.wav") if f.exists())
def text(k): return " ".join(T[int(j)][5] for j in getattr(direction, "GROUPS", {}).get(k, [str(k)]))


def manifest():
    [(I / x).mkdir(parents=True, exist_ok=True) for x in ("src", "ref")]; items = []
    for k, v in chosen().items():
        w = T[k][1]; n = v["clip"]; shutil.copy(D / f"clean/{n}.wav", I / f"src/{n}.wav")
        try: shutil.copy(target(w), I / f"ref/{w}.wav")
        except StopIteration: print(k, w, "has no sample: stays as it is"); continue
        items += [dict(src=f"src/{n}.wav", target=f"ref/{w}.wav", seed=s, out=f"{n}~{s}.wav") for s in SEEDS]
    json.dump(dict(items=items), open(I / "manifest.json", "w")); print(len(items), "conversions")


def curve(f):
    import parselmouth
    p = parselmouth.Sound(str(f)).convert_to_mono().to_pitch_ac(time_step=.01, pitch_floor=60., pitch_ceiling=450.); h = p.selected_array["frequency"]
    return np.interp(np.arange(0, p.duration, .01), p.xs(), np.where(h > 0, 12 * np.log2(np.maximum(h, 1)), np.nan))


def melody(a, b):
    m = min(len(a), len(b)); a, b = a[:m], b[:m]; k = ~np.isnan(a) & ~np.isnan(b); return round(float(np.corrcoef(a[k], b[k])[0, 1]), 2) if k.sum() > 15 and a[k].std() > .1 else None


def judge(i, n):
    import difflib; from faster_whisper import WhisperModel; from scipy.signal import resample_poly; from voice_like import like; from liveliness import live
    m = WhisperModel(os.environ.get("EAR", "small"), device="cpu", compute_type="int8", cpu_threads=2); q = lambda s: re.sub(r"[^\w ]", "", s.lower()).strip(); R = {}; V.mkdir(exist_ok=True)
    def wrong(f, t): x, r = sf.read(f, dtype="float32"); g = np.gcd(r, 16000); h = q(" ".join(s.text for s in m.transcribe(resample_poly(x if x.ndim == 1 else x.mean(1), 16000 // g, r // g).astype("float32"), language="pl", beam_size=5)[0])); return round(1 - difflib.SequenceMatcher(None, q(t), h, autojunk=False).ratio(), 3), h
    for k, v in list(sorted(chosen().items()))[i::n]:
        c = D / f"clean/{v['clip']}.wav"; a = curve(c); R[k] = {}
        for name, f in [("own", c)] + [(str(s), O / f"{v['clip']}~{s}.wav") for s in SEEDS]:
            if f.exists(): w, h = wrong(f, text(k)); s = like(B, T[k][1], f); R[k][name] = dict(like=s and s["like"], hz=s and s["hz"], melody=1. if name == "own" else melody(a, curve(f)), live=live(f), words=w, heard=h)
        print(k, {x: (y["like"], y["melody"], y["words"]) for x, y in R[k].items()}, flush=True)
    import gop; C = chosen(); G = gop.gop([(f"{k} {n}", D / f"clean/{C[k]['clip']}.wav" if n == "own" else O / f"{C[k]['clip']}~{n}.wav", text(k)) for k in R for n in R[k]])
    for q, g in G.items(): k, n = q.split(); R[int(k)][n] |= dict(clear=round(g["gop"], 2), r=round(float(np.mean([x[1] for x in g["r"]])), 1) if g["r"] else None)
    json.dump(R, open(V / f"judge-{i}.json", "w"), ensure_ascii=False, indent=1)


def choose():
    R = {}; [R.update(json.load(open(f))) for f in sorted(V.glob("judge-*.json"))]; C = chosen(); f = B / "voice.json"; no = json.load(open(f)) if f.exists() else {}; out = {}
    for f in V.glob("*.wav"): (V / "old").mkdir(exist_ok=True); shutil.move(f, V / "old" / f.name)
    for k, r in sorted(R.items(), key=lambda x: int(x[0])):
        own = r["own"]; ok = {s: x for s, x in r.items() if s != "own" and x["like"] is not None and x["words"] <= own["words"] + WORDS and (x["melody"] is None or x["melody"] >= MELODY) and x["like"] >= own["like"] + GAIN and x["clear"] >= own["clear"] - CLEAR}
        if no.get(k, {}).get("revoice") is False: ok = {}
        best = max(ok, key=lambda s: ok[s]["like"] + .15 * (ok[s]["melody"] or .7) - ok[s]["words"] + .1 * ok[s]["clear"], default=None); out[k] = dict(take=best, **{x: (own[x], ok[best][x]) if best else (own[x],) for x in ("like", "melody", "words", "live", "clear", "r")})
        if best: shutil.copy(O / f"{C[int(k)]['clip']}~{best}.wav", V / f"{C[int(k)]['clip']}.wav")
    json.dump(out, open(V / "chosen.json", "w"), indent=1); n = len(out); lim = lambda j: sum(x["like"][min(j, len(x["like"]) - 1)] >= .38 for x in out.values()); print(f"exchanged {sum(x['take'] is not None for x in out.values())} of {n}; at .38 or more: before {lim(0)}, after {lim(1)}; left as they were: {[k for k, x in out.items() if x['take'] is None]}")


if __name__ == "__main__": judge(int(_a[3]), int(_a[4])) if _a[1] == "judge" else globals()[_a[1]]()
