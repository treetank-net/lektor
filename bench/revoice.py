"""The actor's own timbre put on the chosen, cleaned clips (vc_run.py on the card), and the judge which says whether each clip may be exchanged. Usage (venv/od, from bench/, DIRECT set as for the other steps):
revoice.py targets PROJECT    -> targets/WHO.wav: about 11 s of the actor's most typical lines (his own voice, not cleaned: Sidon made it worse), targets/used.json: which lines, voice_like.py leaves them out of its reference
revoice.py manifest PROJECT   -> learn/RUN/vc_in: every chosen clip x TRIES
revoice.py judge PROJECT K N  -> learn/RUN/voiced/judge-K.json: per try: like (voice_like.py, higher = closer), melody (correlation of the pitch curves), words (share of letters whisper hears wrong, lower = better), clear and r (gop.py: how sure an aligner is of every letter, near 0 = clear; and of r against l and w, higher = better; whisper is deaf to a foreign accent)
revoice.py choose PROJECT     -> learn/RUN/voiced/NAME.wav for the clips which gain; place() in scene_direct.py takes them from there. voice.json {"LINE": {"revoice": false}} forbids it."""
import json, os, re, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
_a = sys.argv[:]; B = Path(_a[2]).expanduser().resolve(); sys.argv = ["x", "x", str(B)]; import scene_full, direction  # noqa
D = B / os.environ.get("DIRECT", "learn/run"); I, O, V = D / "vc_in", D / "vc_out", D / "voiced"; T = {int(t[0]): t for t in scene_full.T}; TRIES = dict(e=("long", 0), f=("long", 1), g=("long", 2), h=("now", 0)); SEED = dict(a=("long", 0), b=("now", 0), c=("long", 1), d=("now", 1))  # name: which sample of the actor, seed. TRIES = Chatterbox VC (vc_run.py): the owner, 2026-12-30 20:41, found it good by ear; keeps the melody better, ten times faster. SEED = Seed-VC (seed_run.py), nearer by the measure; tries of it are judged too when they are there
WORDS, MELODY, GAIN, CLEAR = .06, .6, .03, .5  # not more letters wrong than before by this much; the melody still the ordered one; closer to the actor by at least this; letters not less clear than before by more than CLEAR


def chosen(): C = json.load(open(D / "choice.json")); return {int(k): v for k, v in (C.get("llm") if "llm" in C else C).items()}
def text(k): return " ".join(T[int(j)][5] for j in getattr(direction, "GROUPS", {}).get(k, [str(k)]))


def targets():
    from voice_like import embed; from collections import defaultdict
    f = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; r = sf.info(f).samplerate; cut = lambda t: sf.read(f, start=int(max(t[2] - .04, 0) * r), stop=int((t[3] + .06) * r), dtype="float32")[0].mean(1); G = B / "targets"; G.mkdir(exist_ok=True); used = {}; A = defaultdict(list)
    for t in T.values(): t[4] and A[t[1]].append(t)
    for w, L in A.items():
        X = [(t, cut(t)) for t in L if t[3] - t[2] >= 1.5]; E = [embed(x, r) for _, x in X]
        if len(X) < 4: print(w, "too few long lines: no sample, the voice stays as the generator made it"); continue
        typical = lambda i: float(E[i] @ (m := np.mean([e for j, e in enumerate(E) if j != i], 0)) / np.linalg.norm(m)); O = sorted(range(len(X)), key=typical, reverse=True); n, u = 0., []
        for i in O:
            if n >= 10 or len(u) >= len(X) - 3: break
            u.append(i); n += len(X[i][1]) / r
        Y = [q for i in u for q in (X[i][1] * .08 / (np.sqrt((X[i][1] ** 2).mean()) + 1e-9), np.zeros(int(.15 * r), "float32"))][:-1]; y = np.concatenate(Y); sf.write(G / f"{w}.wav", .9 * y / abs(y).max(), r); used[w] = [X[i][0][0] for i in u]; print(w, "%.1f s of" % n, [(X[i][0][0], round(typical(i), 2)) for i in u])
    json.dump(used, open(G / "used.json", "w"))


def manifest():
    [(I / x).mkdir(parents=True, exist_ok=True) for x in ("src", "ref")]; items = []
    for k, v in chosen().items():
        w = T[k][1]; n = v["clip"]; S = {"long": B / f"targets/{w}.wav", "now": B / f"out/night_in/ref/{w}.wav"}
        if not S["long"].exists(): print(k, w, "has no sample: stays as it is"); continue
        shutil.copy(D / f"clean/{n}.wav", I / f"src/{n}.wav"); [shutil.copy(f, I / f"ref/{w}-{a}.wav") for a, f in S.items() if f.exists()]
        items += [dict(src=f"src/{n}.wav", target=f"ref/{w}-{a}.wav", seed=s, out=f"{n}~{x}.wav") for x, (a, s) in TRIES.items() if S[a].exists()]
    json.dump(dict(items=items), open(I / "manifest.json", "w")); print(len(items), "conversions")


def curve(f):
    import parselmouth
    p = parselmouth.Sound(str(f)).convert_to_mono().to_pitch_ac(time_step=.01, pitch_floor=60., pitch_ceiling=450.); h = p.selected_array["frequency"]
    return np.interp(np.arange(0, p.duration, .01), p.xs(), np.where(h > 0, 12 * np.log2(np.maximum(h, 1)), np.nan))


def melody(a, b):
    m = min(len(a), len(b)); a, b = a[:m], b[:m]; k = ~np.isnan(a) & ~np.isnan(b); return round(float(np.corrcoef(a[k], b[k])[0, 1]), 2) if k.sum() > 15 and a[k].std() > .1 else None


def judge(i, n):
    import difflib; from faster_whisper import WhisperModel; from scipy.signal import resample_poly; from voice_like import like; from liveliness import live; import clip_report
    m = WhisperModel(os.environ.get("EAR", "small"), device="cpu", compute_type="int8", cpu_threads=2); q = lambda s: re.sub(r"[^\w ]", "", s.lower()).strip(); R = {}; V.mkdir(exist_ok=True)
    def wrong(f, t): x, r = sf.read(f, dtype="float32"); g = np.gcd(r, 16000); h = q(" ".join(s.text for s in m.transcribe(resample_poly(x if x.ndim == 1 else x.mean(1), 16000 // g, r // g).astype("float32"), language="pl", beam_size=5)[0])); return round(1 - difflib.SequenceMatcher(None, q(t), h, autojunk=False).ratio(), 3), h
    for k, v in list(sorted(chosen().items()))[i::n]:
        c = D / f"clean/{v['clip']}.wav"; a = curve(c); R[k] = {}
        for name, f in [("own", c)] + [(str(s), O / f"{v['clip']}~{s}.wav") for s in TRIES | SEED]:
            if f.exists(): w, h = wrong(f, text(k)); s = like(B, T[k][1], f); R[k][name] = dict(like=s and s["like"], hz=s and s["hz"], melody=1. if name == "own" else melody(a, curve(f)), live=live(f), words=w, heard=h); q_ = clip_report.one(f, getattr(direction, "GROUPS", {}).get(k, [str(k)])); R[k][name] |= dict(wrong=q_["wrong"], said=clip_report.say(q_))  # the report is born with the clip, not when a page is made (the owner, 2026-12-30 20:36)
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
        fault = lambda x: sum(c * any(w.startswith(n) for w in x["wrong"]) for n, c in (("STRESS", .1), ("TEMPO", .06), ("HOLE", .06), ("FLAT", .05))); ok = {s: x for s, x in ok.items() if fault(x) <= fault(own) + .06}  # no new wrong stress for the sake of the voice
        best = max(ok, key=lambda s: ok[s]["like"] - fault(ok[s]) + .15 * (ok[s]["melody"] or .7) - ok[s]["words"] + .1 * ok[s]["clear"], default=None); out[k] = dict(take=best, **{x: (own[x], ok[best][x]) if best else (own[x],) for x in ("like", "melody", "words", "live", "clear", "r", "wrong")})
        if best: shutil.copy(O / f"{C[int(k)]['clip']}~{best}.wav", V / f"{C[int(k)]['clip']}.wav")
    (V / "report.txt").write_text("\n".join(f"== {k} {s}{' <- taken' if out[k]['take'] == s else ''}\n{x['said']}" for k, r in sorted(R.items(), key=lambda x: int(x[0])) for s, x in r.items())); json.dump(out, open(V / "chosen.json", "w"), ensure_ascii=False, indent=1); n = len(out); lim = lambda j: sum(x["like"][min(j, len(x["like"]) - 1)] >= .38 for x in out.values()); print(f"exchanged {sum(x['take'] is not None for x in out.values())} of {n}; at .38 or more: before {lim(0)}, after {lim(1)}; left as they were: {[k for k, x in out.items() if x['take'] is None]}")


if __name__ == "__main__": judge(int(_a[3]), int(_a[4])) if _a[1] == "judge" else globals()[_a[1]]()
