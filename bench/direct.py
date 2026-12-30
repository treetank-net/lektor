"""The director's pass over raw takes: change the melody so that every sentence does what direction.py asks, choose the take AFTER the change, clean later.
Usage: (venv/od, from bench/) x BENCH take RAW.wav KEY TEXT -> learn/direct/{llm,plain}/KEY/TAKE-g.wav (float) + TAKE.json with the marks of every version | all K N -> part K of N of all takes | choose
A target is written for the syllables that matter (main word, what follows it, last word), the rest keeps the generator's own melody. g = how much of the way to the target we go: 0 (untouched), .6, 1. A shift is never over 7 st. One pass (repair_film.perform).
Two marks, never mixed into one before the choice (U2): clean = pitch jump, climb, stretched vowel, cut end of the RAW take, and what our own change broke (blur of the voice against the raw take; saw = how jagged the pitch curve became, U4); fit = does the sentence do what was asked.
choice = fit * clean - .15 * (mean shift / 7). All limits are set by hand and NOT checked against the owner's ear (U1, U5)."""
import json, os, sys
from pathlib import Path
A = sys.argv[3:]; B = Path(sys.argv[2]).expanduser(); sys.argv = [*sys.argv[:3], "none"]
import numpy as np, parselmouth, soundfile as sf, torch
from scipy.interpolate import PchipInterpolator
from scipy.signal import resample_poly
import direction, melodies
from auto_stress import Sound, nucleus, words_of
from command import plan as order_plan, reach, track
from detect import describe
from parselmouth.praat import call
from repair_film import R, level, perform, swings
D = B / os.environ.get("DIRECT", "learn/direct"); G = (0., .6, 1., 2., 3.); ONSET = float(os.environ.get("ONSET", 1.35)); SWELL = float(os.environ.get("SWELL", 1.3));  # SWELL: the generator's own melody moves less than an actress does (natural_size.py: 6 st against 9 to 10 in a sentence), so what no goal touches is widened
soft = lambda v, bad, good: float(np.clip((v - bad) / (good - bad), 0, 1))


def pulses(x):  # moments of the voice's vibrations. repair_own.pulses starts at 100 Hz (made for the actress): under it Johnny's voice (85-100 Hz) had no marks or marks of noise at 500 Hz, and the correction did nothing or halved the tone
    _, h = track(x); m = float(np.median(h[h > 0])); s = parselmouth.Sound(x, float(R)); p = s.to_pitch_ac(time_step=.005, pitch_floor=max(m / 2, 62.), pitch_ceiling=min(m * 2.2, 600.)); q = call([s, p], "To PointProcess (cc)"); return np.array([call(q, "Get time from index", i + 1) for i in range(call(q, "Get number of points"))]), None


class Part:  # one sentence of a clip, seen as if it stood alone
    def __init__(s, S, W, a, b): s.W = W[a:b]; s.q = [i for i, r in enumerate(S.syl) if a <= r[0] < b]; s.syl = [(S.syl[i][0] - a, *S.syl[i][1:]) for i in s.q]
    def of(s, w): j = s.W.index(w); o = [i for i, r in enumerate(s.syl) if r[0] == j]; return next((i for i in o if s.syl[i][3] == nucleus(w)[0]), o[0]), o[-1]


def target(P, d):  # per syllable: heights against the middle of the sentence, None = the generator's own
    n = len(P.syl); T = [None] * n; L = d["lift"]; k, l = P.of(d["main"]); z, e = P.of(P.W[-1])
    if d.get("melody"): c = d.get("strength", 1.); return [("move", t[1] * c) if isinstance(t, tuple) else [v * c for v in t] for t in melodies.shape(d["melody"], P, k, l)]
    if n == 1: return [[L - 3, L, 2.] if d["kind"] == "order" else [-3., -1., 5.] if d["kind"] == "ask" else [2., 1., -5.]]
    if d["kind"] == "order": return order_plan(P, P.W, d["verbs"], "keep")
    if d["kind"] == "call":
        T[z] = [L - 1, L, L - 1.5]
        if e != z: T[e] = [L - 4, -1., -4.]
        return T
    if d["kind"] == "ask":
        if d["main"] != P.W[-1]: T[k] = [L - 2, L - 1]
        if z == e: T[e] = [-3., -2., 5.]
        else:
            T[z] = [-2., -3.]; T[e] = [-1., 2., 5.5]
            for i in range(z + 1, e): T[i] = [-2.5]
        return T
    if k >= z:  # the stress is on the last word
        T[k] = [L, L + .5, -2., -6.] if k == e else [L - 1, L, L - 4]
        for i in range(k + 1, e): T[i] = [-3.]
        if e != k: T[e] = [-4., -6., -7.5]
        if k: T[k - 1] = [-1.]
        return T
    T[k] = [L - 2, L, L - .5]
    if l != k: T[l] = [L - 4, -1.]
    T[z] = [-1., -5.] if z == e else [0., -1.5]
    if e != z: T[e] = [-4., -6., -7.]
    return T


def opening(S, E, q):  # the consonants which open syllable q: their span, s; of a stop only the closed part, its burst is not doubled
    y = S.syl[q][2]; n = next(i for i, c in enumerate(y) if c in "aeiouyąęó"); b = E[q][0]; a = max(S.syl[q][5], E[q - 1][1] if q else 0.)
    if not n or b - a < .03: return None
    return (a, a + .55 * (b - a)) if y[0] in "pktbdgcć" else (a, b - .01)


def heights(t, h, span, mid):  # start, highest, end of a syllable against the middle; None without a voice
    z = h[(t >= span[0]) & (t <= span[1])]; z = z[z > 0]
    if len(z) < 4: return None
    z = 12 * np.log2(z) - mid; n = max(len(z) // 4, 1); return float(np.median(z[:n])), float(np.percentile(z, 90)), float(np.median(z[-n:]))


def fits(P, d, H):  # does the sentence do what was asked? the marks and their reasons
    k, l = P.of(d["main"]); z, e = P.of(P.W[-1]); n = len(H); m = {}; V = [i for i in range(n) if H[i]]
    if H[e] and n > 1 and not d.get("melody"):
        if d["kind"] == "ask": low = min(v for i in (z, e) if H[i] for v in H[i]); m["koniec idzie w górę"] = soft(H[e][2] - low, 0, 4)
        else: m["koniec najniżej"] = soft(min([min(H[i]) for i in V if i != e], default=0) - H[e][2], -4, 0); m["ostatnia sylaba opada"] = soft(H[e][0] - H[e][2], -2, 1)
    elif H[e] and not d.get("melody"): m["opada" if d["kind"] != "ask" else "idzie w górę"] = soft((H[e][1] - H[e][2]) if d["kind"] != "ask" else H[e][2] - H[e][0], 0, 3)
    if d.get("melody"): return m  # an ordered melody is marked by `obey` only
    if n > 1 and not H[k] and d["kind"] != "ask": m[f"akcent na „{d['main']}”"] = .3  # no voice to measure in the stressed vowel: a doubt, not a silent pass
    if n > 1 and H[k] and d["kind"] != "ask": m[f"akcent na „{d['main']}”"] = soft(H[k][1] - max([H[i][1] for i in V if P.syl[i][0] != P.syl[k][0]], default=-5), -4, 0)
    return m


def saw(t, h):  # how jagged the pitch curve is: 95th percentile of its second difference, st per (5 ms)^2
    s = np.where(h > 0, 12 * np.log2(np.maximum(h, 1)), np.nan); d = abs(s[2:] - 2 * s[1:-1] + s[:-2]); d = d[~np.isnan(d)]; return float(np.percentile(d, 95)) if len(d) else 0.


def take(raw, key, text, goals_=None, G=G):  # goals_ = {name: goals}, instead of the two directors
    sys.argv = [*sys.argv[:3], "0", "1"]; import defects
    from director import cut
    from sidon_check import compare
    raw = Path(raw); x, sr = sf.read(raw); x = level(resample_poly(x, R, sr)); base = D / f"level/{raw.stem}.wav"; base.parent.mkdir(parents=True, exist_ok=True); sf.write(base, x, R, subtype="FLOAT"); M = parselmouth.Sound(x, float(R)); describe(M, text); W = words_of(text); S = Sound(M, "X", W); t, h = track(x); st = 12 * np.log2(np.maximum(h, 1)); E = reach(S, t, h); m = defects.measure(raw, text); clean0 = dict(jump=soft(m["jump"][0], 10, 5), climb=soft(m["climb"][0], 14, 8), long=soft(m["long"][0], 5, 2.6), end=0. if cut(raw) else 1.)
    _, c, per, _ = swings(x, pulses(x)[0]); u, i = np.unique(c, return_index=True); out = dict(take=raw.stem, key=key, raw=dict(jump=m["jump"], climb=m["climb"], long=m["long"], cut=bool(cut(raw)), saw=round(saw(t, h), 3)), versions=[]); n = 0; bounds = []
    for q in direction.split(text): w = len(words_of(q)); bounds.append((n, n + w)); n += w
    for who, goals in (goals_.items() if goals_ else (("llm", direction.LLM[key]), *([("other", direction.OTHER[key])] if key in direction.OTHER else [] if os.environ.get("SCRIPT") else [("plain", direction.plain(text))]))):
        P = [Part(S, W, a, b) for a, b in bounds]; mids = []
        for p in P: a, b = E[p.q[0]][0], E[p.q[-1]][1]; z = st[(t >= a) & (t <= b) & (h > 0)]; mids.append(float(np.median(z)) if len(z) else float(np.median(st[h > 0])))
        done = False
        for G_ in G:  # 2, 3 = a complaint answered: the whole way to a higher target, words which beat the stressed one pressed down, its vowel longer; 3 only when 2 was not enough
            if done: break
            g = min(G_, 1.); hard = max(G_ - 1, 0)
            if g == 0 and who == "other": pass
            X, Y, moved, gain, seg = [], [], [], [], []
            for p, d, mid in zip(P, goals, mids):
                if hard: d = dict(d, lift=max(d["lift"], 4. + hard), long=max(d["long"], 1.3), loud=max(d["loud"], 1. + hard))
                T = target(p, d); k, _ = p.of(d["main"]); sv = [st[(t >= E[q][0]) & (t <= E[q][1]) & (h > 0)] for q in p.q]; sv = [float(np.median(v)) for v in sv if len(v) > 3]; swell = float(np.clip(9. / max(np.ptp(sv), 1.), 1., d.get("swell", SWELL))) if len(sv) > 3 else 1.; hard_ = hard if d["kind"] == "say" and len(p.syl) > 1 else 0; low = lambda j: d["lift"] - (1. if j < k else 2.) - hard_  # how high another word may go
                for j, (q, T_) in enumerate(zip(p.q, T)):
                    a, b = E[q]; v = (t >= a) & (t <= b) & (h > 0)
                    if hard_ and T_ is None and p.syl[j][0] != p.syl[k][0] and v.sum() >= 3:
                        over = min(max(float(np.percentile(st[v], 90)) - mid - low(j), 0.), 7.)
                        if over: X += list(t[v]); Y += list(st[v] - over + d["shift"]); moved.append(over); continue
                    if isinstance(T_, tuple): X += list(t[v]); go = np.clip(mid + d["shift"] + T_[1] - np.median(st[v]), -7, 7) * g if v.any() else 0.; Y += list(st[v] + go); moved.append(abs(float(go))); continue
                    if d.get("melody") and j == len(T) - 1 and j != k and (el := melodies.PACK[d["melody"]].get("end_long", 1.)) > 1: seg.append((a, b, 1 + (el - 1) * g))
                    if T_ is None or v.sum() < 8:  # too short a voice to bend: it came out deeper, not higher ("czy", 6 frames)
                        X += list(t[v]); Y += list(st[v] + g * (d["shift"] + np.clip((swell - 1) * (st[v] - mid), -3, 3))); continue
                    s = np.linspace(a, b, 7); own = np.interp(s, t[v], np.convolve(np.pad(st[v], 2, "edge"), np.ones(5) / 5, "valid")); want = mid + d["shift"] + np.interp(np.linspace(0, 1, 7), np.linspace(0, 1, len(T_)) if len(T_) > 1 else [.5], T_); go = np.clip(want - own, -7, 7) * g; X += list(s); Y += list(own + go); moved.append(float(abs(go).mean()))
                    if j == k and d["long"] > 1 and b - a > .04: seg.append((a, b, 1 + (min(max(d["long"], min(.12 + .02 * hard_, 2. * (b - a)) / (b - a)) if hard_ else d["long"], max(1., .3 / (b - a))) - 1) * g))  # no vowel over .3 s by our hand
                    if j == k and (on := d.get("onset", ONSET)) > 1 and (c := opening(S, E, q)): seg.append((*c, min(1 + (on - 1) * g + .1 * hard, max(1., .24 / (c[1] - c[0])))))
                    if d["kind"] == "ask" and j == len(T) - 1 and j != k: seg.append((a, b, 1 + (min(1.8, max(1., .2 / (b - a))) - 1) * g))  # a rise needs time: in 80 ms it is not heard as one
                    if j == k and d["loud"]: gain.append((a, b, d["loud"] * g))
            f = D / f"{who}/{raw.stem}-{G_}.wav"; f.parent.mkdir(parents=True, exist_ok=True); src, dst = [0], [0]
            if g:
                o = np.argsort(X, kind="stable"); X, Y = np.array(X)[o], np.array(Y)[o]; keep = np.r_[True, np.diff(X) > .002]; F = PchipInterpolator(X[keep], Y[keep]); y = x.copy(); s = np.arange(len(x)) / R
                for a, b, v in gain: y = y * 10 ** (np.interp(s, [a - .03, a, b, b + .03], [0, 1, 1, 0]) * v / 20)
                for a, b, v in sorted(seg): a, b = int(a * R), int(b * R); dst += [dst[-1] + a - src[-1]]; dst += [dst[-1] + int((b - a) * v)]; src += [a, b]
                dst.append(dst[-1] + len(x) - src[-1]); src.append(len(x)); back = lambda o: np.interp(o * R, dst, src) / R; lo, hi = X[keep][0], X[keep][-1]; y = level(perform(y, u, per[i], np.array(src), np.array(dst), lambda o: 2 ** (float(F(np.clip(back(o), lo, hi))) / 12), []))
            else: y = x; src, dst = [0, len(x)], [0, len(x)]
            sf.write(f, y, R, subtype="FLOAT"); t2, h2 = track(y); new = lambda v: float(np.interp(v * R, src, dst)) / R; marks = {}; tell = []
            for j, (p, d) in enumerate(zip(P, goals)):
                a, b = new(E[p.q[0]][0]), new(E[p.q[-1]][1]); z = h2[(t2 >= a) & (t2 <= b)]; z = z[z > 0]; mid = float(np.median(12 * np.log2(z))) if len(z) else 0.; H = [heights(t2, h2, (new(E[q][0]), new(E[q][1])), mid) for q in p.q]; marks |= {f"{j + 1}. {k}": round(v, 2) for k, v in fits(p, d, H).items()}; tell.append(" ".join(f"{r[2]}({'%+.0f>%+.0f>%+.0f' % v if v else '?'})" for r, v in zip(p.syl, H)))
            blur = 0.
            if g: z = np.nan_to_num(compare(base, f)[0]["blur"]); z = np.array([z[max(q - 1, 0):q + 2].min() for q in range(len(z))]); blur = float(np.percentile(z, 99))
            obey = 0.
            if g: z = h2 > 0; e = abs(12 * np.log2(h2[z]) - F(np.clip(back(t2[z]), lo, hi))); near = np.array([abs(X[keep] - q).min() < .03 for q in back(t2[z])]); obey = float(np.mean(e[near] > 2)) if near.any() else 1.
            s = saw(t2, h2); clean = clean0 | dict(blur=soft(blur, .5, .2), saw=soft(s - out["raw"]["saw"], .6, .15), obey=soft(obey, .4, .1)); w = list(marks.values()) or [.5]; fit = .6 * min(w) + .4 * sum(w) / len(w); change = float(np.mean(moved)) if moved else 0.; c_ = min(clean.values()); out["versions"].append(dict(who=who, g=G_, file=str(f), fit=round(fit, 3), clean=round(c_, 3), change=round(change, 2), blur=round(blur, 2), saw=round(s, 3), obey=round(obey, 3), marks=marks, cleans={k: round(v, 2) for k, v in clean.items()}, melody=tell, cuts=[round(new((E[a.q[-1]][1] + E[b.q[0]][0]) / 2), 3) for a, b in zip(P, P[1:])], total=round(fit * (.1 + .9 * c_) - .15 * change / 7, 3)))
            done = G_ >= 1 and all(v >= .6 for m_, v in marks.items() if "akcent" in m_)  # nothing left to complain about
    if not goals_: (D / f"takes/{raw.stem}.json").write_text(json.dumps(out, ensure_ascii=False))
    return out


def takes():
    if os.environ.get("SCRIPT"):  # only takes in which whisper understood the words as well as in the line's best take, at most eight a line
        N = os.environ["NIGHT"]; said = {q["f"]: q["said"] for p in (B / f"out/{N}_scene").glob("words-*.jsonl") for q in map(json.loads, open(p))}; by = {}
        for f in sorted((B / f"out/{N}_out").glob("*.wav")):
            if f.name in said: by.setdefault(int(f.name[:4]), []).append(f)
        return [(f, k, direction.FULL[k]) for k, v in by.items() for f in sorted([f for f in v if said[f.name] >= max(said[q.name] for q in v) - .1], key=lambda f: -said[f.name])[:8]]
    T = {int(i["out"][:4]): i["text"] for i in json.load(open(B / "out/night_in/manifest.json"))["items"]}; o = [(f, int(f.name[:4]), T[int(f.name[:4])]) for f in sorted((B / "out/night_out").glob("*.wav")) if abs(sf.read(f)[0]).max() > .02]
    return o + [(f, 6, "Cóż, gdyby cię to naprawdę wkurzało, to byś tego nie robił.") for f in sorted((B / "learn/one/vc-out").glob("0006-*.wav"))] + [(f, 13, "Nie.") for f in sorted((B / "learn/one/vc-out").glob("0013-*.wav")) if abs(sf.read(f)[0]).max() > .02]


if __name__ == "__main__":
    torch.set_num_threads(1); (D / "takes").mkdir(parents=True, exist_ok=True)
    if A[0] == "take": print(json.dumps(take(A[1], int(A[2]), A[3]), ensure_ascii=False, indent=0))
    elif A[0] == "all":
        for f, k, s in takes()[int(A[1])::int(A[2])]:
            if (D / f"takes/{f.stem}.json").exists(): continue
            try: take(f, k, s)
            except Exception as e: import traceback; print("FAILED", f.stem, repr(e)[:200], traceback.format_exc().splitlines()[-3][:160], flush=True)
