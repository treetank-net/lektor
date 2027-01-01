"""How closely the actor's voice is matched: a setting (time against constancy) and the numbers that say what it gave. The owner chose the ways by ear on Ben (2026-12-31, bench/ben_registers.py); here they are made for any speaker, without a hand.
Every sample is cut from the film, cleaned by Sidon, brought to one loudness, and ENDS with the very line being dubbed: X-Voice goes on from the end of its sample, so the end gives height and feeling, what stands before it holds the voice.
  fast      the film line alone (way D)                                       closest to each line, the voice wanders most
  balanced  a low and a middle line of his, then the film line (way F)       steadier
  chatterbox  another generator, about 8 s a take: cbx_goals.py
  high      low, middle, more calm lines up to 16 s, then the film line (J)  dearest; as steady as balanced or a little better (4 lines only)
Those three say HOW MUCH sample there is (time against steadiness). How ALIKE the voice is to the actor (env NEAR, the program's --voice-match full | half | low): the FINISHED recordings of a character are moved, always the same way and by the same amount: pitch 0 / 1 / 2 semitones, formants 0 / .5 / 1, less where a man would sound too high (moved_after.py, 2026-12-31, six lines: likeness .44 / .35 / .24). Moving the sample instead did not carry the pitch over.
What the sample is made of (env LIKE, `sample_from` in project.json) was the first try at it and moves the likeness less (whole scene .43 / .39 / .37), but may help against the accent (second_repeat.py, 2026-12-31, six lines of three men, likeness .45 / .42 / .37):
  full  only the actor's film lines, the line itself last (the three ways above)
  half  the actor's film lines, then ONE other Polish line of the same character, ours: X-Voice goes on in Polish
  low   only Polish lines of ours
The Polish lines are the character's bank: two or three clear lines spoken first the full way and kept only if every word is heard. A sample never holds the sentence which is to be spoken: with it at the end of a longer sample the generator lost words in 7 of 24 takes, without it in 0 of 24.
Usage (venv/od, from bench/, SCRIPT DIRECT NIGHT set as for the other steps):
voice_match.py cut PROJECT              -> out/match/raw/NNNN.wav, every recording of the script as the actor said it (for Sidon -> out/match/clean_film)
voice_match.py plan PROJECT LEVEL       -> which lines make the constant part of every speaker (script_goals.py manifest calls samples())
voice_match.py bank PROJECT             -> out/bank_in: the bank lines of every speaker, taken from the full way's out/run_in (spoken to out/bank_raw, Sidon -> out/bank_clean)
voice_match.py bankcheck PROJECT        -> out/match/bank.json: the clearest take of each
voice_match.py measure PROJECT [LEVEL]  -> learn/run/match.json + a table: the chosen clips, per speaker and line
voice_match.py takes PROJECT            -> learn/run/match-takes.json: every take against the takes of his OTHER lines, and its height against the actor's; the choice of takes reads it
Likeness to the actor (`himself`) is what the levels aim at (the owner, 2026-12-31 13:58). But where a sample spoils the recording (a mumbled film line, lost words) it has to be repaired, and the repaired voice may move off the actor, as long as it stays one voice and apart from the other characters.
The numbers (checked by voice_same_check.py on 88 clips of Ben, Harry and Tom):
  one voice    mean cosine over pairs of different lines (voice_same.py), higher = steadier. Another draw moves it by .01 at most; a line of another man was told apart in every case. Two levels may be compared on the SAME lines only; under 5 lines it is a hint. It falls when a line is much higher or lower than the rest (r -.45), so a flat reading would win: read it with the next one
  height       middle distance of our median pitch from the actor's in the same line, semitones, lower = better; kept = how much of his rises and falls between lines is left (1 = all, 0 = every line at one height). Warns under .35: the owner rejected ways with -.05 to .3 and called Tom with .37 perfect; one actor each, so a rough limit
  himself      the mean of our clips against the mean of his film lines (both after Sidon): Ben .48-.56 by every way (voice_match_check.py), other men of the film .18-.19. Says only WHOSE voice it is; English against Polish, so its fine steps mean nothing
  apart        [his lines among themselves, against the nearest other character]: the DISTANCE of the two tells whether he can be told apart; read it beside the same distance in the film, because one generator lifts all the numbers
  pairs        [our two voices, the two actors in the film]: warns only when ours grew more alike. Harry and Tom .54 against .61: the owner cannot tell them apart in English either
  words        lines without a broken phrase, as speech recognition hears them (heard.py: the worst 10 letters in a row, not the mean: a mean hid one lost phrase in a long recording)"""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
LEVELS = dict(chatterbox=8, fastest=0, fast=0, balanced=8, high=16)  # seconds of the constant part, at most
WORK = dict(fastest=dict(steps=7, layered=False, cfg=2.0), fast=dict(steps=7), balanced=dict(steps=10), high=dict(steps=16), chatterbox=dict(steps=10))  # the work of X-Voice: steps, three passes each (fastest: two). 10: no metal at all, 1.7 times faster than 16; 7: almost imperceptible, 2.6 times; 7 with two passes: a slightly metallic gleam now and then, 4 times: kept as `fastest`, with that fault told (the owner on Harry's line, 2026-12-31 22:03; speed_try.py). Before that: he hears no difference: 16 against 32 with the same draw gave the same clip in 12 of 12 pairs (cosine .98-.99, pitch within 3 Hz, the same words), 2026-12-31
CLEAR = .15  # share of letters which recognition hears otherwise in the actor's own line, at most, for the constant part
LOST = .9  # the actor's own line is mumbled whole: it cannot end the sample, another clear line of his at the nearest height does ("They can't get in here", 1.0: all takes broken with a clear base too; .81 still worked). Lines listed in PROJECT/borrow.json (no usable take came out) are treated the same
HIM, ONE = .4, .4  # under HIM: far from the actor; under ONE: the voice wanders (Ben by the fast way .42, real film actors .35-.55)
st = lambda a, b: 12 * float(np.log2(a / b)); unit = lambda m: m / np.linalg.norm(m); load = lambda f: json.load(open(f)) if Path(f).exists() else {}


def cut(B, G, row):
    V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; r = sf.info(V).samplerate; O = B / "out/match/raw"; O.mkdir(parents=True, exist_ok=True); n = 0
    for k, ks in G.items():
        f = O / f"{k:04d}.wav"; a, b = row[ks[0]][2], row[ks[-1]][3]
        if f.exists() or not all(row[j][4] for j in ks): continue
        x = sf.read(V, start=int(max(a - .1, 0) * r), stop=int((b + .15) * r), dtype="float32")[0]; x = x.mean(1) if x.ndim > 1 else x
        if abs(x).max() > .005: sf.write(f, x, r, subtype="FLOAT"); n += 1
    print(n, "lines of the actors cut")


def film(B, G, row):  # what we know of the actors' own cleaned lines -> {k: who, s, hz, v}; kept in a file, the embedding costs a second a line
    from voice_like import embed, hz
    f = B / "out/match/film.json"; C = load(f); new = False
    for k, ks in G.items():
        p = B / f"out/match/clean_film/{k:04d}.wav"
        if not p.exists(): continue
        m = [p.stat().st_mtime, *ks]
        if C.get(str(k), {}).get("m") != m or "off" not in C[str(k)]: from heard import heard; h = heard(p, " ".join(row[j][4] for j in ks), load(B / "project.json").get("lang") or "en"); x, r = sf.read(p, dtype="float32"); C[str(k)] = dict(m=m, s=round(len(x) / r, 2), hz=hz(p), off=h["off"], heard=h["heard"], v=[round(float(q), 5) for q in embed(x, r)]); new = True
    if new: f.write_text(json.dumps(C))
    return {k: dict(C[str(k)], who=row[ks[0]][1]) for k, ks in G.items() if str(k) in C and (B / f"out/match/clean_film/{k:04d}.wav").exists()}


def base(F, who, most):  # the lines of the constant part: low, middle, then his most typical calm ones -> [k]
    L = {k: q for k, q in F.items() if q["who"] == who and q["hz"] and 1.5 <= q["s"] <= 7}
    if len(L) < 3 or not most: return []
    clear = {k: q for k, q in L.items() if q["off"] <= CLEAR}; L = clear if len(clear) >= 3 else L  # a mumbled line does not match its text, and the generator then loses the start of ours: 12 of Ben's 20 takes broken with "six or seven" in the sample (2026-12-31)
    own = {k: float(np.array(q["v"]) @ unit(np.mean([p["v"] for j, p in L.items() if j != k], 0))) for k, q in L.items()}; good = sorted(L, key=own.get, reverse=True)[:max(3, round(.75 * len(L)))]; by = sorted(good, key=lambda k: L[k]["hz"]); n = len(by)  # the least typical quarter is left out: another speaker underneath, a scream, a wrong name
    low = max(by[:max(1, n // 3)], key=own.get); mid = max((k for k in by[n // 3:max(n // 3 + 1, -(-3 * n // 4))] if k != low), key=own.get, default=None); out, s = [], 0
    for k in [low, mid] + [k for k in sorted(by[:-(-2 * n // 3)], key=own.get, reverse=True) if most > 10]:
        if k is not None and k not in out and s + L[k]["s"] <= most + (1.5 if len(out) < 2 else 0): out.append(k); s += L[k]["s"]
    return out


def bank(B, G, row):  # which lines of ours are spoken first: clear, typical, low and middle and one more
    F = film(B, G, row); I = B / "out/run_in"; O = B / "out/bank_in"; (O / "ref").mkdir(parents=True, exist_ok=True); M = {i["out"]: i for i in load(I / "manifest.json")["items"]}; items = []
    for w in dict.fromkeys(q["who"] for q in F.values()):
        for k in base(F, w, 16)[:3 if os.environ.get("MATCH") == "chatterbox" else 4]:
            for n in (0, 1): i = M[f"{k:04d}-0.wav"]; items.append(dict(i, seed=9000 + n, out=f"{k:04d}-{n}.wav")); (O / i["ref"]).write_bytes((I / i["ref"]).read_bytes())
    items.sort(key=lambda i: i["seed"]); (O / "manifest.json").write_text(json.dumps(dict(items=items), ensure_ascii=False)); print(len(items), "takes for the bank of Polish lines")


def bankcheck(B, G, row):
    from heard import heard; from voice_like import embed, hz
    F = film(B, G, row); T = {i["out"]: i["text"] for i in load(B / "out/bank_in/manifest.json")["items"]}; best = {}
    for n, t in T.items():
        f = B / "out/bank_clean" / n; k = int(n[:4])
        if not f.exists(): continue
        h = heard(f, t); x, r = sf.read(f, dtype="float32"); like = float(unit(np.array(embed(x, r))) @ unit(np.mean([q["v"] for j, q in F.items() if q["who"] == F[k]["who"] and j != k], 0))); q = dict(k=k, who=F[k]["who"], text=t, file=str(f), off=h["off"], heard=h["heard"], hz=hz(f), s=round(len(x) / r, 2), like=round(like, 3))
        if q["hz"] and q["off"] <= .05 and (k not in best or like > best[k]["like"]): best[k] = q  # not one lost word: every line made from it would inherit the fault (the owner, 2026-12-31)
    (B / "out/match/bank.json").write_text(json.dumps(list(best.values()), ensure_ascii=False, indent=1)); print("bank of Polish lines:", {w: [f"{q['k']} ({q['hz']:.0f} Hz, {q['s']} s)" for q in best.values() if q["who"] == w] for w in dict.fromkeys(q["who"] for q in F.values())})


def shift(f, st, formants=None, to=None):  # a voice moved by st semitones of pitch and `formants` of timbre (none given = the same), the tempo kept; written to `to` or over f
    import parselmouth
    from parselmouth.praat import call
    s = parselmouth.Sound(str(f)); q = s.to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array["frequency"]; q = q[q > 0]
    if not len(q): return to and __import__("shutil").copy(f, to)
    y = call(s, "Change gender", 60, 500, 2 ** ((st if formants is None else formants) / 12), float(np.median(q)) * 2 ** (st / 12), 1., 1.).values[0]; sf.write(to or f, y * min(1, .95 / abs(y).max()), int(s.sampling_frequency), subtype="FLOAT")


NEAR = dict(full=(0, 0), half=(1, .5), low=(2, 1)); CAREFUL = dict(full=(0, 0), half=(.5, .5), low=(1, 1))  # likeness to the actor = semitones (pitch, formants) his FINISHED recordings are moved by. An ear tells apart about 1.95 of pitch and 1.73 of formants (notes/voice-steps.md)
MAN, WOMAN = 162, 205  # Hz: below a voice is heard as a man's, above as a woman's (Poon 2011, made-up vowels). A move which ends between them or crosses them is the careful one: a man at 185 Hz two semitones up was "a touch too high" (the owner, 2026-12-31 21:23)


def size(near, hz, way):  # (pitch, formants) in semitones for a voice of this height going up (1) or down (-1)
    p, q = NEAR[near]; to = hz * 2 ** (way * p / 12); risky = to > MAN and hz < WOMAN if way > 0 else hz >= WOMAN and to < WOMAN
    p, q = CAREFUL[near] if risky else (p, q); return way * p, way * q


def move(B, G, row, near, said):  # the finished recordings of every character moved from their untouched copies: another setting needs no new recording. said = {who: semitones} given by hand
    import shutil
    from voice_like import hz
    D = B / os.environ.get("DIRECT", "learn/run"); C, W = D / "clean", D / "clean_whole"; W.mkdir(exist_ok=True); note = D / "moved.json"; old = load(note) or {}; done = {}
    for f in sorted(C.glob("*.wav")):
        if old.get("files", {}).get(f.name) != f.stat().st_mtime_ns: shutil.copy2(f, W / f.name)  # newly cleaned: this is the untouched one
    F = {f.name: int(f.name[:4]) for f in sorted(C.glob("*.wav")) if int(f.name[:4]) in G}; who = {n: row[G[k][0]][1] for n, k in F.items()}; picked = {v["clip"] + ".wav" for v in (load(D / "choice.json") or {}).values()}; H = {}
    for n, w in who.items():
        if (not picked or n in picked) and (h := hz(W / n)): H.setdefault(w, []).append(h)
    own = {w: float(np.median(h)) for w, h in H.items()}; kept = load(B / "out/match/ways.json") or {}  # up or down is settled once and kept
    if near != "full" and any(w not in kept for w in own): st = {w: 12 * float(np.log2(h / 100)) for w, h in own.items()}; kept |= {w: (1 if v > 0 else -1) for w, v in ways(st, 1, said | {w: q for w, q in kept.items() if w not in said}).items()} | {w: (1 if v > 0 else -1) for w, v in said.items() if v}; (B / "out/match").mkdir(parents=True, exist_ok=True); (B / "out/match/ways.json").write_text(json.dumps(kept))
    by = {w: (said[w], said[w] / 2) if w in said else size(near, own[w], kept[w]) if near != "full" else (0, 0) for w in own}
    for n, w in who.items():
        p, q = by.get(w, (0, 0)); shift(W / n, p, q, C / n) if p or q else shutil.copy2(W / n, C / n); done[n] = (C / n).stat().st_mtime_ns
    json.dump(dict(near=near, by=by, hz={w: round(h) for w, h in own.items()}, files=done), open(note, "w"), indent=1); print("voices moved, semitones (pitch, formants):", {w: v for w, v in by.items() if any(v)} or "none")


def ways(own, step, said):  # {who: height in st} -> {who: -step or +step}: up or down so that the nearest two characters end as far from each other as can be; said = numbers given by hand, kept
    if not step: return {}
    from itertools import product
    W = sorted((w for w in own if w not in said), key=own.get); fix = [own[w] + v for w, v in said.items() if w in own]; best = None
    if len(W) > 12: return {w: step * (1 if i % 2 else -1) for i, w in enumerate(W)}
    for s in product((-1, 1), repeat=len(W)):
        h = sorted([own[w] + step * q for w, q in zip(W, s)] + fix); g = sorted(b - a for a, b in zip(h, h[1:])); q = (g, -abs(sum(s)))
        if best is None or q > best[0]: best = (q, {w: step * x for w, x in zip(W, s)})
    return best[1]


def samples(B, G, row, level, I):  # -> {k: ref, ref_text}: written to I/ref; the original line last
    F = film(B, G, row); en = lambda k: " ".join(row[j][4] for j in G[k]); X = {k: sf.read(B / f"out/match/clean_film/{k:04d}.wav", dtype="float32") for k in F}; rms = lambda x: np.sqrt(np.mean(x[abs(x) > .02 * abs(x).max()] ** 2)) + 1e-9; out = {}; (I / "ref").mkdir(parents=True, exist_ok=True)
    who = {row[ks[0]][1] for ks in G.values()}; C = {w: base(F, w, LEVELS[level]) for w in who}; short = {w: base(F, w, LEVELS["balanced"]) for w in who}
    ask, lent = set(load(B / "borrow.json") or []), {}
    like = os.environ.get("LIKE", "full"); lang = load(B / "project.json").get("lang") or "en"; K = {} if like == "full" else {q["k"]: q for q in load(B / "out/match/bank.json") or []}; pl = {k: sf.read(q["file"], dtype="float32") for k, q in K.items()}; far = set()
    for k, ks in G.items():
        w = row[ks[0]][1]; c = C[w]; end = k
        ours = sorted((j for j, q in K.items() if q["who"] == w and j != k), key=lambda j: abs(np.log2(K[j]["hz"] / ((F.get(k) or {}).get("hz") or K[j]["hz"]))))  # the nearest to the actor's height in this line goes last: the end of the sample gives height and feeling
        if like != "full" and ours:
            last = ours[k in ask and len(ours) > 1]; eng = [] if like == "low" else [j for j in (c or short[w]) if j != k]; more = [] if eng else [j for j in ours if j != last]; r = 48000
            y = []; t = rms(pl[last][0])
            for x, q in [X[j] for j in eng] + [pl[j] for j in more + [last]]: assert q == r, q; y += [x * t / rms(x), np.zeros(r // 4, "float32")]
            y = np.concatenate(y[:-1]); f = I / f"ref/{like}-{k:04d}.wav"; sf.write(f, y * min(1, .9 / abs(y).max()), r, subtype="FLOAT"); said = " ".join(K[j]["text"] for j in more + [last])
            out[k] = dict(ref=f"ref/{f.name}", ref_text=(" ".join(en(j) for j in eng) + " ‖ " if eng else "") + said, ref_lang="pl", parts=eng + [-j for j in more + [last]], seconds=round(len(y) / r, 1), **({"base_lang": lang} if eng else {})); continue
        if like != "full": far.add(w)
        if k in F and (k in ask or F[k]["off"] > LOST):
            near = [j for j, q in F.items() if j != k and q["who"] == w and q["hz"] and q["off"] <= CLEAR and 1.2 <= q["s"] <= 7]; end = min(near, key=lambda j: abs(np.log2(F[j]["hz"] / (F[k]["hz"] or np.median([F[i]["hz"] for i in near])))), default=k)
            if end != k: lent[k] = end
        if k in F and F[k]["s"] < 1.6 and not c: c = short[w][:1]  # "Nie." alone is no sample of a voice
        p = [j for j in c if j not in (k, end)]
        while p and k in F and sum(F[j]["s"] for j in p) + F[end]["s"] > 21: p.pop()  # the generator holds about 30 s, sample and speech together
        p += [end] * (k in F)
        if not p: continue
        t = rms(X[p[-1]][0]); r = X[p[-1]][1]; y = []
        for j in p: y += [X[j][0] * t / rms(X[j][0]), np.zeros(r // 4, "float32")]
        y = np.concatenate(y[:-1]); f = I / f"ref/match-{k:04d}.wav"; sf.write(f, y * min(1, .9 / abs(y).max()), r, subtype="FLOAT"); out[k] = dict(ref=f"ref/{f.name}", ref_text=" ".join(en(j) for j in p), parts=p, seconds=round(len(y) / r, 1))
    for q in out.values(): shift(I / q["ref"], 0)  # through Praat and back, nothing moved: broken takes 10 -> 6 of 14 on the worst lines, likeness the same (handled_try.py, 2026-12-31 21:35)
    if far: print("WARNING: too few clear Polish lines, spoken the full way:", sorted(far))
    print("voice match:", like, "| sample:", level, "| constant part:", {w: [f"{k} ({F[k]['hz']:.0f} Hz, {F[k]['s']} s)" for k in c] or "none" for w, c in C.items()}, "| ends borrowed from another line:", lent or "none", "| sample %.1f s in the middle" % np.median([q["seconds"] for q in out.values()])); return out


def heights(ours, his):  # [(our Hz, his Hz)] -> middle distance in st, how much of the actor's differences between lines is kept
    P = [(a, b) for a, b in zip(ours, his) if a and b]
    if not P: return None, None
    o, h = np.array([st(a, 100) for a, _ in P]), np.array([st(b, 100) for _, b in P]); return round(float(np.median(abs(o - h))), 1), round(float(np.cov(o, h)[0, 1] / h.var(ddof=1)), 2) if len(P) >= 5 and h.std() > 1 else None


def margin(q):  # 1.96 x jackknife error over the lines
    K = list(q); M = np.array([[a @ b for b in q.values()] for a in q.values()]); n = len(K); full = lambda m: float(M[np.ix_(m, m)][~np.eye(len(m), dtype=bool)].mean()); a = np.array([full([i for i in range(n) if i != j]) for j in range(n)]); return full(list(range(n))), 1.96 * float(np.sqrt((n - 1) / n * ((a - a.mean()) ** 2).sum()))


def apart(X):  # X = [(who, line, vector)] -> {who: [likeness of his lines to each other, to the nearest other character, who that is]}, and the lines nearer to somebody else
    W = sorted({w for w, _, _ in X}); R, lost = {}, []
    for a in W:
        m = {b: float(np.mean(q)) for b in W if (q := [x @ y for w, i, x in X if w == a for v, j, y in X if v == b and i != j])}; o = max((b for b in m if b != a), key=m.get, default=None)
        if a in m and o: R[a] = [round(m[a], 2), round(m[o], 2), o]
    for w, i, x in X:
        s = {b: float(x @ unit(np.mean(q, 0))) for b in W if len(q := [y for v, j, y in X if v == b and j != i]) > 1}
        if w in s and max(s, key=s.get) != w: lost.append(i)
    return R, lost


def table(F, clips):  # F = film(); clips = {k: dict(file, off?, heard?)} -> per speaker, per line
    from voice_like import embed, hz
    R = {}; Q = {k: dict(v=embed(*sf.read(c["file"], dtype="float32")), hz=hz(c["file"]), **c) for k, c in clips.items()}
    for w in sorted({c["who"] for c in clips.values()}):
        L = {k: q for k, q in Q.items() if q["who"] == w}; mine = [f["v"] for f in F.values() if f["who"] == w]; m = unit(np.mean([q["v"] for q in L.values()], 0)); r = dict(lines=len(L), sure=len(L) >= 5)
        if len(L) > 2: a, b = margin({k: q["v"] for k, q in L.items()}); r |= dict(one_voice=round(a, 2), margin=round(b, 2))
        r["himself"] = round(float(m @ unit(np.mean(mine, 0))), 2) if len(mine) > 2 else None; r["other"] = max([round(float(m @ unit(np.mean([f["v"] for f in F.values() if f["who"] == o], 0))), 2) for o in {f["who"] for f in F.values()} - {w} if sum(f["who"] == o for f in F.values()) > 2], default=None)
        r["pairs"] = {}
        for o in sorted({c["who"] for c in clips.values()} - {w}):  # two of our voices: closer to each other than the two actors are in the film?
            N = [q["v"] for q in Q.values() if q["who"] == o]; A = [f["v"] for f in F.values() if f["who"] == o]
            if min(len(N), len(A), len(mine), len(L)) > 2: r["pairs"][o] = [round(float(m @ unit(np.mean(N, 0))), 2), round(float(unit(np.mean(mine, 0)) @ unit(np.mean(A, 0))), 2)]
        r["height"], r["kept"] = heights([q["hz"] for q in L.values()], [F.get(k, {}).get("hz") for k in L]); W = [not q.get("broken", q["off"] > .12) for q in L.values() if q.get("off") is not None]; r["broken"] = [k for k, q in L.items() if q.get("broken")]; r["words"] = f"{sum(W)}/{len(W)}" if W else None
        r["each"] = {k: dict(one=round(float(q["v"] @ unit(np.mean([p["v"] for j, p in L.items() if j != k], 0))), 2) if len(L) > 2 else None, hz=q["hz"] and round(q["hz"]), actor=(h := F.get(k, {}).get("hz")) and round(h), higher=round(st(q["hz"], h), 1) if h and q["hz"] else None, heard=q.get("heard")) for k, q in L.items()}
        r["warn"] = [t for t, bad in ((f"the voice wanders between lines ({r.get('one_voice')})", r.get("one_voice", 1) < ONE), (f"nearer to another actor of the film: {r['himself']}, nearest other actor {r['other']}", r["himself"] is not None and (r["other"] or 0) > r["himself"] - .1), (f"far from the actor ({r['himself']})", r["himself"] is not None and r["himself"] < HIM), (f"flattened: only {r['kept']} of the actor's rises between lines is left, 'one voice' is then too good", r["kept"] is not None and r["kept"] < .35), *((f"sounds more like {o} ({a}) than the two actors do in the film ({b})", a > b + .1 and a > .4) for o, (a, b) in r["pairs"].items()), ("too few lines to trust 'one voice'", not r["sure"])) if bad]; R[w] = r
    ours, lost = apart([(q["who"], k, q["v"]) for k, q in Q.items()]); real, _ = apart([(f["who"], k, np.array(f["v"])) for k, f in F.items()])
    for w, r in R.items():
        r["apart"], r["apart_film"], r["lost"] = ours.get(w), real.get(w), [k for k in lost if Q[k]["who"] == w]
        if r["lost"]: r["warn"].append("nearer to another character than to himself: lines " + ", ".join(map(str, r["lost"])))
    return R


def say(R, names={}):
    o = [f"{'who':22}{'one voice':>14}{'himself (other)':>18}{'height off':>12}{'kept':>7}{'words':>8}{'lines':>7}"]
    for w, r in R.items():
        o.append(f"{names.get(w, w)[:21]:22}{(str(r['one_voice']) + ' ±' + str(r['margin'])) if 'one_voice' in r else '-':>14}{f'{r['himself']} ({r['other']})':>18}{f'{r['height']} st':>12}{str(r['kept'] if r['kept'] is not None else '-'):>7}{r['words'] or '-':>8}{r['lines']:>7}"); o += ["   ! " + x for x in r["warn"]]
        weak = sorted((k for k, e in r["each"].items() if e["one"] is not None), key=lambda k: r["each"][k]["one"])[:3]; far = [k for k, e in r["each"].items() if e["higher"] is not None and abs(e["higher"]) > 4]; r.get("apart") and o.append(f"   his lines among themselves {r['apart'][0]}, against {names.get(r['apart'][2], r['apart'][2])} {r['apart'][1]}" + (f" | in the film {r['apart_film'][0]} and {r['apart_film'][1]}" if r.get("apart_film") else "")); weak and o.append("   least like his other lines: " + ", ".join(f"{k} ({r['each'][k]['one']})" for k in weak) + (" | height off by over 4 st: " + ", ".join(f"{k} ({r['each'][k]['higher']:+})" for k in far) if far else ""))
    return "\n".join(o + ["one voice, himself, kept: higher is better; height off: lower. How far each may be trusted: bench/voice_match.py"])


def main():
    a = sys.argv[:]; B = Path(a[2]).expanduser().resolve(); sys.argv = ["x", "x", str(B)]; import scene_full, direction; row = {t[0]: t for t in scene_full.T}; G = direction.GROUPS; D = B / os.environ.get("DIRECT", "learn/run")
    if a[1] == "cut": return cut(B, G, row)
    if a[1] == "plan": return samples(B, G, row, a[3], B / "out/match")
    if a[1] == "bank": return bank(B, G, row)
    if a[1] == "bankcheck": return bankcheck(B, G, row)
    if a[1] == "move": return move(B, G, row, os.environ.get("NEAR", "full"), json.loads(os.environ.get("APART") or "{}"))
    F = film(B, G, row)
    if a[1] == "takes":
        from voice_like import embed, hz
        o = D / "match-takes.json"; Q = {}
        for f in sorted((B / f"out/{os.environ['NIGHT']}_out").glob("*.wav")):
            k = int(f.name[:4])
            if k in G: x, r = sf.read(f, dtype="float32"); Q[f.stem] = (k, embed(x, r), hz(f))
        out = {}
        for n, (k, v, h) in Q.items(): O = [u for j, u, _ in Q.values() if j != k and row[G[j][0]][1] == row[G[k][0]][1]]; his = F.get(k, {}).get("hz"); out[n] = dict(one=round(float(v @ unit(np.mean(O, 0))), 3) if len(O) > 3 else None, higher=round(st(h, his), 1) if h and his else None)
        json.dump(out, open(o, "w")); return print(len(out), "takes compared with the speaker's other lines")
    C = {int(k): v for k, v in load(D / "choice.json").items()}; clips = {}
    from heard import heard
    for k, v in C.items():
        f = D / f"clean/{v['clip']}.wav"
        if k in G and f.exists(): h = heard(f, direction.FULL[k]); clips[k] = dict(file=str(f), who=row[G[k][0]][1], off=h["off"], heard=h["heard"], broken=h["broken"])
    R = table(F, clips); lv = a[3] if len(a) > 3 else None; json.dump(dict(level=lv, like=os.environ.get("NEAR", "full"), made=os.environ.get("LIKE", "full"), who=R), open(D / "match.json", "w"), ensure_ascii=False, indent=1); P = load(B / "project.json").get("people", {}); print(say(R, {w: str(p).split(",")[0] for w, p in P.items()}))


if __name__ == "__main__": main()
