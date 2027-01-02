"""The same Polish words said by a good copy of the actor (X-Voice, Chatterbox, clean samples) and by Piper: what has to be added to Piper, syllable by syllable? (the owner, 2027-01-02 11:38)
Piper's syllables (middles only, melody_level.tops) are found in the copy by laying the two sounds on each other (spectra without pitch, dynamic time warping), so no aligner and no text rules are needed.
Usage (venv/od): melody_pairs.py measure SCENE ENGINE -> learn/level/pairs-SCENE-ENGINE.json | learn | draw OUT.png KEY..."""
import json, sys
from multiprocessing import get_context
import os
import numpy as np
from melody_level import J, O, SETS, tops, st
PROJ = dict(cellar="cellar-match", payoff="payoff-love"); MAN = dict(own="out/run_in/manifest.json", cbx="out/cbx_in/manifest.json"); CBX = dict(cellar="cellar-cbx", payoff="dumb-dub")


def sound(f):
    import soundfile as sf, scipy.signal as ss, voice_tools as vt; from pitch_track import track
    x, r = sf.read(f, dtype="float64", always_2d=True); x = ss.resample_poly(x.mean(1), 16000, r); x = x * .7 / max(abs(x).max(), 1e-6); e = np.flatnonzero(abs(x) > .02); x = x[max(e[0] - 800, 0):e[-1] + 800]
    t, hz, _ = track(vt.Sound(x, 16000.), jumps=True); t = np.array(t); n = 512; w = np.hanning(n); p = np.pad(x, n); F = np.fft.rfftfreq(n, 1 / 16000); S = np.array([abs(np.fft.rfft(p[int(a * 16000) + n - n // 2:][:n] * w)) ** 2 for a in t]); e = 10 * np.log10(S[:, (F > 250) & (F < 3500)].sum(1) / n ** 2 + 1e-12)
    m = np.geomspace(200, 7000, 24); M = np.array([np.clip(1 - abs(np.log(np.maximum(F, 1) / c)) / .16, 0, 1) for c in m]); L = np.log(S @ M.T + 1e-7); k = np.cos(np.pi * np.outer(np.arange(1, 13), np.arange(24) + .5) / 24); C = L @ k.T; C = (C - C.mean(0)) / C.std(0); return t, hz, e, np.c_[C, .7 * (e - e.mean()) / e.std()]


def warp(A, Z):  # frame of A -> frame of Z
    D = np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * A @ Z.T, 0)); n, m = D.shape; C = np.full((n + 1, m + 1), np.inf); C[0, 0] = 0; P = np.zeros((n + 1, m + 1), int)
    for i in range(1, n + 1):
        lo, hi = max(int((i / n - .3) * m), 1), min(int((i / n + .3) * m) + 2, m + 1)
        for j in range(lo, hi): q = (C[i - 1, j - 1], C[i - 1, j] + .6, C[i, j - 1] + .6); k = int(np.argmin(q)); C[i, j] = D[i - 1, j - 1] * (1 if k else 1.3) + q[k]; P[i, j] = k
    i, j = n, m; W = [[] for _ in range(n)]
    while i and j: W[i - 1].append(j - 1); k = P[i, j]; i, j = i - (k < 2), j - (k != 1)
    return np.array([np.median(w) if w else np.nan for w in W]), C[n, m] / (n + m)


def near(t, hz, e, x):  # height and loudness of Z at a moment: the loudest place within .05 s
    i = int(round((x - t[0]) * 100)); a, b = max(i - 5, 0), i + 6
    if a >= len(t): return None, None
    k = a + int(np.argmax(e[a:b])); f = hz[max(k - 4, 0):k + 5]; f = f[f > 0]; return (float(np.median(st(f))) if len(f) >= 3 else None), float(e[k])


def one(a):
    k, f, pf = a
    try:
        t, hz, e, C = sound(pf); N = tops(t, hz, e); z = sound(f); W, cost = warp(C, z[3]); R = []
        for x, h, l, _ in N: j = W[min(int(round((x - t[0]) * 100)), len(W) - 1)]; u, v = near(*z[:3], z[0][0] + j / 100) if j == j else (None, None); R.append((round(x, 2), round(h, 2), round(l, 1), round(float(z[0][0] + j / 100), 2), u and round(u, 2), v and round(v, 1)))
        return k, dict(cost=round(float(cost), 3), syl=R)
    except Exception as q: return k, repr(q)[:90]


def corpus(n, k):  # speeches of the plays (people, Polish) and the same text by Piper -> learn/level/plays/{copy,piper}/KEY-0.wav, texts-N.json
    import subprocess, soundfile as sf; n, k = int(n), int(k); sys.argv = ["x", "x", str(O.parents[1])]; import main_word as m, fast; from lektor import normalise_rules
    P = fast.Piper(fast.BASE / "models/piper/pl_PL-darkman-medium.onnx"); D = {}; [(O / "plays" / d).mkdir(parents=True, exist_ok=True) for d in ("copy", "piper")]; c = 0
    for play in ("dulska", "rozmowy"):
        for i, l in enumerate(open(O.parents[1] / f"corpora/play/{play}.jsonl")):
            l = json.loads(l)
            if l["kind"] != "cue" or l["score"] <= .93 or not 1 < l["t1"] - l["t0"] < 12: continue
            c += 1
            if c % k != n: continue
            key = f"{play[0]}{i:04d}"
            if (O / f"plays/piper/{key}-0.wav").exists(): continue
            f = next(f for d in ("dulska", "wl", "play") for f in (O.parents[1] / "corpora" / d).rglob(m.F[play][l["act"]] + "*") if f.suffix in (".mp3", ".wav", ".ogg", ".flac")); q = P.say(normalise_rules(l["text"]))[0]
            if not q: continue
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(l['t0'] - .06, 0):.2f}", "-t", f"{l['t1'] - l['t0'] + .22:.2f}", "-i", str(f), "-ac", "1", "-ar", "24000", str(O / f"plays/copy/{key}-0.wav")], check=True); sf.write(O / f"plays/piper/{key}-0.wav", np.concatenate([np.concatenate([x, np.zeros(3528, "float32")]) for x, _ in q]), 22050); D[key] = dict(text=l["text"], who=f"{play} {l['act']} {l['who']}", play=play)


def plays(n, k, most=6.5):  # part n of k: measure the pairs which `corpus` made, short ones first -> pairs-plays-N.json
    import soundfile as sf; n, k = int(n), int(k); C = O / "plays/copy"; T = {f"{play[0]}{i:04d}": dict(text=l["text"], who=f"{play} {l['act']} {l['who']}") for play in ("dulska", "rozmowy") for i, l in enumerate(map(json.loads, open(O.parents[1] / f"corpora/play/{play}.jsonl")))}
    F = sorted((sf.info(f).duration, f.stem[:5]) for f in C.glob("*.wav") if (O / "plays/piper" / f.name).exists()); R = {}
    for d, key in F[n::k]:
        if d > float(most): break
        v = one((key, str(C / f"{key}-0.wav"), str(O / f"plays/piper/{key}-0.wav")))[1]
        if isinstance(v, str): print(key, v)
        else: R[key] = dict(v, **T[key])
    json.dump(R, open(O / f"pairs-plays-{n}.json", "w")); print(n, len(R), "speeches of", len(F[n::k]))


def measure(s, g):
    F = [(f.stem, str(f), str(SETS[f"{s}_piper"] / f"{f.stem[:4]}-0.wav")) for f in sorted(SETS[f"{s}_{g}"].glob("*.wav"))]; TM = {i["out"]: i["text"] for i in json.load(open(J / (CBX[s] if g == "cbx" else PROJ[s]) / MAN[g]))["items"]}; base = {}
    for i in json.load(open(J / PROJ[s] / MAN["own"]))["items"]: base.setdefault(i["out"][:4], i["text"])
    same = lambda a, b: [c for c in a.lower() if c.isalpha()] == [c for c in b.lower() if c.isalpha()]; F = [q for q in F if os.path.exists(q[2]) and same(TM.get(q[0] + ".wav", ""), base.get(q[0][:4], "-"))]
    with get_context("fork").Pool(len(os.sched_getaffinity(0))) as p: R = dict(p.imap_unordered(one, F, 2))
    bad = [v for v in R.values() if isinstance(v, str)]; R = {k: v for k, v in R.items() if not isinstance(v, str)}; json.dump(R, open(O / f"pairs-{s}-{g}.json", "w")); print(s, g, len(R), "takes of", len({k[:4] for k in R}), "lines; failed", bad[:2], "| syllables with a height in both: %.2f" % np.mean([r[4] is not None for v in R.values() for r in v["syl"]]), "cost %.2f" % np.median([v["cost"] for v in R.values()]))


def draw(to, scene, key, *extra):  # NAME=FILE more curves; dots = middles of syllables, grey = all readings, dashed = the slope
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    F = [("actor", SETS[f"{scene}_actor"] / f"{key}.wav")] + [(f"X-Voice {f.stem[5:]}", f) for f in sorted(SETS[f"{scene}_own"].glob(f"{key}-*.wav"))[:2]] + [(f"Chatterbox {f.stem[5:]}", f) for f in sorted(SETS[f"{scene}_cbx"].glob(f"{key}-*.wav"))[:2]] + [("Piper", SETS[f"{scene}_piper"] / f"{key}-0.wav")] + [tuple(q.split("=", 1)) for q in extra]
    fig, ax = plt.subplots(len(F), 1, figsize=(15, 2.1 * len(F)), squeeze=False)
    for a, (n, f) in zip(ax[:, 0], F):
        t, hz, e, _ = sound(f); N = np.array(tops(t, hz, e)); v = hz > 0; m = np.median(N[:, 1]); a.scatter(t[v], st(hz[v]) - m, s=5, c=np.clip((e[v] - e.max() + 35) / 35, 0, 1), cmap="Greys", vmin=-.3); a.plot(N[:, 0], N[:, 1] - m, "o-", color="C3", lw=1.3, ms=5); q = np.polyfit(N[:, 0], N[:, 1] - m, 1); a.plot(t[[0, -1]], np.polyval(q, t[[0, -1]]), "--", color="C0", lw=1); a.set_ylim(-11, 13); a.grid(alpha=.3); a.set_ylabel(n); a.set_title(f"middle {2 ** (m / 12):.0f} Hz, slope {q[0]:+.1f} st/s", fontsize=8, loc="right", pad=1)
    fig.tight_layout(); fig.savefig(to, dpi=70); print(to)


VOW = r"i(?=[aąeęoóu])|[aąeęioóuy]"


def text_syl(text):  # -> sentences [(mark at the end, [(word number, words in the sentence, stressed, which syllable from the end of the sentence)])]
    import re; from direction import split
    out = []
    for q in split(text):
        W = [w for w in re.findall(r"[^\W\d_]+", q.lower())]; L = []
        for n, w in enumerate(W):
            v = len(re.findall(r"[aąeęioóuy]", re.sub(r"i(?=[aąeęoóu])", "", w)))
            for j in range(v): L.append((n, len(W), v > 1 and j == v - 2 or v == 1 and len(w) > 3))
        mark = (re.findall(r"[.?!]", q[-4:]) or [","])[0]; out.append((mark + ("." if q.rstrip().endswith(("...", "…")) else ""), L))
    return out


def pairs(s, g):  # -> measurements, text of a take, who says it
    if s == "plays": R = {}; [R.update(json.load(open(f))) for f in sorted(O.glob("pairs-plays-*.json"))]; return R, (lambda k: R[k]["text"]), (lambda k: R[k]["who"])
    R = json.load(open(O / f"pairs-{s}-{g}.json"))
    if s == "moods": import melody_moods as m; return R, (lambda k: m.TEXTS[int(k[:4])]), (lambda k: k.split("-")[1].split("_")[0])
    base = {}; [base.setdefault(i["out"][:4], i["text"]) for i in json.load(open(J / PROJ[s] / MAN["own"]))["items"]]; who = {int(l[0]): l[1] for l in json.load(open(J / PROJ[s] / "lines.json"))}; return R, (lambda k: base[k[:4]]), (lambda k: who[int(k[:4])])


def part(t, want):  # syllables at times t -> which belong to each sentence: cut at long pauses, but so that the numbers agree with the text (a comma may be as long as a full stop)
    n = len(t); best = {0: (0., [])}
    for k, w in enumerate(want):
        new = {}
        for a, (c, H) in best.items():
            for b in range(a, n + 1) if k < len(want) - 1 else [n]:
                v = c + abs(b - a - w) - (8 * min(t[b] - t[b - 1], .6) if 0 < b < n else 0) + (5 if b == a else 0)
                if b not in new or v < new[b][0]: new[b] = (v, H + [b])
        best = new
    return np.split(np.arange(n), best[n][1][:-1])


def rows(s, g):  # every syllable of every take with its place in the text; only sentences where the number of syllables agrees within one
    R, text, whose = pairs(s, g); G = {}
    for k, v in R.items(): G.setdefault(whose(k), []).extend(r[4] for r in v["syl"] if r[4] is not None)
    med = {w: np.median(v) for w, v in G.items()}; pm = np.median([r[1] for v in R.values() for r in v["syl"]]); out = []
    for k, v in R.items():
        T = text_syl(text(k)); N = v["syl"]; parts = part([x[0] for x in N], [len(q[1]) for q in T])  # sentences of Piper stand apart by the silence we put in
        for n, ((mark, L), q) in enumerate(zip(T, parts)):
            if not L or abs(len(L) - len(q)) > max(1, .15 * len(L)) or len(q) < 2: continue
            nuc = max([j for j, l in enumerate(L) if l[2]] or [len(L) - 1])
            for m, x in enumerate(q):
                j = min(int(round(m * (len(L) - 1) / max(len(q) - 1, 1))), len(L) - 1); r = N[x]
                if r[4] is not None and abs(r[4] - med[whose(k)]) < 14: out.append(dict(line=s + (k if s == 'plays' else k[:4]), take=k, sent=n, sents=len(T), mark=mark, words=L[j][1], word=L[j][0], stress=bool(L[j][2]), nuc=j - nuc, j=j, i=x, n=len(L), piper=r[1] - pm, copy=r[4] - med[whose(k)], who=whose(k)))
    return out


def learn():
    for s, g in (("cellar", "own"), ("cellar", "cbx"), ("payoff", "own")):
        R = rows(s, g); K = {}; [K.setdefault((r["line"], r["sent"]), {}).setdefault(r["take"], {}).__setitem__(r["i"], r) for r in R]; same, pip = [], []
        for T in K.values():
            C = [{i: r["copy"] for i, r in t.items()} for t in T.values()]; P = {i: r["piper"] for t in T.values() for i, r in t.items()}
            cor = lambda a, b: np.corrcoef([a[i] for i in a if i in b], [b[i] for i in a if i in b])[0, 1] if sum(i in b for i in a) >= 4 else np.nan
            same += [cor(a, b) for n, a in enumerate(C) for b in C[:n]]; pip += [cor(a, P) for a in C]
        sd = lambda key: np.mean([np.std([r[key] for r in t.values()]) for T in K.values() for t in T.values() if len(t) >= 3]); print(f"\n{s} {g}: {len(R)} syllables. Course inside a sentence, correlation: take with take {np.nanmean(same):.2f}, take with Piper {np.nanmean(pip):.2f}; spread inside a sentence, st: copy {sd('copy'):.1f}, Piper {sd('piper'):.1f}")
        rel = []
        for T in K.values():
            for t in T.values():
                a, b = np.mean([r["copy"] for r in t.values()]), np.mean([r["piper"] for r in t.values()]); rel += [dict(r, c=r["copy"] - a, p=r["piper"] - b) for r in t.values()]
        say = lambda n, f: (lambda Q: print(f"   {n:44}{len(Q):5} syl. {len({q['line'] for q in Q}):3} lines   copy {np.mean([q['c'] for q in Q]):+.1f}   Piper {np.mean([q['p'] for q in Q]):+.1f}") if len(Q) > 7 else None)([q for q in rel if f(q)])
        for w, f in (("sentence of 1 word", lambda q: q["words"] == 1), ("2-3 words", lambda q: 2 <= q["words"] <= 3), ("4 words or more", lambda q: q["words"] > 3)):
            for m in (".", "?"):
                h = lambda q: f(q) and q["mark"] == m; say(f"{w} {m} | before the last stress", lambda q: h(q) and q["nuc"] == -1); say(f"{w} {m} | LAST STRESS", lambda q: h(q) and q["nuc"] == 0); say(f"{w} {m} | after it", lambda q: h(q) and q["nuc"] == 1)
        say("4 words or more . | first syllable", lambda q: q["words"] > 3 and q["i"] == min(r["i"] for t in K[q["line"], q["sent"]].values() for r in t.values())); say("4 words or more . | other stressed", lambda q: q["words"] > 3 and q["stress"] and q["nuc"] < 0); say("4 words or more . | unstressed before", lambda q: q["words"] > 3 and not q["stress"] and q["nuc"] < 0)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
