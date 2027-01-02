"""The short way from recordings to the film, for --checks none and --checks broken (presets fastest, fast): no scores, nothing is compared with the actor, no melody is corrected. Silence off both ends, for Chatterbox also the sound after the last word (up to 3 s of it after a two-syllable word), and into the film.
Usage (venv/od, from bench/, SCRIPT, NIGHT, DIRECT set as for the other steps), full dubbing only; voiceover.py takes `ready` and `faults` from here:
film PROJECT                  what voice_match.py wants to know of the actor's lines, without listening to them: length and height only (out/match/film.json, marked "quick", never used by the full way)
few PROJECT FIRST N [KEYS]    of the orders in out/run_in leave rounds FIRST .. FIRST+N-1, one take each (KEYS: a JSON list, only these recordings)
pick PROJECT none|broken RAW  RAW = folder of the recordings -> learn/run/in, choice.json. none: the first take. broken: each take looked at by `faults`, the one with the fewest goes; learn/run/quick.json
place PROJECT                 the clips at the actor's moments -> learn/run/pick-llm (a recording of several lines is cut at its quietest moments near the places where the text says)
Limits of `faults`, set on 410 recordings of seven scenes (2027-01-02), by length only, nobody listened: under .065 s of sound a syllable = something is missing (least seen .074); over .35 s a syllable and 1.5 s more = far too long (X-Voice .32 at most; Chatterbox before its end is cut: words with a wrong tail); the last .02 s within 10 dB of the loudest = cut off."""
import json, os, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent)); syl = lambda t: max(len(re.findall(r"[aeiouyąęó]", re.sub(r"i(?=[aeouyąęó])", "", t.lower()))), 1)


def levels(x, r): h = max(r // 100, 1); return 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
def silent(x, r): return len(x) < r // 20 or abs(x).max() < .02


def ready(x, r, text, tail=False):  # a recording -> without silence at its ends; tail: also without the sound after the last word
    if silent(x, r): return np.zeros(r // 3, "float32")
    if tail:
        import tail_cut
        try: y = tail_cut.cut(x, r, text)[0]; x = x if silent(y, r) else y
        except Exception as e: print("ends not found:", text[:40], str(e)[:80])
    h = r // 100; e = levels(x, r); v = np.flatnonzero(e > e.max() - 35); return x[max(v[0] - 5, 0) * h:(v[-1] + 16) * h]


def faults(raw, x, r, text, file=None):  # raw = as it came, x = after `ready`; file = x on the disk, given = the words are listened to -> [what is broken], share of letters wrong
    if silent(raw, r) or silent(x, r): return ["empty"], 1.
    n = syl(text); q = levels(x, r); v = np.flatnonzero(q > q.max() - 30); e = levels(raw, r); o = []; off = 0.
    if len(v) / 100 < .065 * n or e[-2:].max() > e.max() - 10: o.append("cut off")
    if (v[-1] - v[0] + 1) / 100 > .35 * n + 1.5: o.append("far too long")
    if file:
        from heard import heard
        h = heard(file, text); off = h["off"]; h["broken"] and o.append(f"wrong words: {h['heard'].strip()[:60]}")
    return o, off


def mono(f): x, r = sf.read(f, dtype="float32"); return (x if x.ndim == 1 else x.mean(1)), r


def film():
    from voice_like import hz
    o = B / "out/match/film.json"; C = {}
    for k, ks in G.items():
        p = B / f"out/match/clean_film/{k:04d}.wav"
        if p.exists(): i = sf.info(p); C[str(k)] = dict(m=[p.stat().st_mtime, *ks], s=round(i.duration, 2), hz=hz(p), off=0., heard="", v=[], quick=True)
    o.parent.mkdir(parents=True, exist_ok=True); o.write_text(json.dumps(C)); print(len(C), "lines of the actors")


def few(first, n, keys="null"):
    f = B / f"out/{os.environ['NIGHT']}_in/manifest.json"; M = json.load(open(f)); keys = json.loads(keys); first, n = int(first), int(n); have = {}
    for i in M["items"]:
        k, j = int(i["out"][:4]), int(i["out"][5:-4])  # two numbers a round: the second is the other way to say an unsure line; from 20 on: extra takes with the actor's own line
        if j < 20 and not j % 2 and first <= j // 2 < first + n and (keys is None or k in keys): have[i["out"]] = i
    M["items"] = list(have.values()); f.write_text(json.dumps(M, ensure_ascii=False)); print(len(have), "takes ordered")


def pick(checks, raw):
    f = D / "quick.json"; Q = json.load(open(f)) if f.exists() else {}; I = D / "in"; I.mkdir(parents=True, exist_ok=True); p = B / "picks.json"; P = json.load(open(p)) if p.exists() else {}; C = {}; raw = B / raw; tail = raw.name == "cbx_raw"
    for k in G:
        T = sorted((x for x in raw.glob(f"{k:04d}-*.wav") if x.stem[5:].isdigit()), key=lambda x: int(x.stem[5:])); want = str(P.get(str(k), "")).split(":")[0]; text = direction.FULL[k]
        if any(x.stem == want for x in T): T = [x for x in T if x.stem == want]
        for x in T if checks == "broken" else T[:1]:
            m = [x.stat().st_mtime_ns, text, checks]; to = I / f"{x.stem}-raw.wav"
            if Q.get(x.stem, {}).get("m") == m and to.exists(): continue
            a, r = mono(x); y = ready(a, r, text, tail); sf.write(to, y, r, subtype="FLOAT"); q = dict(m=m)
            if checks == "broken": q["faults"], q["off"] = faults(a, y, r, text, to); print(x.stem, q["faults"] or "whole", flush=True)
            Q[x.stem] = q
        if T: t = min(T if checks == "broken" else T[:1], key=lambda x: (len(Q[x.stem].get("faults", [])), Q[x.stem].get("off", 0))).stem; C[str(k)] = dict(take=t, clip=f"{t}-raw", cuts=[], takes=len(T), **({"faults": Q[t]["faults"]} if checks == "broken" else {}))
    f.write_text(json.dumps(Q, ensure_ascii=False, indent=1)); (D / "choice.json").write_text(json.dumps(C, ensure_ascii=False, indent=1)); print(len(C), "recordings of", len(G), "| broken:", [k for k, q in C.items() if q.get("faults")])


def cuts(x, r, parts):  # where one recording is cut into its lines: near the share of the syllables, at the quietest place
    e = np.convolve(x ** 2, np.ones(r // 12), "same")[::r // 100]; l = 10 * np.log10(e / max(e.max(), 1e-12) + 1e-6); n = len(l); s = np.cumsum([syl(p) for p in parts]); at = [0]
    for q in s[:-1] / s[-1] * n: at.append(max(int(np.argmin(l + 60 * abs(np.arange(n) - q) / n)) * (r // 100), at[-1] + 1))
    return at + [len(x)]


def place():
    C = json.load(open(D / "choice.json")); row = {t[0]: t for t in scene_full.T}; P = D / "pick-llm"; P.mkdir(exist_ok=True); f = B / "voice.json"; V = json.load(open(f)) if f.exists() else {}; when, end, mute = {}, 0., []
    for k in sorted(G):
        c = C.get(str(k)); ks = G[k]; x, r = mono(D / f"{'in' if any(V.get(j, {}).get('clean') is False for j in ks) else 'clean'}/{c['clip']}.wav") if c else (np.zeros(24000, "float32"), 24000); at = cuts(x, r, [row[j][5] for j in ks])
        for j, a, b in zip(ks, at, at[1:]):
            y = x[a:b].copy(); t = row[j]
            if silent(y, r): y = np.zeros(r // 2, "float32"); mute.append(j)
            else: y = ready(y, r, t[5]); h = r // 100; y[:h // 2] *= np.linspace(0, 1, h // 2); y[-3 * h:] *= np.linspace(1, 0, len(y[-3 * h:])); y *= .9 / abs(y).max()
            s = max(t[2], end + .08); end = s + len(y) / r; sf.write(P / f"{int(j):04d}.wav", y, r); when[j] = dict(at=round(max(s + float(V.get(j, {}).get("shift", 0)), 0), 3), loud=[t[2], t[3]])
    (P / "times.json").write_text(json.dumps(when)); print(len(when), "lines placed", f"| NOTHING WAS SAID in lines {mute}" if mute else "")


if __name__ == "__main__":
    a = sys.argv[:]; B = Path(a[2]).expanduser().resolve(); sys.argv = ["x", "x", str(B)]; import scene_full, direction; G = direction.GROUPS; D = B / os.environ.get("DIRECT", "learn/run"); globals()[a[1]](*a[3:])
