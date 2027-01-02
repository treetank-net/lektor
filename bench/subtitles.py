"""Subtitles for the work without an LLM: any file -> clean cues -> laid on the speech of the film, whatever language the film speaks (the owner, 2027-01-01 23:31).
load(path) = any subtitle file ffmpeg knows, UTF-8 or the old Polish code pages -> text of an .srt | embedded(film) = the Polish track inside the film -> text or None | polish(text) | read(path) -> cues [{a, b, text, who}], left out [(a, text, why)]: sounds, music, and marked audio description
lay(cues, words) -> cues with a, b = where the words are SPOKEN and heard = those words in the film's language. First one shift (and frame rate) for the whole file, then every cue takes a run of recognised words, all cues at once (dynamic programming). What is compared needs no translation: time, length, pauses, question marks, names and numbers.
A cue without words of its own: kept at its time if somebody speaks there (speech = [(from, to)] of a voice detector), else left out as audio description.
Only the standard library above `lay`: `lektor` itself imports this file."""
import re, subprocess, tempfile
from pathlib import Path
COMMON = set("się nie jest że to co na w z do tak ale jak ja ty mnie cię już tu ma jestem był za po o i czy go mi dla tego ze może".split())
AD = r"^\W*(ad|audiodeskrypcja|deskrypcja|narrator ad|lektor ad|audio description|description)\W*[:\]\)]"


def decode(b):
    for c in ("utf-8-sig", "utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try: return b.decode(c)
        except UnicodeDecodeError: pass
    return max((b.decode(c, "replace") for c in ("cp1250", "iso-8859-2")), key=lambda t: len(re.findall("[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]", t)))  # they differ in ą ś ź only


def load(path):
    p = Path(path).expanduser(); t = decode(p.read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
    if "-->" in t and not t.lstrip().startswith("WEBVTT"): return t
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / f"x{p.suffix.lower()}"; f.write_text(t, encoding="utf-8"); r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "srt", "-"], capture_output=True)
    if r.returncode or b"-->" not in r.stdout: raise ValueError(f"cannot read the subtitles {p.name}: {r.stderr.decode(errors='replace')[-200:]}")
    return r.stdout.decode()


def embedded(film):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-map", "0:s:m:language:pol", "-frames:s", "99999", "-f", "srt", "-"], capture_output=True)  # picture subtitles (DVD, Blu-ray) fail here and count as none
    return t if not r.returncode and "-->" in (t := r.stdout.decode(errors="replace")) else None


def polish(text): w = re.findall(r"[^\W\d]+", re.sub(r"<[^>]+>", "", text).lower()); return bool(w) and sum(x in COMMON or bool(re.search("[ąćęłńśźż]", x)) for x in w) / len(w) > .2


def ts(s): h, m, q = (["0"] + s.strip().replace(",", ".").split(":"))[-3:]; return int(h) * 3600 + int(m) * 60 + float(q)


def read(path):
    C, out = [], []
    for block in re.split(r"\n\s*\n", load(path)):
        L = [x for x in block.strip().split("\n") if x.strip()]; i = next((i for i, x in enumerate(L) if "-->" in x), None)
        if i is None: continue
        a, b = L[i].split("-->"); a, b = ts(a), ts(b.split()[0]); body = [re.sub(r"<[^>]+>|\{[^}]*\}", "", x).strip() for x in L[i + 1:]]; whole = " ".join(body)
        if re.search(AD, whole, re.I): out.append((a, whole, "marked as audio description")); continue
        t = re.sub(r"♪[^♪]*♪?|\[[^\]]*\]|\([^)]*\)", " ", "\n".join(body)); part = []
        for x in t.split("\n"):  # two dashes = two people, the time shared by length
            if re.match(r"\s*[-–—]", x) and part and part[-1]: part.append("")
            part = part or [""]; part[-1] += " " + re.sub(r"^\s*[-–—]\s*", "", x)
        part = [re.sub(r"\s+", " ", x).strip() for x in part]; part = [x for x in part if re.search(r"\w", x)]
        if not part: out.append((a, whole, "sound or music")); continue
        n = sum(map(len, part)); at = a
        for x in part:
            d = (b - a) * len(x) / n; m = re.match(r"([A-ZĄĆĘŁŃÓŚŹŻ][A-ZĄĆĘŁŃÓŚŹŻ .'-]{1,24}):\s+(?=\S)", x); C.append(dict(a=at, b=at + d, text=x[m.end():] if m else x, who=m[1].strip().title() if m else None)); at += d
    return sorted(C, key=lambda c: c["a"]), out


def shift(C, W, most=60.):  # -> rate, offset: subtitles made for another copy of the film run early, late or faster
    import numpy as np
    H = 20; end = max(W[-1][2], C[-1]["b"]) + most; n = int(end * 1.05 * H) + 1
    def mask(I): m = np.zeros(n); [m.__setitem__(slice(max(int(a * H), 0), max(int(b * H), 0) + 1), 1) for a, b in I]; return m
    v = mask([(w[1], w[2]) for w in W]); v -= v.mean(); F = np.fft.rfft(v, 2 * n); best = []
    for k in (1., 25 / 23.976, 23.976 / 25, 25 / 24, 24 / 25):
        m = mask([(c["a"] * k, min(c["b"], c["a"] + .09 * len(c["text"]) + .3) * k) for c in C]); m -= m.mean(); x = np.fft.irfft(F * np.conj(np.fft.rfft(m, 2 * n)), 2 * n) / (np.linalg.norm(v) * np.linalg.norm(m) + 1e-9); q = np.arange(-int(most * H), int(most * H) + 1); y = x[q]; i = int((y - .002 * abs(q) / H).argmax()); best.append((float(y[i]), k, q[i] / H)); k == 1. and best.append((float(y[len(q) // 2]), 1., 0.))
    top = max(best, key=lambda t: t[0] - .05 * (t[1] != 1)); none = next(t for t in best if t[1:] == (1., 0.)); return top if top[0] > none[0] + .05 else none


def stem(t): return {w[:4].lower() for w in re.findall(r"(?<=[^.?!…] )[A-ZĄĆĘŁŃÓŚŹŻ]\w{3,}", t)} | set(re.findall(r"\d+", t))


def course(C, W, k, o, most=45.):
    """Another cut of the film = another offset after every cut (the model of MagneticPlayer's mp_retime/mp_rhythm: one tempo, a new offset for each stretch). Pieces of 2 minutes every 30 s are laid on the speech by themselves; the path over the pieces changes its offset only where it pays (a slow drift is free) -> [(time in the subtitles, offset)]"""
    import numpy as np
    H, HALF = 10, 60.; lo, hi = C[0]["a"] * k, C[-1]["b"] * k
    if hi - lo < 180: return [(lo, o)]
    M = int(most * H); n = int((max(hi, W[-1][2]) + 2 * most + abs(o) + HALF) * H) + 2 * M; z = int((most + abs(o)) * H) + M  # z = room before zero
    def mask(I): m = np.zeros(n + 2 * z); [m.__setitem__(slice(max(int(a * H) + z, 0), max(int(b * H) + z, 0) + 1), 1) for a, b in I]; return m
    v = mask([(w[1], w[2]) for w in W]); c = mask([(q["a"] * k, min(q["b"], q["a"] + .09 * len(q["text"]) + .3) * k) for q in C]); T = np.arange(lo + HALF / 2, hi, 30.); Q = []
    for t in T:
        a, b = int((t - HALF) * H) + z, int((t + HALF) * H) + z; x = c[max(a, 0):b]; a = max(a, 0); y = v[a + int(o * H) - M:b + int(o * H) + M + 1]; y = np.pad(y, (0, len(x) + 2 * M + 1 - len(y))); x = x - x.mean(); r = np.correlate(y, x, "valid")[:2 * M + 1]; cs = np.concatenate([[0], np.cumsum(y)]); m = (cs[len(x):] - cs[:-len(x)])[:2 * M + 1] / len(x); Q.append(r / (len(x) * np.sqrt(x.var() * (m * (1 - m))) + 1e-9 + .02 * len(x)))
    JUMP, FREE = .9, 2; best = Q[0] - .0005 * abs(np.arange(-M, M + 1)) / H; back = []
    for q in Q[1:]:
        near = np.stack([np.roll(best, d) - .03 * abs(d) for d in range(-FREE, FREE + 1)]); g = near.argmax(0); stay = near.max(0); top = int(best.argmax()); go = best[top] - JUMP; idx = (np.arange(2 * M + 1) - (g - FREE)) % (2 * M + 1); back.append(np.where(stay >= go, idx, top)); best = np.maximum(stay, go) + q
    at = int(best.argmax()); path = [at]
    for b in reversed(back): at = int(b[at]); path.append(at)
    return [(float(t), o + (x - M) / H) for t, x in zip(T, reversed(path))]


def lay(C, W, speech=(), log=print):
    import numpy as np
    W = [w for w in W if re.search(r"\w", w[0])]; q, k, o = shift(C, W) if W else (0, 1., 0.); log(f"the whole file moved by {o:+.2f} s, rate x{k:.3f} (agreement with the speech {q:.2f})"); way = course(C, W, k, o) if W else [(0., 0.)]; jumps = [(round(t), round(a, 1), round(b, 1)) for (_, a), (t, b) in zip(way, way[1:]) if abs(a - b) > .5]; jumps and log(f"the film is cut otherwise than the subtitles; from about (s), the offset before and after: {jumps}"); D = []
    for c in C:
        t = c["a"] * k; near = sorted((abs(x - t), y) for x, y in way); alt = [near[0][1]]; [alt.append(y) for d, y in near if d < 80 and all(abs(y - z) > .7 for z in alt)]; D.append(dict(c, a=t + alt[0], b=c["b"] * k + alt[0], alt=[y - alt[0] for y in alt]))  # near a cut either offset may hold
    C = D; n = len(W); S = np.array([w[1] for w in W] + [1e9]); E = np.array([w[2] for w in W] + [1e9]); stop = [bool(re.search(r"[.?!]\W*$", w[0])) for w in W]; SKIP, NONE = .5, 2.5
    gap = lambda j: 9. if j in (0, n) else S[j] - E[j - 1]; edge = [0. if gap(j) > .25 or stop[j - 1] else .5 if re.search(r"[,;:-]$", W[j - 1][0]) else 1. for j in range(n + 1)] if n else [0.]
    hole = np.concatenate([[0.], np.cumsum([max(gap(j) - .7, 0) if 0 < j < n else 0. for j in range(n)])]) if n else None; J = np.arange(n + 1); best = SKIP * J; back = []
    for c in C:  # best[j] = the least cost when the words before j are dealt with; src holds only the places where this cue took words
        new, src = best + NONE, {}; lead = best - SKIP * J; low = np.minimum.accumulate(lead); arg = np.maximum.accumulate(np.where(np.r_[True, lead[1:] < low[:-1]], J, 0)); pre = low + SKIP * J
        want = len(re.sub(r"\W", "", c["text"])) / 13; names = stem(c["text"]); ask = "?" in c["text"]
        for h, d0 in enumerate(c["alt"]):
            a0, b0 = c["a"] + d0, c["b"] + d0; last = max(min(b0, a0 + 1.6 * want + .5), a0 + .3)
            for j in range(int(np.searchsorted(S[:n], a0 - 2.5)), int(np.searchsorted(S[:n], a0 + 2.5))):
                for e in range(j + 1, min(j + 45, n) + 1):
                    if E[e - 1] > max(b0 + 2.5, a0 + 2 * want) or E[e - 1] - S[j] > 12: break
                    d = max(E[e - 1] - S[j], .15); v = pre[j] + .3 * (h > 0) + .8 * abs(S[j] - a0) + .35 * abs(E[e - 1] - last) + 1.2 * abs(np.log2((d + .25) / (want + .25))) + edge[j] + edge[e] + .6 * (hole[e] - hole[j + 1]) + .6 * (ask != any("?" in W[x][0] for x in range(j, e)))
                    if names and names & stem("x " + " ".join(w[0] for w in W[j:e])): v -= 1.
                    if e == j + 1 and W[j][3] < .7 and want > .9: v += 1.5  # one unsure word for a whole sentence: a noise
                    if v < new[e]: new[e] = v; src[e] = (int(arg[j]), j, e)
        back.append(src); best = new
    at = int((best + SKIP * (n - J)).argmin()); take = [None] * len(C)
    for i in range(len(C) - 1, -1, -1): p, j, e = back[i].get(at, (at, at, None)); take[i] = (j, e) if e is not None else None; at = p
    keep, out = [], []
    for c, t in zip(C, take):
        if t: keep.append(dict(c, was=(round(c["a"], 2), round(c["b"], 2)), a=S[t[0]], b=E[t[1] - 1], heard=" ".join(w[0] for w in W[t[0]:t[1]]), p=[w[3] for w in W[t[0]:t[1]]])); continue
        used = [(S[j], E[e - 1]) for j, e in filter(None, take)]; free = sum(max(0, min(y, c["b"]) - max(x, c["a"])) for x, y in speech) - sum(max(0, min(y, c["b"]) - max(x, c["a"])) for x, y in used)
        if free > max(.35, .35 * (c["b"] - c["a"])): keep.append(dict(c, was=None, heard="", p=[0.]))
        else: out.append((c["a"], c["text"], "nobody speaks there: audio description or a caption"))
    keep.sort(key=lambda c: c["a"])
    for p, q in zip(keep, keep[1:]):
        if q["a"] < p["b"]: p["b"] = max(q["a"], p["a"] + .2)
    return keep, out
