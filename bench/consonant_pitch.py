"""How far does the voice drop on a single consonant between two vowels? People (nEMO, cached analyses) against our takes.
Usage: consonant_pitch.py BENCH [EDITOR_PORT]
The value: pitch in the middle of the consonant minus a straight line between the middles of the two vowels (semitones,
negative = the consonant is lower), and the same for loudness (dB). Same word only, so no phrase boundary is counted."""
import json, pickle, re, sys, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
B = Path(sys.argv[1])
SYL = re.compile(r"^((?:[^aeiouyąęó]|i(?=[aeouąęóy]))*)([aeiouyąęó])(.*)$")
KIND = {**dict.fromkeys(["b", "d", "g", "dz", "dź", "dż"], "voiced stop"), **dict.fromkeys(["w", "z", "ź", "ż", "rz", "zi"], "voiced fricative"),
        **dict.fromkeys(["m", "n", "ń", "ni", "mi"], "nasal"), **dict.fromkeys(["l", "li", "ł", "j"], "l, ł, j"), "r": "r"}
KIND.update({"bi": "voiced stop", "gi": "voiced stop", "dzi": "voiced stop", "wi": "voiced fricative"})


def gaps(t, st, db, syl):
    for x, y in zip(syl, syl[1:]):
        a, b = SYL.match(x["syl"]), SYL.match(y["syl"])
        if x["w"] != y["w"] or not a or not b:
            continue
        c = a[3] + b[1]
        if c not in KIND or y["n0"] - x["n1"] > 0.25:
            continue
        mid = lambda s: (t >= s["n0"] + (s["n1"] - s["n0"]) / 4) & (t <= s["n1"] - (s["n1"] - s["n0"]) / 4)
        p, q = mid(x), mid(y)
        ok = np.isfinite(st)
        g0, g1 = x["n1"], y["n0"]
        m = (t >= g0 + (g1 - g0) * .2) & (t <= g1 - (g1 - g0) * .2)
        if (p & ok).sum() < 2 or (q & ok).sum() < 2 or m.sum() < 1:
            continue
        ends = [t[p].mean(), t[q].mean()]
        line = lambda v: np.interp(t[m], ends, [np.median(v[p & ok]), np.median(v[q & ok])])
        d = (st[m] - line(st))[ok[m]]
        yield c, KIND[c], float(np.median(d)) if len(d) else np.nan, float(np.median(db[m] - line(db)))


def show(name, rows, spk):
    print(f"\n{name}: {len(rows)} consonants")
    for key, least in ((1, 5), (0, 15)):
        by = defaultdict(list)
        for r, s in zip(rows, spk):
            by[r[key]].append((r[2], r[3], s))
        for k, v in sorted(by.items(), key=lambda kv: np.nanmedian([x[0] for x in kv[1]])):
            d = np.array([x[0] for x in v]); d = d[np.isfinite(d)]
            if len(d) < least:
                continue
            rng = np.random.default_rng(1)
            ci = np.percentile([np.median(rng.choice(d, len(d))) for _ in range(1000)], [2.5, 97.5])
            db = np.array([x[1] for x in v])
            print(f"  {k:17s} n={len(d):4d} pitch {np.median(d):+5.2f} st [{ci[0]:+.2f} {ci[1]:+.2f}]  quarter below {np.percentile(d, 25):+5.2f}"
                  f"  over 2 st lower {np.mean(d < -2) * 100:3.0f} %  loudness {np.nanmedian(db):+5.1f} dB")


R, who = [], []
for p in sorted((B / "learn/abs/ana").glob("h_*.pkl")):
    a = pickle.loads(p.read_bytes())
    st = np.where(a["hz"] > 0, 12 * np.log2(np.maximum(a["hz"], 1) / a["med_hz"]), np.nan)
    for g in gaps(a["t"], st, a["db"], a["syl"]):
        R.append(g); who.append(p.name[2:4])
show("People, nEMO", R, who)
if len(sys.argv) > 2:
    import parselmouth
    R, who = [], []
    get = lambda u: json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[2]}/{u}"))
    for x in get("lines"):
        n = min(len(get(f"line/{x['id']}")["takes"]), 6)
        for k in range(n):
            L = get(f"line/{x['id']}?take={k}")
            t = np.array(L["t"]); st = np.array([np.nan if v is None else v for v in L["st"]], float)
            it = parselmouth.Sound(str(B / f"learn/{L['clip']}.wav")).convert_to_mono().to_intensity(minimum_pitch=100, time_step=.01)
            db = np.array([it.get_value(u) or -100 for u in t])
            syl, w = [], 0
            for s in L["segs"]:
                if s["s"]:
                    syl.append({"syl": s["s"], "w": w, "n0": s["v"][0], "n1": s["v"][1]})
                else:
                    w += 1
            for g in gaps(t, st, db, syl):
                R.append(g); who.append(L["clip"])
    show("Our X-Voice takes (up to 6 per line)", R, who)
