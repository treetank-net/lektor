"""Where does the voice leave its usual way? Each sentence of the plays against the other sentences of the same character: height, range, tempo, loudness, longest syllable, end, and the change from the sentence before.
z = robust deviations. Usage: x BENCH -> corpora/play/odd.json and a list per kind"""
import json, sys
from pathlib import Path
import numpy as np
from play_openers import C, F, end, track, words
from play_model import sentences
if __name__ == "__main__":
    A = []
    for play in F:
        _, Z = words(play); R = [json.loads(l) for l in open(C / f"{play}.jsonl")]
        for s in sentences(play):
            w = s["words"]; z = Z[w[0]["act"]]; a, b = w[0]["t0"] - .02, end(z, w[-1]); t, h = track(z, a, b, 30); n = len(s["y"])
            if t is None or min(x["sc"] for x in w) < .4 or b - a < .5: continue
            d = z[1][int(a * 100):int(b * 100)]; g = [q["t0"] - end(z, p) for p, q in zip(w, w[1:])]; L = [(y - x) for x, y in zip([q for v in w for q in v["let"]], [q for v in w for q in v["let"]][1:])]; pau = sum(x for x in g if x > .12); y = s["y"][s["y"] == s["y"]]
            k = t > b - .3; A.append(dict(play=play, who=w[0]["who"], act=w[0]["act"], cue=w[0]["cue"], t0=a, t1=b, text=" ".join(x["w"] + x["mark"] for x in w), height=float(np.median(h)), range=float(np.percentile(h, 95) - np.percentile(h, 5)), tempo=n / (b - a - pau), loud=float(np.percentile(d, 90)), voiced=float((z[0][int(a * 100):int(b * 100)] > 0).mean()),
                 longest=float(max([x["t1"] - x["t0"] for x in w], key=float)) , inner=max(g, default=0), last=float(np.median(h[k]) - np.median(h)) if k.sum() > 4 else 0., n=n))
    for f in ("height", "range", "tempo", "loud", "voiced", "last"):
        for key in {(a["play"], a["who"]) for a in A}:
            G = [a for a in A if (a["play"], a["who"]) == key]; v = np.array([a[f] for a in G]); m = np.median(v); q = 1.48 * np.median(np.abs(v - m)) + 1e-6
            for a in G: a["z_" + f] = float((a[f] - m) / q) if len(G) > 24 else 0.
    json.dump(A, open(C / "odd.json", "w"), ensure_ascii=False, default=float); print(len(A), "sentences")
    for f, sg in (("height", 1), ("height", -1), ("range", 1), ("tempo", 1), ("tempo", -1), ("loud", 1), ("loud", -1), ("last", 1), ("voiced", -1)):
        print("==", f, "high" if sg > 0 else "low"); G = sorted((a for a in A if 5 <= a["n"] <= 22), key=lambda a: -sg * a["z_" + f])[:9]
        for a in G: print("  %s%d %6.1f %s z%+.1f h%+.0f r%.0f t%.1f | %s" % (a["play"][0], a["act"], a["t0"], a["who"][:9], a["z_" + f], a["z_height"], a["range"], a["tempo"], a["text"][:85]))
    print("== changes inside one speech")
    J = [(sum(abs(b["z_" + f] - a["z_" + f]) for f in ("height", "loud", "tempo")), a, b) for a, b in zip(A, A[1:]) if a["cue"] == b["cue"] and a["play"] == b["play"] and min(a["n"], b["n"]) >= 4]
    for v, a, b in sorted(J, key=lambda x: -x[0])[:22]: print("  %s%d %6.1f %s %.1f  h%+.0f>%+.0f loud%+.0f>%+.0f tempo%+.0f>%+.0f | %s // %s" % (a["play"][0], a["act"], a["t0"], a["who"][:9], v, a["z_height"], b["z_height"], a["z_loud"], b["z_loud"], a["z_tempo"], b["z_tempo"], a["text"][-55:], b["text"][:60]))
