"""Rows for the listening page's director table: the director's plan per line and the measured end tone of every
column (from ends.txt, written by the end-tone measurement), with agreement against the plan.
python3 bench/director_rows.py BENCH_DIR"""
import json
import sys

B = sys.argv[1]
R = B + "/listen/rezyser"
d = json.load(open(B + "/out/film/word-prosody/director.json"))
L = {str(l["id"]): l for l in json.load(open(B + "/out/film/dub-profile/plan.json"))["lines"]}
T = {"statement": "oznajmienie", "yesno": "pytanie tak/nie", "wh": "pytanie z „co/gdzie”",
     "rhetorical": "pytanie retoryczne", "exclamation": "wykrzyknienie", "call": "zawołanie"}
E = {"fall": "↘ opada", "rise": "↗ rośnie", "level": "→ równo, nisko", "cont": "↗ lekko (ciąg dalszy)"}
lines = open(B + "/out/film/dir-vc/ends.txt").read().splitlines()
cols = ["0-oryginal"] + lines[0].split("|")[0].split()[4:]
rows, score = [], {}
for l in lines[1:]:
    p = l.split("|")[0].split()
    i, vals = p[0], p[3:]
    x = d[i]
    w = [w for w, _, _ in json.load(open(B + f"/out/film/word-prosody/{int(i):04d}-edge.json"))]
    want = x["phrases"][-1]["end"]

    def ok(c, v):
        try:
            v = float(v)
        except ValueError:
            return None
        if c == "0-oryginal":
            return None
        if c in ("c-mono", "c-monof"):
            return abs(v) <= 0.5
        if c.startswith("c-neu"):
            return None
        return {"fall": v < -0.5, "rise": v > 0.5, "level": -1.5 <= v <= 1.5, "cont": v > 0.5}[want]
    ends = {c: {"v": v, "ok": ok(c, v)} for c, v in zip(cols, vals)}
    for c, e in ends.items():
        if e["ok"] is not None:
            score[c] = score.get(c, 0) + int(e["ok"])
    rows.append({"id": int(i), "pl": L[i]["say"], "en": L[i].get("text", ""), "type": T.get(x["type"], x["type"]),
                 "phrases": [{"text": " ".join(w[ph["words"][0]:ph["words"][1] + 1]),
                              "accent": w[min(ph["nucleus"], len(w) - 1)], "end": E.get(ph["end"], ph["end"])}
                             for ph in x["phrases"]],
                 "emph": [w[k] for k in x.get("emph") or [] if 0 <= k < len(w)], "why": x.get("why", ""),
                 "ends": ends})
json.dump(rows, open(R + "/rows2.json", "w"), ensure_ascii=False, indent=1)
json.dump(score, open(R + "/score.json", "w"))
print(score)
