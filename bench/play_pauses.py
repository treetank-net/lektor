"""How the actress of the play separates parts of a sentence. Usage: (any python) x BENCH -> table per punctuation mark, out/play_pauses.json
Unit: s from the end of a word's last letter to the start of the next word's first letter (forced alignment, letters are ~20-60 ms coarse, so "none" is the zero to compare with),
and how long the word before the mark lasts per letter compared with her usual (1 = usual; words of the same number of letters, inside a phrase). Cues spoken, not stage directions."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
B = Path(sys.argv[2]); gap, long, base = defaultdict(list), defaultdict(list), defaultdict(list); rows = []
for l in open(B / "corpora/play/dulska.jsonl"):
    c = json.loads(l)
    if c["kind"] != "cue" or c["score"] < .9: continue
    T = [t for t in c["text"].split() if re.search(r"\w", t)]; w = c["words"]
    # marks standing alone (a dash) belong to the word before
    marks, seq = [], []
    for t in c["text"].split():
        if re.search(r"\w", t): seq.append(t); marks.append("")
        elif marks: marks[-1] = "—"
    if len(seq) != len(w): continue
    for i in range(len(w) - 1):
        m = marks[i] or (re.search(r"[^\w\s]+$", seq[i]) or [""])[0]
        k = "..." if "..." in m or "…" in m else "—" if "—" in m else "!" if "!" in m else "?" if "?" in m else "." if "." in m else "," if "," in m else "none"
        nxt = seq[i + 1].strip('.,!?"').lower()
        if k == "," and nxt in ("że", "żeby", "co", "który", "która", "które", "jak", "aby", "gdzie", "bo", "gdy", "jeśli", "czy"): k = ", + że/co/bo"
        if w[i][3] < .5 or w[i + 1][3] < .5: continue
        g, d, n = w[i + 1][1] - w[i][2], w[i][2] - w[i][1], len(w[i][0]); rows.append((k, g, d, n, c["who"], seq[i], seq[i + 1], w[i][1], c["act"]))
        if k == "none": base[n].append(d)
for k, g, d, n, *_ in rows:
    gap[k].append(g)
    if len(base[n]) > 20: long[k].append(d / max(st.median(base[n]), .02))
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]; out = {}
for k in sorted(gap, key=lambda k: -len(gap[k])):
    v = gap[k]; out[k] = dict(n=len(v), low=q(v, .25), mid=q(v, .5), high=q(v, .75), long=round(st.median(long[k]), 2)); print(f"{k:14} n {len(v):5}  gap quarter {q(v,.25):.2f}  middle {q(v,.5):.2f}  three quarters {q(v,.75):.2f}  | word before x{st.median(long[k]):.2f} | no gap (<.12 s) {sum(x < .12 for x in v) / len(v):.0%}")
json.dump(out, open(B / "out/play_pauses.json", "w"), ensure_ascii=False)
print("one-word address + !:", [(r[5], round(r[1], 2)) for r in rows if r[0] == "!" and r[5].startswith(("Hanka", "Mela", "Hesia", "Zbyszko", "Felicjan"))][:14])
print("To, że:", [(r[5], r[6], round(r[2], 2), round(r[1], 2)) for r in rows if r[5].lower() in ("to,", "tym,", "tego,") and r[0].startswith(", +")][:14])
