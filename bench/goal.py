"""THE GOAL of 2026-12-30 (notes/goals-and-unknowns.md) in one table: of how many clips is each thing right? Usage: goal.py REPORT-CLIPS.json ... (written by clip_report.py page). Target: 80 % in every row."""
import json, sys


def rows(R):
    R = [r for r in R if "clip" in r]; V = [r for r in R if r["clip"].get("voice") and r["clip"]["seconds"] >= 1.2]; bad = lambda r, *w: any(x.startswith(w) for x in r["wrong"])
    LIM = .38  # the limit agreed with the owner, the same before and after Sidon: his real lines after Sidon still get .49
    return {"voice of the actor": (sum(r["clip"]["voice"]["like"] >= LIM for r in V), len(V)), "stress on the ordered word": (sum(not bad(r, "STRESS") for r in R), len(R)), "melody not flat": (sum(not bad(r, "FLAT") for r in R), len(R)), "tempo of the actor": (sum(not bad(r, "TEMPO", "HOLE") for r in R), len(R)), "nothing wrong at all": (sum(not r["wrong"] for r in R), len(R))}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f)
        for k, (a, n) in rows(json.load(open(f))).items(): print(f"  {k:28}{a:3} of {n}  {100 * a / max(n, 1):3.0f} %{'  reached' if a >= .8 * n and n else ''}")
