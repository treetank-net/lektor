"""Validation table for bench/naturalness.py: group the scored clips into sets (human corpus, film originals, raw Edge,
PSOLA-modified Edge, voice-converted variants), print mean / SD per metric and set, paired differences per film line
(Edge -> PSOLA -> VC, same text), and AUC of "human vs set" per metric (1.0 = the metric always rates human clips as
more natural, 0.5 = cannot tell).

  naturalness_report.py SCORES.json [--ref prosody_ref.json] [--md]
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np

SIG = ["utmos", "distill", "dns_ovrl", "dns_sig", "dns_bak", "sq_pesq", "sq_stoi", "sq_sisdr"]
PZ = ["rate", "ioi_sd", "ioi_max", "final_len", "range", "jump_med", "jump_max", "final_move", "micro", "vfrac"]


def set_of(path):
    n = os.path.basename(path)
    if "/nEMO/" in path:
        return "human (nEMO)", None
    m = re.match(r"(\d{4})-(.*)\.(wav|mp3)$", n)
    if not m:
        return "other", None
    line, v = m.group(1), m.group(2)
    if "/edgecut/" in path:
        return "Edge cut", line  # Edge without the trailing helper word (cut at NNNN-edge.cut)
    return {"0-oryginal": "film original (EN)", "edge": "Edge raw"}.get(v, v), line


def pdist(pros, ref, clip=4.0):
    z = [np.clip((pros[k] - ref[k]["med"]) / ref[k]["scale"], -clip, clip) for k in PZ]
    return float(np.sqrt(np.mean(np.square(z))))


def auc(a, b):
    """P(random a > random b) (+ half ties)."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--ref", default=os.path.expanduser("~/.cache/lektor-bench/learn/mos/prosody_ref_nemo.json"))
    ap.add_argument("--sets", help="comma list of sets to show (default: all)")
    a = ap.parse_args()
    S = {}
    for f in a.scores:
        S.update(json.load(open(f)))
    ref = json.load(open(a.ref)) if os.path.exists(a.ref) else None
    by = defaultdict(dict)  # set -> line -> record
    hum = []
    for p, r in S.items():
        s, line = set_of(p)
        if ref and "pros" in r:
            r["pdist"] = pdist(r["pros"], ref)
            r["pz"] = {k: (r["pros"][k] - ref[k]["med"]) / ref[k]["scale"] for k in PZ}
        if line is None:
            hum.append(r)
        else:
            by[s][line] = r
    sets = [("human (nEMO)", hum)] + [(s, list(by[s].values())) for s in sorted(by, key=lambda x: (x[0] != "f", x[0] != "E", x))]
    if a.sets:
        keep = a.sets.split(",")
        sets = [x for x in sets if x[0] in keep or x[0] == "human (nEMO)"]
    cols = SIG + (["pdist"] if ref else [])
    print("| set | n | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for s, rs in sets:
        cells = []
        for c in cols:
            x = np.array([r[c] for r in rs if c in r], dtype=float)
            cells.append(f"{x.mean():.2f}±{x.std():.2f}" if len(x) else "-")
        print(f"| {s} | {len(rs)} | " + " | ".join(cells) + " |")
    print("\nAUC human vs set (1 = metric always prefers human; for pdist: 1 = human always more corpus-like)")
    print("| set | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for s, rs in sets[1:]:
        cells = []
        for c in cols:
            h = [r[c] for r in hum if c in r]
            x = [r[c] for r in rs if c in r]
            v = auc(x, h) if c == "pdist" else auc(h, x)
            cells.append(f"{v:.2f}")
        print(f"| {s} | " + " | ".join(cells) + " |")
    # paired: same line, Edge -> dirgpre -> c-dirg (same text)
    chain = ["Edge cut" if "Edge cut" in by else "Edge raw", "dirgpre", "c-dirg"]
    lines = sorted(set.intersection(*[set(by[c]) for c in chain])) if all(c in by for c in chain) else []
    if lines:
        print(f"\nPaired over {len(lines)} film lines (same Polish text): mean difference, and how many lines got worse")
        for c in cols:
            ed = np.array([by[chain[0]][l][c] for l in lines])
            pre = np.array([by["dirgpre"][l][c] for l in lines])
            vc = np.array([by["c-dirg"][l][c] for l in lines])
            sign = 1 if c != "pdist" else -1  # "worse" = lower MOS / higher pdist
            print(f"  {c:9s} Edge {ed.mean():6.2f}  PSOLA {pre.mean():6.2f} (d {pre.mean() - ed.mean():+.2f}, worse "
                  f"{int((sign * (pre - ed) < 0).sum())}/{len(lines)})  VC {vc.mean():6.2f} (d vs PSOLA "
                  f"{vc.mean() - pre.mean():+.2f}, worse {int((sign * (vc - pre) < 0).sum())}/{len(lines)})")
    if ref:
        print("\nProsody z-scores (median per set; robust z vs nEMO reference, 0 = corpus median)")
        print("| set | " + " | ".join(PZ) + " |")
        print("|---|" + "---|" * len(PZ))
        for s, rs in sets:
            zz = [r["pz"] for r in rs if "pz" in r]
            print(f"| {s} | " + " | ".join(f"{np.median([z[k] for z in zz]):+.1f}" for k in PZ) + " |")


if __name__ == "__main__":
    main()
