"""Aligned prosody plausibility: per-syllable duration and pitch checks of clips against a reference corpus, both in
the bank format of bench/pl_align.py (words[].syl[] with t0/t1, from_end, voiced, st). Language-agnostic as far as
the bank is (the syllabifier/aligner adapters live in pl_align.py); needs the clip's text.

  naturalness_aligned.py REF_BANK.jsonl CLIPS_BANK.jsonl [--out JSON] [--worst N]

Per syllable: dz = robust z of log(syllable duration / the line's median syllable duration), against reference
syllables of the same class (line-final / word-penultimate / word-final / other) and letter-count bucket (1-2, 3, 4+).
|dz| > 2 = "oddly stretched (+) or squeezed (-)" compared to how the corpus speakers time that kind of syllable.
Per line: share of syllables with |dz| > 2 (lower = better), step_p = share of the reference's neighbour-syllable
pitch steps that are smaller than this line's largest step (1.0 = larger than any step in the corpus), cv = SD/mean of
syllable durations, range = p90-p10 of syllable st, end = last minus previous voiced syllable st.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def sylls(u):
    out = []
    ws = u["words"]
    for wi, w in enumerate(ws):
        for s in w["syl"]:
            out.append({**s, "w": w["w"], "wi": wi})
    if out:
        out[-1]["line_final"] = True
    return out


def cls(s):
    letters = len(s["syl"])
    b = "1-2" if letters <= 2 else ("3" if letters == 3 else "4+")
    c = "final" if s.get("line_final") else ("penult" if s["from_end"] == 1 else ("wfinal" if s["from_end"] == 0 else "other"))
    return c + "|" + b


def line_feats(u):
    ss = sylls(u)
    d = np.array([max(s["t1"] - s["t0"], 0.02) for s in ss])
    md = np.median(d)
    st = [s["st"] if (s.get("st") is not None and s.get("voiced", 0) >= 0.5 and abs(s["st"]) <= 12) else None for s in ss]
    steps = [abs(b - a) for a, b in zip(st, st[1:]) if a is not None and b is not None]
    vst = [x for x in st if x is not None]
    return ss, np.log(d / md), steps, vst


def contour(u, n=8, tail=None):
    """The line's syllable pitch (st, voiced >= 0.5, |st| <= 12) interpolated over unvoiced syllables, resampled to n
    points (or its last `tail` syllables), minus its mean: the melody's shape regardless of the voice's level."""
    st = [s["st"] if (s.get("st") is not None and s.get("voiced", 0) >= 0.5 and abs(s["st"]) <= 12) else np.nan
          for s in sylls(u)]
    y = np.array(st, float)
    if len(y) < 6 or np.isfinite(y).mean() < 0.6:
        return None
    x = np.arange(len(y))
    ok = np.isfinite(y)
    y = np.interp(x, x[ok], y[ok])
    c = y[-tail:] if tail else np.interp(np.linspace(0, len(y) - 1, n), x, y)
    return c - c.mean()


def knn(c, bank, k=5):
    """Mean RMS distance (st) from a shape to its k nearest corpus shapes (lower = a melody corpus speakers make)."""
    if c is None or not len(bank):
        return None
    d = np.sqrt(((bank - c) ** 2).mean(1))
    return float(np.sort(d)[:k].mean())


PUNCT = re.compile(r"[,;:.!?\u2013\u2014-]$")


def model_z(u, model, phones):
    """Duration residuals under patterns' within-line model (pl_prosody_stats.py): log syllable duration predicted
    from position (penultimate, word-final, one-syllable word, line-final word, word before punctuation or a pause,
    line-initial) and phone count, all relative to the line's mean; z = residual / the corpus residual SD."""
    f = {k: np.log(v["factor"]) for k, v in model["duration"]["factors_fixed_end"].items()}
    sd = model["duration"]["residual_sd_log"]
    raw = u.get("raw_text", "").split()
    ws = u["words"]
    punct = [bool(PUNCT.search(raw[i])) if i < len(raw) and len(raw) == len(ws) else False for i in range(len(ws))]
    rows = []
    for wi, w in enumerate(ws):
        n = len(w["syl"])
        gap = ws[wi + 1]["t0"] - w["t1"] if wi + 1 < len(ws) else 0.0
        last_w = wi == len(ws) - 1
        for j, sy in enumerate(w["syl"]):
            fe = sy["from_end"]
            mono, wfin = n == 1, fe == 0
            x = {"penult": float(not mono and fe == 1), "final_poly": float(not mono and wfin), "mono": float(mono),
                 "utt_final": float(wfin and last_w), "comma_final": float(wfin and punct[wi] and not last_w),
                 "pause_final": float(wfin and not last_w and not punct[wi] and gap > 0.1),
                 "utt_final_penult": float(last_w and not mono and fe == 1),
                 "utt_initial": float(wi == 0 and j == 0), "phones": float(phones(sy["syl"]))}
            pred = sum(f[k] * v for k, v in x.items() if k in f)
            rows.append((np.log(max(sy["t1"] - sy["t0"], 0.03)), pred))
    y = np.array([r[0] for r in rows])
    pr = np.array([r[1] for r in rows])
    res = (y - y.mean()) - (pr - pr.mean())
    return res / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("clips")
    ap.add_argument("--out")
    ap.add_argument("--worst", type=int, default=3)
    ap.add_argument("--model", help="patterns' pl_prosody_model.json: duration z from its within-line model")
    a = ap.parse_args()
    model = json.load(open(a.model)) if a.model else None
    if model:
        sys.path.insert(0, str(Path(__file__).parent))
        from pl_prosody_stats import phones
    by = defaultdict(list)
    allsteps, cvs, ranges, ends = [], [], [], []
    for l in open(a.ref):
        u = json.loads(l)
        if u.get("flags") and "low_score" in u["flags"]:
            continue
        ss, ld, steps, vst = line_feats(u)
        for s, x in zip(ss, ld):
            by[cls(s)].append(x)
        allsteps += steps
        d = np.exp(ld)
        cvs.append(d.std() / d.mean())
        if len(vst) >= 3:
            ranges.append(np.percentile(vst, 90) - np.percentile(vst, 10))
            ends.append(vst[-1] - vst[-2])
    shapes = np.array([c for c in (contour(json.loads(l)) for l in open(a.ref)) if c is not None])
    tails = np.array([c for c in (contour(json.loads(l), tail=4) for l in open(a.ref)) if c is not None])
    stat = {}
    for k, v in by.items():
        v = np.array(v)
        m = np.median(v)
        stat[k] = (m, max(1.4826 * np.median(np.abs(v - m)), 0.05), len(v))
    allsteps = np.sort(allsteps)
    print(f"reference: {sum(x[2] for x in stat.values())} syllables; step p50/p90/p99 "
          f"{np.percentile(allsteps, 50):.1f}/{np.percentile(allsteps, 90):.1f}/{np.percentile(allsteps, 99):.1f} st; "
          f"cv p10/50/90 {np.percentile(cvs, 10):.2f}/{np.median(cvs):.2f}/{np.percentile(cvs, 90):.2f}; "
          f"range p10/50/90 {np.percentile(ranges, 10):.1f}/{np.median(ranges):.1f}/{np.percentile(ranges, 90):.1f}; "
          f"end p10/50/90 {np.percentile(ends, 10):+.1f}/{np.median(ends):+.1f}/{np.percentile(ends, 90):+.1f}")
    res = {}
    for l in open(a.clips):
        u = json.loads(l)
        ss, ld, steps, vst = line_feats(u)
        if model:
            dz = model_z(u, model, phones)
        else:
            dz = []
            for s, x in zip(ss, ld):
                m, sc, _ = stat.get(cls(s), (0.0, 0.3, 0))
                dz.append((x - m) / sc)
            dz = np.array(dz)
        d = np.exp(ld)
        smax = max(steps) if steps else 0.0
        r = {"n_syl": len(ss), "odd_share": float((np.abs(dz) > 2).mean()), "dz_rms": float(np.sqrt(np.mean(dz ** 2))),
             "step_max": float(smax), "step_p": float(np.searchsorted(allsteps, smax) / len(allsteps)),
             "cv": float(d.std() / d.mean()), "max_med": float(d.max() / np.median(d)),
             "range": float(np.percentile(vst, 90) - np.percentile(vst, 10)) if len(vst) >= 3 else None,
             "end": float(vst[-1] - vst[-2]) if len(vst) >= 2 else None,
             "shape_knn": knn(contour(u), shapes), "tail_knn": knn(contour(u, tail=4), tails),
             "worst": [(ss[k]["syl"], ss[k]["w"], round(float(dz[k]), 1)) for k in np.argsort(-np.abs(dz))[:a.worst]],
             "score": u.get("score")}
        res[u["file_id"]] = r
    groups = defaultdict(list)
    for k, r in res.items():
        g = k.split("_", 1)[1] if "_" in k else "all"
        groups[g if g in ("edge", "dirgpre", "cdirg", "dirgfitpre", "cdirgfit") else "corpus"].append(r)
    print("| set | n | odd_share | dz_rms | max/med | step_max st | step_p | cv | range st | end st | shape_knn st | tail_knn st | align score |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g, rs in groups.items():
        f = lambda c: np.mean([r[c] for r in rs if r[c] is not None]) if any(r[c] is not None for r in rs) else np.nan
        print(f"| {g} | {len(rs)} | {f('odd_share'):.2f} | {f('dz_rms'):.2f} | {f('max_med'):.2f} | {f('step_max'):.1f} | {f('step_p'):.2f} | "
              f"{f('cv'):.2f} | {f('range'):.1f} | {f('end'):+.1f} | {f('shape_knn'):.2f} | {f('tail_knn'):.2f} | {f('score'):.2f} |")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
