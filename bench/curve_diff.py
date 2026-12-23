"""What the owner changed in the curve editor: per syllable, median and peak before -> after (st against the clip's median), peak place, length.
  venv/od/bin/python bench/curve_diff.py BENCH 52 54"""
import sys
from pathlib import Path
ids = [int(x) for x in sys.argv[2:]]
sys.argv = ["x", sys.argv[1], "0"]
sys.path.insert(0, str(Path(__file__).parent))
from curve_editor import full, json, last, line, np, O, render, track  # noqa: E402
for i in ids:
    v = last(i)
    L = line(i, v["clip"])["pub"]
    v["fac"] = full(v["fac"], L["segs"])
    n = len((O / f"{i:04d}.jsonl").read_text().splitlines())
    t, st = np.array(L["t"]), np.array([np.nan if x is None else x for x in L["st"]])
    p0, p1 = np.array(L["pts"]), np.array(sorted(v["pts"]))
    f = lambda P: np.interp(t, P[:, 0], P[:, 1])
    new = st + f(p1) - f(p0)
    print(f"\n{i} {L['text']} | {n} versions, good={v['good']}, note={v['note']!r}, points {len(p0)} -> {len(p1)}")
    print(f"length {L['dur']:.2f} -> {sum(k if s.get('p') else (s['b'] - s['a']) * k for s, k in zip(L['segs'], v['fac'])):.2f} s; range (5-95 %) {np.subtract(*np.nanpercentile(st, [95, 5])):.1f} -> {np.subtract(*np.nanpercentile(new, [95, 5])):.1f} st; median {np.nanmedian(new) - np.nanmedian(st):+.1f} st")
    A = [(a, y) for a, y in L["actor"] if y is not None]
    print("actor range %.1f st" % np.subtract(*np.percentile([y for _, y in A], [95, 5])), " actor by tenths:", " ".join(f"{np.median([y for a, y in A if k / 10 <= a < (k + 1) / 10] or [np.nan]):+.0f}" for k in range(10)))
    for s, k in zip(L["segs"], v["fac"]):
        w = (t >= s["a"]) & (t < s["b"]) & np.isfinite(st)
        if not s["s"] or w.sum() < 2:
            print(f"  {s['s'] or '(pause)':8} {s['b'] - s['a']:.2f} s x{k:.2f}")
            continue
        pk = lambda y: (t[w][y[w].argmax()] - s["a"]) / (s["b"] - s["a"])
        mv = lambda y: y[w][-2:].mean() - y[w][:2].mean()
        print(f"  {s['s']:8} {s['b'] - s['a']:.2f} s x{k:.2f}  mid {np.median(st[w]):+5.1f} -> {np.median(new[w]):+5.1f}  peak {st[w].max():+5.1f} -> {new[w].max():+5.1f}  at {pk(st):.2f} -> {pk(new):.2f}  start-to-end {mv(st):+5.1f} -> {mv(new):+5.1f}", "ACCENT" if s["acc"] else "")
    G = [json.loads(x) for x in (O / f"{i:04d}.jsonl").read_text().splitlines()]
    g = [k for k, x in enumerate(G) if x["good"]]
    print("approved versions:", g, "| last equals the approved one:", bool(g) and G[g[-1]]["pts"] == v["pts"] and G[g[-1]]["fac"] == v["fac"], "| time", G[0]["time"][11:], "to", G[-1]["time"][11:])
    # the actor's curve laid over the whole line, first to last syllable, no matching of words
    syl = [(s, k) for s, k in zip(L["segs"], v["fac"]) if s["s"]]
    a, b = syl[0][0]["a"], syl[-1][0]["b"]
    act = np.interp((t - a) / (b - a), [x for x, _ in A], [y for _, y in A])
    ok = np.isfinite(st) & (t >= a) & (t < b)
    print("likeness to the actor's curve (correlation, 1 = same shape): before %.2f, after %.2f" % (np.corrcoef(st[ok], act[ok])[0, 1], np.corrcoef(new[ok], act[ok])[0, 1]))
