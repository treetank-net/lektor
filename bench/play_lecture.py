"""Does a lecturing sentence carry more melody? (the owner's guess, 2026-12-29). Usage: x BENCH -> listen/pouczenia
LECT = numbers of sentences in table("dulska") marked as lecturing (a maxim, a moral, "one should") FROM THE TEXT ALONE before any measuring; sentences the owner had judged are left out. Everything against the other sentences (8+ syllables, no questions) of the same character, length evened out.
melody = mean step between neighbouring words, st; range = 5 to 95 %, st; fall = first fifth minus last fifth, st; start = height of the first fifth; tempo = syllables per s; loud = dB."""
import html, subprocess
import numpy as np
from play_openers import C, F
from play_sheet import table, usual
O = C.parent.parent / "listen/pouczenia"; HEARD = {608, 700, 1910, 2306, 2312, 953}
LECT = [342, 359, 363, 483, 524, 590, 595, 596, 600, 603, 609, 610, 611, 612, 626, 641, 704, 707, 708, 710, 717, 718, 719, 720, 721, 756, 765, 795, 896, 922, 957, 1011, 1177, 1183, 1584, 1606, 1607, 1614, 1640, 1642, 1647, 1648, 1651, 1797, 805, 1525, 1528, 2102, 2133, 2315, 2364, 2386, 2391, 2393, 2406, 2414, 159, 1277, 1360, 1413, 1908, 1909, 1914, 1941]
K = table("dulska"); M = ["melody", "range", "fall", "start", "tempo", "loud"]


def near(W):
    """Heights for drawing: a word without its own (w, z, whispered) stands with the next one."""
    q = [w[1] for w in W]
    for i in range(len(q) - 1, -1, -1):
        if q[i] != q[i]: q[i] = next((x for x in q[i + 1:] if x == x), next((x for x in q[:i][::-1] if x == x), 0))
    return q


def rows():
    R = []
    for i, s in enumerate(K):
        g = [w[1] for w in s["words"] if w[1] == w[1]]
        if s["n"] < 8 or s["mark"][:1] == "?" or i in HEARD or len(g) < 3 or s["who"] not in ("DULSKA", "JULIASIEWICZOWA", "MELA"): continue
        R.append(dict(i=i, who=s["who"], L=i in LECT, n=s["n"], melody=np.abs(np.diff(g)).mean(), range=s["top"] - s["low"], fall=s["start"] - s["stop"], start=s["start"], tempo=s["tempo"], loud=s["loud"]))
    for w in {r["who"] for r in R}:
        G = [r for r in R if r["who"] == w]; x = np.log([r["n"] for r in G])
        for k in M:
            y = np.array([r[k] for r in G]); e = y - np.polyval(np.polyfit(x, y, 1), x)
            for r, v in zip(G, e / e.std()): r["z_" + k] = v
    return R


if __name__ == "__main__":
    R = rows(); L = np.array([r["L"] for r in R]); who = np.array([r["who"] for r in R]); rng = np.random.default_rng(0); print("lecturing", L.sum(), "others", (~L).sum())
    for k in M:
        z = np.array([r["z_" + k] for r in R]); d = z[L].mean() - z[~L].mean(); q = []
        for _ in range(4000):
            p = L.copy()
            for w in set(who): j = np.flatnonzero(who == w); p[j] = L[rng.permutation(j)]
            q.append(z[p].mean() - z[~p].mean())
        print(f"{k:7s} difference {d:+.2f} spreads, p {np.mean(np.abs(q) >= abs(d)):.3f} | " + "  ".join(f"{w[:5]} {np.mean([r[k] for r in R if r['who'] == w and r['L']]):.1f} vs {np.mean([r[k] for r in R if r['who'] == w and not r['L']]):.1f}" for w in ("DULSKA", "JULIASIEWICZOWA", "MELA")))
    Q = sorted([r for r in R if r["L"] and r["who"] == "DULSKA" and r["n"] >= 10], key=lambda r: r["z_melody"] + r["z_range"]); pick = [x for ab in zip(Q[-3:][::-1], Q[:3]) for x in ab]; O.mkdir(parents=True, exist_ok=True); U = usual(K); h = ""
    for n, r in enumerate(pick, 1):
        s = K[r["i"]]; a, b = s["t0"] - .2, s["t1"] + .3; nx = K[r["i"] + 1] if r["i"] + 1 < len(K) else None; b = min(b, nx["t0"] - .02) if nx and nx["act"] == s["act"] else b
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][s['act']]}.mp3"), "-af", f"afade=in:d=0.05,afade=out:st={b - a - .1:.2f}:d=0.1", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True)
        u = U[s["who"]][0]; h += f"<section><h2>{n}</h2><audio controls preload='none' src='{n}.mp3'></audio><div class='t'>" + " ".join('<span style="transform:translateY(%dpx)">%s</span>' % (-3.2 * np.clip(q - u, -12, 12), html.escape(v[0])) for v, q in zip(s["words"], near(s["words"]))) + "</div></section>"; print(n, r["i"], "melody %.1f range %.1f" % (r["melody"], r["range"]), " ".join(v[0] for v in s["words"]))
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Pouczenia</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:0 0 6px}}section{{margin:32px 0 44px}}audio{{width:100%}}.t{{padding:34px 0;line-height:2.6}}.t span{{display:inline-block}}</style>
<h1>Pouczenia</h1><p>Z tekstu każde z tych zdań to pouczenie. Czy tak samo brzmi? Numery nieparzyste mają dużo melodii, parzyste mało.</p>{h}""")
