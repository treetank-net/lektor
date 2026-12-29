"""Dulska's own angry pattern: control and a listening page. Usage: x BENCH
Pattern = mean of her places judged angry minus mean of her places judged not angry (space of firm_all.py). Control: the same left-out exam with the labels shuffled 500 times. -> listen/dulska_gniew: four pieces most like it, four least; 1.4-2.6 s, 3+ words, 60 s away from every judged place."""
import html, subprocess
import numpy as np
from firm_all import C, space
from play_deep import auc
from play_openers import F
L = C.parent.parent / "listen/dulska_gniew"

if __name__ == "__main__":
    H, who, U, PL = space(); P = []
    for a, p, q, y in PL:
        G = [j for j, u in enumerate(U) if u["act"] == a and min(u["t1"], q) - max(u["t0"], p) > .5]
        lap = lambda k: sum(min(U[j]["t1"], q) - max(U[j]["t0"], p) for j in G if who[j] == k)  # the character who speaks longest in the place
        if G and max(set(who[G]), key=lap) == "DULSKA": P.append((a, p, y, H[[j for j in G if who[j] == "DULSKA"]].mean(0)))
    V = np.array([p[3] for p in P]); y = np.array([p[2] for p in P]); far = np.array([[p[0] != q[0] or abs(p[1] - q[1]) > 60 for q in P] for p in P]); g = np.random.default_rng(0)
    def exam(z): return auc(np.array([V[i] @ (V[far[i] & (z == 1)].mean(0) - V[far[i] & (z == 0)].mean(0)) for i in range(len(z))]), z)
    e = exam(y); sh = np.array([exam(g.permutation(y)) for _ in range(500)]); print(f"left out {e:.2f}; shuffled labels: middle {np.median(sh):.2f}, 5 % above {np.percentile(sh, 95):.2f}, as good or better {100 * np.mean(sh >= e):.1f} %")
    s = H @ (V[y == 1].mean(0) - V[y == 0].mean(0)); dur = np.array([u["t1"] - u["t0"] for u in U]); J = [j for j in np.flatnonzero(who == "DULSKA") if 1.4 <= dur[j] <= 2.6 and len(U[j]["text"].split()) >= 3 and not any(a == U[j]["act"] and p - 60 < U[j]["t0"] < q + 60 for a, p, q, _ in PL)]; o = sorted(J, key=lambda j: -s[j]); print(len(J), "pieces; likeness against length %.2f" % np.corrcoef(s[J], dur[J])[0, 1]); L.mkdir(parents=True, exist_ok=True); h = ""
    for k, j in enumerate(o[:4] + o[-4:], 1):
        u = U[j]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={dur[j] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
        h += {1: "<h2>Najbardziej podobne do jej gniewu</h2>", 5: "<h2>Najmniej podobne</h2>"}.get(k, "") + f"<p><b>{k}.</b> {html.escape(u['text'])}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(k, f"act {u['act'] + 1} {u['t0']:.0f} {dur[j]:.1f}s {s[j]:+.2f}", u["text"])
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gniew Dulskiej</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Gniew Dulskiej</h1><p>Wybrane po dźwięku, według jej miejsc, które mają już Twoją ocenę.</p>{h}""")
