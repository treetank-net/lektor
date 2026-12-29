"""Has Juliasiewiczowa's HIDDEN anger a pattern of its own? Usage: x BENCH -> listen/ukryty
Examples: six stretches of her act 2 quarrel the owner called hidden anger (listen/klotnia without no. 6). Pattern = their mean minus the mean of her other pieces; each stretch left out in turn; its pieces against all her pieces outside the quarrel, AUC .5 = chance, higher = better.
The length of the piece is regressed out first: without that the likeness mostly followed the length (correlation .73).
Control for "it only learns the same scene": the same exam on every other run of her pieces of the same number, in the same split, anywhere in the play. If those do as well, the pattern is the scene, not the anger."""
import html, subprocess
import numpy as np
from firm_all import C, space
from play_deep import auc
from play_openers import F
L = C.parent.parent / "listen/ukryty"; T = [(1895, 1902), (1924, 1931), (1979, 1987), (2005, 2020), (2081, 2091), (2349, 2358)]

if __name__ == "__main__":
    H, who, U, PL = space(); J = np.array(sorted(np.flatnonzero(who == "JULIASIEWICZOWA"), key=lambda j: (U[j]["act"], U[j]["t0"]))); V = H[J]; act = np.array([U[j]["act"] for j in J]); t = np.array([U[j]["t0"] for j in J]); dur = np.array([U[j]["t1"] - U[j]["t0"] for j in J])
    A = np.c_[np.ones(len(J)), np.log(dur), np.log(dur) ** 2]; V = V - A @ np.linalg.lstsq(A, V, rcond=None)[0]  # without what follows from the length alone
    quar = (act == 1) & (t > 1890) & (t < 2365); G = [np.flatnonzero((act == 1) & (t >= a - .5) & (t < b)) for a, b in T]
    def exam(G, rest):
        s, z = [], []; m = V[rest].mean(0)
        for i, g in enumerate(G): p = V[np.concatenate([q for k, q in enumerate(G) if k != i])].mean(0) - m; r = V @ p; s.append([np.mean(r[rest] < r[x]) for x in g])
        return float(np.mean(np.concatenate(s)))
    e = exam(G, np.flatnonzero(~quar)); sizes = [len(g) for g in G]; N = sum(sizes); ctl = []
    print("pieces per stretch", sizes, "| her pieces in the quarrel", quar.sum())
    span = quar.sum()
    for st in range(0, len(J) - span):
        run = np.arange(st, st + span)
        if quar[run].any() or len(set(act[run])) > 1: continue
        pick = np.linspace(0, span - 1, N).astype(int); parts = np.split(run[pick], np.cumsum(sizes)[:-1]); ctl.append(exam(parts, np.setdiff1d(np.arange(len(J)), np.r_[run, np.flatnonzero(quar)])))
    print(f"hidden anger, stretch left out {e:.2f}; other runs of hers: middle {np.median(ctl):.2f}, highest {max(ctl):.2f}, as good or better {100 * np.mean(np.array(ctl) >= e):.0f} % of {len(ctl)} (overlapping) runs")
    s = V @ (V[np.concatenate(G)].mean(0) - V[~quar].mean(0)); ok = [i for i in range(len(J)) if not quar[i] and not (act[i] == 1 and 1800 < t[i] < 2425) and 2 <= dur[i] <= 3.2 and len(U[J[i]]["text"].split()) >= 4]; o = sorted(ok, key=lambda i: -s[i]); print(len(ok), "pieces, against length %.2f" % np.corrcoef(s[ok], dur[ok])[0, 1]); L.mkdir(parents=True, exist_ok=True); h = ""
    for k, i in enumerate(o[:4] + o[-4:], 1):
        u = U[J[i]]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={dur[i] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
        h += {1: "<h2>Najbardziej podobne do ukrytego gniewu</h2>", 5: "<h2>Najmniej podobne</h2>"}.get(k, "") + f"<p><b>{k}.</b> {html.escape(u['text'])}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(" ", k, f"act {u['act'] + 1} {u['t0']:.0f} {dur[i]:.1f}s {s[i]:+.2f}", u["text"])
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Ukryty gniew</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Ukryty gniew Juliasiewiczowej</h1><p>Wybrane po dźwięku, spoza kłótni z Dulską.</p>{h}""")
