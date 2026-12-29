"""Juliasiewiczowa's quarrel with Dulska in act 2, cut by the TEXT (the owner asked whether she has a reason to be angry; the sound had pointed elsewhere). Usage: x BENCH -> scores of the quarrel against her other pieces, listen/klotnia.
Percentile among all her pieces, higher = angrier; 50 = her middle. English-trained = anger_far.py layer 7; like Dulska = Dulska's own pattern (firm_own.py)."""
import html, json, subprocess
import numpy as np
from anger_far import fit, own
from firm_all import C, O, space
from play_deep import auc
from play_openers import F
L = C.parent.parent / "listen/klotnia"; T = [(1895, 1902), (1924, 1931), (1979, 1987), (2005, 2020), (2081, 2091), (2332, 2345), (2349, 2358)]

if __name__ == "__main__":
    H, who, U, PL = space(); n = len(PL); cr, du = np.load(O / "heard_crema.npz"), np.load(O / "heard_dulska.npz"); w, m0 = fit(own(cr["h"][:, 7].astype(np.float32), cr["who"]).astype(float), (cr["emo"] == "ANG").astype(int)); far = (own(du["h"][n:, 7].astype(np.float32), who) - m0) @ w; J = np.flatnonzero(who == "JULIASIEWICZOWA"); du_ = np.flatnonzero(who == "DULSKA")
    G = {v: [j for j in du_ if any(a == U[j]["act"] and min(U[j]["t1"], q) - max(U[j]["t0"], p) > .5 and y == v for a, p, q, y in PL)] for v in (0, 1)}; dul = H @ (H[G[1]].mean(0) - H[G[0]].mean(0)); pc = lambda s, j: 100 * np.mean(s[J] < s[j]); L.mkdir(parents=True, exist_ok=True); h = ""; Q = []
    for k, (a, b) in enumerate(T, 1):
        g = [j for j in J if U[j]["act"] == 1 and a - .5 <= U[j]["t0"] < b]; Q += g; t0, t1 = U[g[0]]["t0"], U[g[-1]]["t1"]; t = " ".join(U[j]["text"] for j in g); print(k, f"{t0:.0f}-{t1:.0f}", "English-trained", [round(pc(far, j)) for j in g], "like Dulska", [round(pc(dul, j)) for j in g], t[:150])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0 - .05:.2f}", "-to", f"{t1 + .05:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][1]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={t1 - t0:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True); h += f"<p><b>{k}.</b> {html.escape(t)}</p><audio controls preload='none' src='{k}.mp3'></audio>"
    z = np.isin(J, Q).astype(int); print(f"{z.sum()} quarrel pieces against her other {len(z) - z.sum()}: AUC English-trained {auc(far[J], z):.2f}, like Dulska {auc(dul[J], z):.2f}")
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Kłótnia Juliasiewiczowej</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}p{{margin:24px 0 4px}}audio{{width:100%}}</style><h1>Kłótnia Juliasiewiczowej z Dulską</h1><p>Tym razem wybrane po tekście. Gdzie słychać gniew?</p>{h}""")
