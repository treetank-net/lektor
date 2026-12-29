"""Where does Dulska's anger pattern stop working? Usage: x BENCH -> listen/drabinka: eight of her pieces at even steps from the most to the least alike, the extremes already heard left out.
Pattern as in firm_own.py plus the eight pieces the owner confirmed (listen/dulska_gniew). 1.4-2.6 s, 3+ words, 20 s away from everything judged."""
import html, subprocess
import numpy as np
from firm_all import C, space
from play_openers import F
L = C.parent.parent / "listen/drabinka"; YES = [(2, 1055), (1, 578), (1, 2141), (0, 2149)]; NO = [(0, 2913), (1, 2160), (0, 1190), (0, 1616)]

if __name__ == "__main__":
    H, who, U, PL = space(); J = np.flatnonzero(who == "DULSKA"); dur = np.array([u["t1"] - u["t0"] for u in U]); P = {0: [], 1: []}
    for a, p, q, y in PL:
        G = [j for j in J if U[j]["act"] == a and min(U[j]["t1"], q) - max(U[j]["t0"], p) > .5]
        if G: P[y].append(H[G].mean(0))
    near = lambda a, t: min((j for j in J if U[j]["act"] == a), key=lambda j: abs(U[j]["t0"] - t)); heard = {1: [near(*x) for x in YES], 0: [near(*x) for x in NO]}
    for y in (0, 1): P[y] += list(H[heard[y]])
    print(len(P[1]), "angry,", len(P[0]), "others"); s = H @ (np.mean(P[1], 0) - np.mean(P[0], 0)); old = [(U[j]["act"], U[j]["t0"], U[j]["t1"]) for j in heard[0] + heard[1]] + [tuple(x[:3]) for x in PL]
    K = [j for j in J if 1.4 <= dur[j] <= 2.6 and len(U[j]["text"].split()) >= 3 and not any(a == U[j]["act"] and p - 20 < U[j]["t0"] < q + 20 for a, p, q in old)]; o = sorted(K, key=lambda j: -s[j]); pick = [o[int(round(i))] for i in np.linspace(0, len(o) - 1, 8)]; print(len(K), "pieces, against length %.2f" % np.corrcoef(s[K], dur[K])[0, 1]); L.mkdir(parents=True, exist_ok=True); h = ""
    for k, j in enumerate(pick, 1):
        u = U[j]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={dur[j] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
        h += f"<p><b>{k}.</b> {html.escape(u['text'])}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(" ", k, f"act {u['act'] + 1} {u['t0']:.0f} {dur[j]:.1f}s {s[j]:+.2f} pct {100 * np.mean(s[J] < s[j]):.0f}", u["text"])
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drabinka gniewu</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Drabinka gniewu Dulskiej</h1><p>Według modelu od najbardziej gniewnego (1) do najmniej (8). Od którego numeru gniewu już nie słychać?</p>{h}""")
