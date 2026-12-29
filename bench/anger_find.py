"""The detector of anger_far.py (learned on English-speaking actors, layer 7 = best on CREMA) over the whole play. Usage: x BENCH -> prints the judged places again with the right character and by their angriest short piece; listen/gniew_model = the four angriest pieces and four from the middle, not judged before, chosen by the numbers alone (2+ words, 1.3 s or more, at most two of one character in each group)."""
import html, json, subprocess
import numpy as np
from anger_far import fit, own, unit
from play_deep import auc
from play_openers import C, F, words
O = C.parent.parent / "out"; L = C.parent.parent / "listen/gniew_model"; LAYER = 7

if __name__ == "__main__":
    cr, du = np.load(O / "heard_crema.npz"), np.load(O / "heard_dulska.npz"); PL = json.load(open(C / "places.json")); n = len(PL); U = json.load(open(C / "unclear.json")); y = np.array([p[3] for p in PL]); who = du["who"][n:]; D = du["h"][:, LAYER].astype(np.float32); X, _ = words("dulska")
    w, m0 = fit(own(cr["h"][:, LAYER].astype(np.float32), cr["who"]).astype(float), (cr["emo"] == "ANG").astype(int)); m = {k: (D[n:][who == k].mean(0), D[n:][who == k].std(0) + 1e-6) for k in set(who)}; sc = lambda v, k: float((unit(((v - m[k][0]) / m[k][1])[None].astype(float))[0] - m0) @ w)
    piece = np.array([sc(v, k) for v, k in zip(D[n:], who)]); pct = np.array([100 * np.mean(piece[who == k] < s) for s, k in zip(piece, who)]); whole, top, back = [], [], 0
    for i, (a, p, q, l) in enumerate(PL):
        g = [x["who"] for x in X if x["act"] == a and p - .3 <= x["t0"] < q]; k = max(set(g), key=g.count); whole.append(sc(D[i], k)); G = [j for j, u in enumerate(U) if u["act"] == a and u["who"] == k and min(u["t1"], q) - max(u["t0"], p) > .6]; top.append(max([pct[j] for j in G], default=np.nan))
    whole, top = np.array(whole), np.array(top); ok = top == top; g = np.random.default_rng(0)
    for name, s, z in (("whole place, right character", whole, y), ("its angriest piece", top[ok], y[ok])):
        I, K = np.flatnonzero(z == 1), np.flatnonzero(z == 0); b = [auc(s[i], z[i]) for i in (np.r_[g.choice(I, len(I)), g.choice(K, len(K))] for _ in range(1000))]; print(f"{name}: AUC {auc(s, z):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}] ({len(I)} / {len(K)})")
    free = [j for j, u in enumerate(U) if len(u["text"].split()) >= 2 and u["t1"] - u["t0"] >= 1.3 and not any(u["act"] == a and u["t0"] < q and u["t1"] > p for a, p, q, _ in PL)]; hot = sorted(free, key=lambda j: -piece[j]); mid = sorted(free, key=lambda j: abs(pct[j] - 50)); pick = []
    for G in (hot, mid):
        t = []
        for j in G:
            if len(t) < 4 and sum(U[i]["who"] == U[j]["who"] for i in t) < 2: t.append(j)
        pick += t
    L.mkdir(parents=True, exist_ok=True); h = ""
    for k, j in enumerate(pick, 1):
        u = U[j]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={u['t1'] - u['t0'] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
        h += {1: "<h2>Najbardziej gniewne według modelu</h2>", 5: "<h2>Ze środka, zwykłe</h2>"}.get(k, "") + f"<p><b>{k}. {u['who'].capitalize()}:</b> {html.escape(u['text'])}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(k, f"act {u['act'] + 1} {u['t0']:.0f} {u['who'][:8]} {piece[j]:+.2f} pct {pct[j]:.0f}", u["text"])
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gniew według modelu</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Gniew według modelu</h1><p>Model uczył się tylko na angielskojęzycznych aktorach. Gdzie słychać gniew?</p>{h}""")
