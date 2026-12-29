"""Real pieces of Dulska in which unclear.py hears the most swallowed vowels, tempo taken away. Usage: x BENCH -> listen/polkniete; prints how far "swallowed" is only fast speech and whether places the owner called angry have more of it.
Page: four with the most, two with the least, of pieces of 4+ words not judged by the owner, at most two per character; chosen by the numbers alone."""
import html, json, subprocess
import numpy as np
from play_openers import C, F, VOW
from play_say import ANGER, OTHER, SENT
O = C.parent.parent / "listen/polkniete"

if __name__ == "__main__":
    from play_sheet import table; T = table("dulska")
    for i, l in SENT.items(): (ANGER if l == "anger" else OTHER).append((T[i]["act"], T[i]["t0"], T[i]["t1"]))
    A = json.load(open(C / "unclear.json")); syl = np.array([sum(c in VOW for c in a["text"].lower()) for a in A]); d = np.array([a["t1"] - a["t0"] - .2 for a in A]); X = np.c_[np.ones(len(A)), np.log(np.maximum(syl, 1) / d), np.log(d)]
    for k in ("swallowed", "tremble", "airy", "muffled", "rough"):
        y = np.array([a[k] for a in A]); r = np.empty(len(A))
        for w in {a["who"] for a in A}: q = np.array([a["who"] == w for a in A]); z = y[q] - (X[q] @ np.linalg.lstsq(X[q], y[q], rcond=None)[0] if q.sum() > 30 else y[q].mean()); r[q] = z / (z.std() + 1e-6)
        for a, v in zip(A, r): a["r_" + k] = float(v)
        lab = lambda S: np.array([np.mean(v) for v in ([a["r_" + k] for a in A if a["act"] == c and min(a["t1"], q) - max(a["t0"], p) > .5 * min(q - p, a["t1"] - a["t0"])] for c, p, q in S) if v]); u, v = lab(ANGER), lab(OTHER); auc = lambda u, v: np.mean([(a > b) + .5 * (a == b) for a in u for b in v]); g = np.random.default_rng(0); b = [auc(g.choice(u, len(u)), g.choice(v, len(v))) for _ in range(500)]
        print(f"{k:10s} corr with syllables/s {np.corrcoef(y, X[:, 1])[0, 1]:+.2f}   tempo taken away: angry places {u.mean():+.2f} (n {len(u)}), others {v.mean():+.2f} (n {len(v)}), AUC {auc(u, v):.2f} [{np.percentile(b, 2.5):.2f} {np.percentile(b, 97.5):.2f}]")
    free = [a for a in A if len(a["text"].split()) >= 4 and not any(a["act"] == c and a["t0"] < q and a["t1"] > p for c, p, q in ANGER + OTHER)]; free.sort(key=lambda a: -a["r_swallowed"])
    def take(G, n):
        out = []
        for a in G:
            if len(out) < n and sum(b["who"] == a["who"] for b in out) < 2: out.append(a)
        return out
    O.mkdir(parents=True, exist_ok=True); h = ""
    for n, a in enumerate(take(free, 4) + take(free[::-1], 2), 1):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a['t0']:.2f}", "-to", f"{a['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][a['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={a['t1'] - a['t0'] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True)
        h += {1: "<h2>Najbardziej połknięte</h2>", 5: "<h2>Najwyraźniejsze</h2>"}.get(n, "") + f"<p><b>{n}. {a['who'].capitalize()}:</b> {html.escape(a['text'])}</p><audio controls preload='none' src='{n}.mp3'></audio>"; print(n, f"act {a['act'] + 1} {a['t0']:.1f} {a['who'][:8]} {a['r_swallowed']:+.1f}", a["text"])
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Połknięte samogłoski</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style>
<h1>Połknięte samogłoski</h1><p>Program szukał miejsc takich jak „pubwlika” i „chcsz”. Czy słychać tam połykanie i czy to gniew?</p>{h}""")
