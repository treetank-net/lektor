"""Staircase melody in the play: a high start, then word by word down, each word nearly level. Usage: x BENCH -> listen/schodki, the eight best by score, NOT picked by hand.
Per sentence of 5+ measured words of 2+ letters: drop = first two words minus last two, st; order = rank correlation of height with place (-1 = every word lower); level = median range inside words, st; score = z(drop) - z(order) - z(level) over all sentences."""
import html, json, subprocess, sys
import numpy as np
from play_openers import C, F, end, track, words
from play_sheet import table, usual
O = C.parent.parent / "listen/schodki"; rank = lambda v: np.argsort(np.argsort(v)).astype(float)


def stairs():
    K = table("dulska"); X, Z = words("dulska"); U = usual(K); X = sorted(X, key=lambda w: (w["act"], w["t0"])); out = []
    T = [np.array([w["t0"] for w in X if w["act"] == a]) for a in range(3)]; Y = [[w for w in X if w["act"] == a] for a in range(3)]
    for i, s in enumerate(K):
        a = s["act"]; W = Y[a][np.searchsorted(T[a], s["t0"] - .01):np.searchsorted(T[a], s["t1"])]; h, r = [], []
        for w in W:
            if len(w["w"]) < 2: continue
            t, p = track(Z[a], w["t0"], end(Z[a], w), 25)
            if t is not None and len(p) >= 6: h.append(np.median(p) - U[s["who"]][0]); r.append(np.ptp(np.percentile(p, [10, 90])))
        if len(h) < 5: continue
        h = np.array(h); out.append(dict(i=i, act=a, t0=s["t0"], t1=s["t1"], who=s["who"], n=len(h), drop=np.mean(h[:2]) - np.mean(h[-2:]), order=np.corrcoef(rank(h), np.arange(len(h)))[0, 1], level=np.median(r), start=np.mean(h[:2]), text=" ".join(w[0] for w in s["words"])))
    z = lambda k: (lambda v: (v - np.median(v)) / v.std())(np.array([o[k] for o in out]))
    for o, q in zip(out, z("drop") - z("order") - z("level")): o["score"] = q
    return K, sorted(out, key=lambda o: -o["score"])


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True); K, A = stairs(); U = usual(K); print(len(A), "sentences; medians: drop %.1f order %.2f level %.1f" % tuple(np.median([o[k] for o in A]) for k in ("drop", "order", "level")))
    q = next(i for i, o in enumerate(A) if "cztery ściany" in o["text"]); print("'cztery ściany' is number", q + 1, {k: round(float(A[q][k]), 1) for k in ("drop", "order", "level", "score")}); h = ""
    for w in ("DULSKA", "JULIASIEWICZOWA", "ZBYSZKO", "MELA", "HESIA"): print(w, "share in the best tenth %.2f, in all %.2f" % (np.mean([o["who"] == w for o in A[:len(A) // 10]]), np.mean([o["who"] == w for o in A])))
    for n, o in enumerate(A[:8], 1):
        G = [s for s in K if s["act"] == o["act"]]; j = next(i for i, s in enumerate(G) if s["t0"] == o["t0"]); a = j
        while a > 0 and G[j]["t0"] - G[a - 1]["t0"] < 6: a -= 1
        p, e = G[a]["t0"] - .15, G[j]["t1"] + .3
        if j + 1 < len(G): e = min(e, G[j + 1]["t0"] - .02)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{p:.2f}", "-to", f"{e:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][o['act']]}.mp3"), "-af", f"afade=in:d=0.05,afade=out:st={e - p - .1:.2f}:d=0.1", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True)
        print(f"{n} act {o['act'] + 1} {o['t0']:.0f} {o['who'][:8]} {e - p:.0f} s drop {o['drop']:.1f} order {o['order']:.2f} level {o['level']:.1f} start {o['start']:+.1f} | {o['text'][:110]}")
        before = "".join(f"<p class='b'><b>{s['who'].capitalize()}:</b> {html.escape(' '.join(v[0] for v in s['words']))}</p>" for s in G[a:j]); u = U[o["who"]][0]
        big = " ".join('<span style="transform:translateY(%dpx)%s">%s</span>' % (-3.2 * np.clip(v[1] - u, -12, 12) if v[1] == v[1] else 0, "" if v[1] == v[1] else ";opacity:.35", html.escape(v[0])) for v in G[j]["words"])
        h += f"<section><h2>{n}</h2><audio controls preload='none' src='{n}.mp3'></audio>{before}<p><b>{o['who'].capitalize()}:</b></p><div class='t'>{big}</div></section>"
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Schodki</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:0 0 6px}}section{{margin:32px 0 48px}}audio{{width:100%}}p{{margin:8px 0}}.b{{opacity:.65;font-size:16px}}.t{{padding:34px 0;line-height:2.6}}.t span{{display:inline-block;margin-right:.1em}}</style>
<h1>Schodki</h1><p>Chodzi o ostatnie zdanie w każdym kawałku. Co w nim słyszysz? Im wyżej stoi słowo, tym wyżej zostało powiedziane.</p>{h}""")
