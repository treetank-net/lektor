"""Held-back sentences: low, narrow, level from word to word, quiet and rough, all at once. Profile taken from two sentences in which the owner heard anger "almost through the teeth" and something between anger and fear. Usage: x BENCH [air] -> listen/zduszone (the six strongest by score, NOT picked by hand); with air -> listen/szept: among the 15 % most held-back sentences not heard yet and quieter than 65 % of the character's own, the three with the most hiss (prediction: pretended whisper) and the three with the least (prediction: held-back anger)
Score = mean over h, range, jumps, loud, hnr of the share of the same character's sentences which have less of it; low = held back."""
import html, subprocess, sys
import numpy as np
from play_feel import feats
from play_lecture import near
from play_openers import C, F
O = C.parent.parent / "listen/zduszone"; K = ["h", "range", "jumps", "loud", "hnr"]; LIKE = (363, 595); HEARD_ACT1 = [(1560, 2076)]; AIR = sys.argv[3:] == ["air"]


def held():
    A = feats(); U = {}
    for w in {a["who"] for a in A}:
        J = [i for i, a in enumerate(A) if a["who"] == w and a["n"] >= 6 and all(a[k] == a[k] for k in K)]
        if len(J) < 60: continue
        U[w] = np.median([A[i]["h"] for i in J]); P = np.array([[np.mean([A[j][k] <= A[i][k] for j in J]) for k in K] for i in J])
        for i, p in zip(J, P): A[i]["held"], A[i]["p"], A[i]["air"] = p.mean(), p, np.mean([A[j]["hiss"] <= A[i]["hiss"] for j in J])
    return A, U


if __name__ == "__main__":
    A, U = held(); G = sorted((i for i, a in enumerate(A) if "held" in a), key=lambda i: A[i]["held"]); print(len(G), "sentences;", {i: f"place {G.index(i) + 1}, score {A[i]['held']:.2f}" for i in (*LIKE, 1647)})
    pick = [i for i in G if i not in LIKE and not (A[i]["act"] == 0 and any(a <= A[i]["t0"] < b for a, b in HEARD_ACT1))]
    if AIR: O = O.parent / "szept"; q = sorted((i for i in pick[6:len(G) * 15 // 100] if A[i]["p"][K.index("loud")] < .35), key=lambda i: -A[i]["air"]); pick = q[:3] + q[-3:]
    else: pick = pick[:6]
    O.mkdir(parents=True, exist_ok=True); h = ""
    for n, i in enumerate(pick, 1):
        s = A[i]; a = i
        while a > 0 and A[a - 1]["act"] == s["act"] and s["t0"] - A[a - 1]["t0"] < 5: a -= 1
        p, e = A[a]["t0"] - .15, s["t1"] + .3; nx = A[i + 1]; e = min(e, nx["t0"] - .02) if nx["act"] == s["act"] else e
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{p:.2f}", "-to", f"{e:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][s['act']]}.mp3"), "-af", f"afade=in:d=0.05,afade=out:st={e - p - .1:.2f}:d=0.1", "-ac", "1", "-b:a", "128k", str(O / f"{n}.mp3")], check=True)
        print(n, f"air {100 * s['air']:.0f} act {s['act'] + 1} {s['t0']:.0f} {s['who'][:7]} {e - p:.0f} s score {s['held']:.2f}", " ".join(f"{k} {100 * q:.0f}" for k, q in zip(K, s["p"])), "|", " ".join(w[0] for w in s["words"])[:100])
        before = "".join(f"<p class='b'><b>{q['who'].capitalize()}:</b> {html.escape(' '.join(v[0] for v in q['words']))}</p>" for q in A[a:i]); u = U[s["who"]]
        if AIR and n in (1, 4): h += ("<h2>Dużo powietrza: zgaduję udawany szept</h2>", "<h2>Mało powietrza: zgaduję tłumiony gniew</h2>")[n == 4]
        h += f"<section><h2>{n}</h2><audio controls preload='none' src='{n}.mp3'></audio>{before}<p><b>{s['who'].capitalize()}:</b></p><div class='t'>" + " ".join('<span style="transform:translateY(%dpx)">%s</span>' % (-3.2 * np.clip(q - u, -12, 12), html.escape(v[0])) for v, q in zip(s["words"], near(s["words"]))) + "</div></section>"
    TI, Q = ("Szept czy gniew", "Czy zgadłem?") if AIR else ("Zduszone zdania", "Gniew trzymany w środku, strach czy co innego?")
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{TI}</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:0 0 6px}}section{{margin:32px 0 44px}}audio{{width:100%}}p{{margin:8px 0}}.b{{opacity:.65;font-size:16px}}.t{{padding:34px 0;line-height:2.6}}.t span{{display:inline-block}}</style>
<h1>{TI}</h1><p>Chodzi o ostatnie zdanie w każdym kawałku. {Q}</p>{h}""")
