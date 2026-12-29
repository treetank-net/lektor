"""First angry examples for three more characters. Usage: x BENCH -> listen/gniew_trzy, per character the four angriest pieces and the least angry one (1.4-2.6 s, 3+ words, away from what was judged).
Juliasiewiczowa: her own pattern (three pieces the owner called angry minus her judged ordinary places). Hesia and Mela have no angry example yet: the detector learned on English-speaking actors (anger_far.py, layer 7), whose top was good on listen/gniew_model."""
import html, json, subprocess
import numpy as np
from anger_far import fit, own
from firm_all import C, O, space
from play_openers import F
L = C.parent.parent / "listen/gniew_trzy"; EX = ("szczyt mądrości", "zanadto sobie pozwalasz", "tym byle kto to mam")

if __name__ == "__main__":
    H, who, U, PL = space(); n = len(PL); cr, du = np.load(O / "heard_crema.npz"), np.load(O / "heard_dulska.npz"); w, m0 = fit(own(cr["h"][:, 7].astype(np.float32), cr["who"]).astype(float), (cr["emo"] == "ANG").astype(int)); far = (own(du["h"][n:, 7].astype(np.float32), who) - m0) @ w; dur = np.array([u["t1"] - u["t0"] for u in U])
    inside = lambda j, y: any(a == U[j]["act"] and min(U[j]["t1"], q) - max(U[j]["t0"], p) > .5 and z == y for a, p, q, z in PL)
    JU = np.flatnonzero(who == "JULIASIEWICZOWA"); ex = [next(j for j in JU if t in U[j]["text"]) for t in EX]; no = [j for j in JU if inside(j, 0)]; pat = lambda e: H[e].mean(0) - H[no].mean(0)
    print("Juliasiewiczowa, each example by the other two (percentile among her pieces):", [round(100 * np.mean(H[JU] @ pat([e for e in ex if e != x]) < H[x] @ pat([e for e in ex if e != x]))) for x in ex], "; by the English-trained:", [round(100 * np.mean(far[JU] < far[x])) for x in ex], len(no), "ordinary pieces")
    L.mkdir(parents=True, exist_ok=True); h = ""; k = 0
    for name, s in (("JULIASIEWICZOWA", H @ pat(ex)), ("HESIA", far), ("MELA", far)):
        J = [j for j in np.flatnonzero(who == name) if 1.4 <= dur[j] <= 2.6 and len(U[j]["text"].split()) >= 3 and not inside(j, 0) and not inside(j, 1) and not any(U[e]["act"] == U[j]["act"] and abs(U[e]["t0"] - U[j]["t0"]) < 60 for e in ex)]; o = sorted(J, key=lambda j: -s[j]); print(name, len(J), "pieces, against length %.2f" % np.corrcoef(s[J], dur[J])[0, 1]); h += f"<h2>{name.capitalize()}</h2>"
        for r, j in enumerate(o[:4] + o[-1:]):
            k += 1; u = U[j]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={dur[j] - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
            h += f"<p><b>{k}.</b> {html.escape(u['text'])}{' <i>(najmniej gniewne)</i>' if r == 4 else ''}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(" ", k, f"act {u['act'] + 1} {u['t0']:.0f} {dur[j]:.1f}s {s[j]:+.2f} pct {100 * np.mean(s[who == name] < s[j]):.0f}", u["text"])
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gniew trzech postaci</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Gniew trzech postaci</h1><p>U każdej cztery kawałki według modelu najbardziej gniewne i jeden najmniej.</p>{h}""")
