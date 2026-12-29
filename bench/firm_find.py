"""Firm speech inside ONE put-on character, by likeness to the pieces the owner called firm or angry. Usage: x BENCH
The reader is a woman putting on a man's voice (the owner's reminder, 2026-12-29), so neither real men nor her women's roles are a reference: only Zbyszko against Zbyszko.
Only pieces of 1.4 to 2.6 s, as long as the examples: without this the least alike were simply the longest.
Likeness = cosine to the mean of three examples, minus cosine to his usual, in the layers 6-8 of the ready emotion model. Pieces within 60 s of an example or judged before are left out. -> listen/zbyszko: four most alike, four least alike."""
import html, json, subprocess
import numpy as np
from anger_far import own
from play_openers import C, F
O = C.parent.parent / "out"; L = C.parent.parent / "listen/zbyszko"; EX = ("doprowadzaj mnie do pasji", "wtrącaj ty się", "niczego nie żałuję")

if __name__ == "__main__":
    du = np.load(O / "heard_dulska.npz"); PL = json.load(open(C / "places.json")); n = len(PL); U = json.load(open(C / "unclear.json")); who = du["who"][n:]; J = np.flatnonzero(who == "ZBYSZKO"); ex = [next(j for j in J if t in U[j]["text"]) for t in EX]; f = [list(J).index(j) for j in ex]
    Z = np.mean([(lambda V: V @ V.T)(own(du["h"][n:][J][:, l].astype(np.float32), who[J]).astype(float)) for l in (6, 7, 8)], 0); s = Z[:, f].mean(1)
    print("the examples among his pieces, each by the other two (percentile):", [round(100 * np.mean(Z[:, [b for b in f if b != a]].mean(1) < Z[a, [b for b in f if b != a]].mean())) for a in f])
    dur = np.array([U[j]["t1"] - U[j]["t0"] for j in J]); print("likeness and length of the piece, correlation %.2f" % np.corrcoef(s, dur)[0, 1])
    ok = [i for i, j in enumerate(J) if len(U[j]["text"].split()) >= 3 and 1.4 <= dur[i] <= 2.6 and not any(U[e]["act"] == U[j]["act"] and abs(U[e]["t0"] - U[j]["t0"]) < 60 for e in ex) and not any(a == U[j]["act"] and U[j]["t0"] < q and U[j]["t1"] > p for a, p, q, _ in PL)]; o = sorted(ok, key=lambda i: -s[i]); L.mkdir(parents=True, exist_ok=True); h = ""
    for k, i in enumerate(o[:4] + o[-4:], 1):
        u = U[J[i]]; d = u["t1"] - u["t0"]; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{u['t0']:.2f}", "-to", f"{u['t1']:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][u['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={d - .06:.2f}:d=0.06", "-ac", "1", "-b:a", "128k", str(L / f"{k}.mp3")], check=True)
        h += {1: "<h2>Najbardziej podobne do zdecydowanych</h2>", 5: "<h2>Najmniej podobne</h2>"}.get(k, "") + f"<p><b>{k}.</b> {html.escape(u['text'])}</p><audio controls preload='none' src='{k}.mp3'></audio>"; print(k, f"act {u['act'] + 1} {u['t0']:.0f} {d:.1f}s {s[i]:+.2f}", u["text"])
    print("same correlation among the pieces to choose from %.2f" % np.corrcoef(s[ok], dur[ok])[0, 1]); print(len(ok), "pieces to choose from"); (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Zdecydowany Zbyszko</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Zdecydowany Zbyszko</h1><p>Wybrane po dźwięku, według podobieństwa do „Milcz!”, „Nie wtrącaj ty się” i „Ja nigdy niczego nie żałuję”.</p>{h}""")
