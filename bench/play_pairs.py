"""The same word by the same character, once in a place the owner called angry, once elsewhere: the text is equal, so what differs is the way of saying it. Usage: x BENCH -> listen/pary
The other one is simply its first occurrence outside the judged places (not picked by ear or by a measure; nobody has said it is calm). Each word is heard with one neighbour on both sides."""
import html, json, re, subprocess
from play_openers import C, F
O = C.parent.parent / "listen/pary"; PICK = [("DULSKA", "Boże"), ("DULSKA", "skandalu"), ("DULSKA", "publika"), ("DULSKA", "Chcesz"), ("ZBYSZKO", "spokój"), ("JULIASIEWICZOWA", "zanadto")]
n = lambda w: re.sub(r"\W", "", w.lower())

if __name__ == "__main__":
    A = json.load(open(C / "say.json")); O.mkdir(parents=True, exist_ok=True); h = ""
    for k, (who, w) in enumerate(PICK, 1):
        J = [i for i, o in enumerate(A) if o["who"] == who and n(o["w"]) == n(w)]; two = [next(i for i in J if A[i]["label"] == "anger"), next(i for i in J if not A[i]["label"])]; h += f"<section><h2>{k}. {html.escape(w.lower())} <small>({who.capitalize()})</small></h2>"
        for name, i, tag in zip(("w gniewie", "gdzie indziej"), two, "ab"):
            near = lambda j, d: A[j] if A[j]["act"] == A[i]["act"] and A[j]["who"] == who and d < .5 else None
            p = near(i - 1, A[i]["t0"] - A[i - 1]["t1"]); q = near(i + 1, A[i + 1]["t0"] - A[i]["t1"]); a = (p or A[i])["t0"] - .05; b = (q or A[i])["t1"] + .06
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][A[i]['act']]}.mp3"), "-af", f"afade=in:d=0.03,afade=out:st={b - a - .05:.2f}:d=0.05", "-ac", "1", "-b:a", "128k", str(O / f"{k}{tag}.mp3")], check=True)
            t = " ".join(filter(None, [html.escape(p["w"]) if p else "", f"<b>{html.escape(A[i]['w'])}</b>", html.escape(q["w"]) if q else ""])); h += f"<p>{name}: {t}</p><audio controls preload='none' src='{k}{tag}.mp3'></audio>"; print(k, tag, f"act {A[i]['act'] + 1} {a:.1f} {b - a:.1f} s", t)
        h += "</section>"
    (O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>To samo słowo dwa razy</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}section{{margin:32px 0}}h2{{margin:0}}p{{margin:10px 0 2px}}audio{{width:100%}}small{{font-weight:400}}</style>
<h1>To samo słowo dwa razy</h1><p>Raz w miejscu, które według Ciebie jest gniewne, raz z innego miejsca sztuki. Co jest inaczej w wymowie pogrubionego słowa?</p>{h}""")
