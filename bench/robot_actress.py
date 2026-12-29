"""The same lines once by the actress, once by the clone, so that the owner can name the defect heard in all our generated clips. Usage: (venv/od) x BENCH prep | (jmpc) xvoice_run.py out/robot_actress/in out/robot_actress/out | (venv/od) x BENCH page -> listen/robot_aktorka
Lines Dulska says in the play; the sample = four other plain pieces of hers; the length of the actress; usual settings (limiter on, as in every clip so far). Both mono, 24 kHz, same loudness, so the file format is not the difference."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from anger_ref import SR, level
from play_openers import C, F
B = Path(sys.argv[2]); W = B / "out/robot_actress"; L = B / "listen/robot_aktorka"
SAMPLE = [(0, 1190.4, "Ty i twój ojciec to jedna dusza."), (0, 1615.9, "Widzę, że pani zdrowa."), (1, 2160.1, "Oddam ci książeczkę."), (0, 2970.9, "Słowem, że rozumiesz.")]
LINES = [(0, 2913.4, "Hanka, idź posprzątaj u panicza."), (0, 3018.9, "Pokażę ci tok, co sobie kazałam przerobić."), (0, 2393.5, "To, że nie jest uczciwą kobietą."), (0, 2420.3, "Mógłbyś też zostawić choćby lokatorki w spokoju."), (0, 1748.4, "Czy pani widziała kiedy przed hrabską kamienicą?"), (0, 1748.4, "Czy pani widziała kiedy przed hrabską kamienicą pogotowie? Nie!")]  # 5 = 4 in full; the cut of 4 lost its last word


def cut(a, t):
    U = json.load(open(C / "unclear.json")); u = min((u for u in U if u["act"] == a and u["who"] == "DULSKA"), key=lambda u: abs(u["t0"] - t)); assert abs(u["t0"] - t) < .2
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{u['t0'] - .03:.2f}", "-to", f"{u['t1'] + .03:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][a]}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float); return u["text"], x


if __name__ == "__main__":
    import soundfile as sf
    if sys.argv[3] == "prep":
        (W / "in").mkdir(parents=True, exist_ok=True); x = np.concatenate([np.r_[level(cut(a, t)[1]), np.zeros(int(.15 * SR))] for a, t, _ in SAMPLE]); sf.write(W / "in/wzor.wav", x, SR); items = []
        for n, (a, t, s) in enumerate(LINES): said, y = cut(a, t); print(said, "|", s, round(len(y) / SR, 2), "s"); items.append(dict(ref="wzor.wav", ref_text=" ".join(g[2] for g in SAMPLE), ref_lang="pl", text=s, dur=round(len(y) / SR + .05, 2), seed=0, out=f"{n}.wav"))
        json.dump({"items": items}, open(W / "in/manifest.json", "w"), ensure_ascii=False)
    else:
        L.mkdir(parents=True, exist_ok=True); h = ""
        for n, (a, t, s) in enumerate(LINES): sf.write(L / f"{n + 1}-aktorka.wav", level(cut(a, t)[1]), SR); sf.write(L / f"{n + 1}-robot.wav", level(sf.read(W / f"out/{n}.wav")[0]), SR); h += f"<h2>{n + 1}. {s}</h2><p>aktorka</p><audio controls preload='none' src='{n + 1}-aktorka.wav'></audio><p>robot</p><audio controls preload='none' src='{n + 1}-robot.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot i aktorka</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Robot i aktorka</h1><p>Ta sama kwestia, długość i głośność. Czego brakuje robotowi albo co ma w nadmiarze?</p>{h}""")
