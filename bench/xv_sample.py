"""Is the rough angry sample what makes the clone robotic? Same sentence, limiter off (= "bezlimitu" of xv_clean.py), two other angry samples of Dulska, all cut from the source file. Usage: (venv/od) x BENCH prep | (jmpc) xvoice_run.py out/xv_sample/in out/xv_sample/out | (venv/od) x BENCH page
long = the two pieces used so far plus two more confirmed angry (rough, clean tone 2-7 dB); clean = two pieces judged angry with the cleanest tone and enough length (11.0 and 9.7 dB against 3.5 and 2.1 so far), about as long as so far. Adds both to listen/robot."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from anger_ref import SR, level
from xv_clean import TEXT, V, hi
B = Path(sys.argv[2]); W = B / "out/xv_sample"; L = B / "listen/robot"
REF = {"dlugi": ("dłuższy wzór, cztery gniewne kawałki zamiast dwóch", [(2, 1055.2, "Jezus Maria! Tylko się za kieszeń trzymaj."), (1, 578.0, "Zbyszko, milcz! Jak śmiesz!"), (1, 2141.3, "Jak Boga chcesz mieć przy skonaniu."), (0, 2149.0, "Wyszła ze szpitala. Skandal!")]),
       "czysty": ("czystszy wzór, gniew bez chrypienia", [(0, 258.7, "Ani mi się waż!"), (0, 1748.4, "Czy pani widziała kiedy przed hrabską kamienicą?")])}

if __name__ == "__main__":
    import soundfile as sf
    from play_openers import C, F
    if sys.argv[3] == "prep":
        U = json.load(open(C / "unclear.json")); (W / "in").mkdir(parents=True, exist_ok=True); base = json.load(open(B / "out/xv_clean/in/manifest.json"))["items"][0]; items = []
        for k, (_, G) in REF.items():
            x = []
            for a, t, _ in G:
                u = min((u for u in U if u["act"] == a and u["who"] == "DULSKA"), key=lambda u: abs(u["t0"] - t)); assert abs(u["t0"] - t) < .2
                x += [level(np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{u['t0'] - .03:.2f}", "-to", f"{u['t1'] + .03:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][a]}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float)), np.zeros(int(.15 * SR))]
            x = np.concatenate(x); sf.write(W / f"in/{k}.wav", x, SR); print(k, round(len(x) / SR, 1), "s"); items += [dict(base, ref=f"{k}.wav", ref_text=" ".join(g[2] for g in G), post=False, seed=q, out=f"{k}-{q}.wav") for q in range(2)]
        json.dump({"items": items}, open(W / "in/manifest.json", "w"), ensure_ascii=False)
    else:
        h = "<h2>Ustawienia</h2>"
        for n, (k, (name, _)) in enumerate(V.items(), 1): h += f"<p><b>{n}.</b> {name}</p><audio controls preload='none' src='{n}.wav'></audio>"
        h += "<h2>Inny wzór</h2><p>Oba bez ściszania wysokich tonów, więc porównuj z numerem 2.</p>"
        for n, (k, (name, _)) in enumerate(REF.items(), 6):
            X = [sf.read(W / f"out/{k}-{q}.wav")[0] for q in range(2)]; print(f"{k:8s} highs, dB: {hi(X[0]):.1f} {hi(X[1]):.1f}; its sample {hi(sf.read(W / f'in/{k}.wav')[0]):.1f}"); sf.write(L / f"{n}.wav", level(X[0]), SR); h += f"<p><b>{n}.</b> {name}</p><audio controls preload='none' src='{n}.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Skąd ten robot</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Skąd ten robot?</h1><p>„{TEXT}” gniewnie. Numer 1 to wersja, którą już znasz.</p>{h}""")
