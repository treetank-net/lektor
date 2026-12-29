"""What makes the angry X-Voice clone robotic and dull? One change at a time on "Oddaj mi to i idź do domu." with the angry sample of anger_ref.py even. Usage: (venv/od) x BENCH prep | (jmpc) xvoice_run.py out/xv_clean/in out/xv_clean/out | (venv/od) x BENCH page
Prints the energy of 5-11 kHz against .1-5 kHz, dB (higher = brighter; same words, so versions compare fairly; the angry sample itself -8.8). It says nothing about "robotic": that is for the ear. -> listen/robot: first seed."""
import json, shutil, sys
from pathlib import Path
import numpy as np
from anger_ref import level, SAY, SR
B = Path(sys.argv[2]); W = B / "out/xv_clean"; L = B / "listen/robot"; TEXT, D = SAY[3]
V = {"baza": ("tak jak dotąd", {}), "bezlimitu": ("bez ściszania wysokich tonów", {"post": False}), "kroki": ("dwa razy więcej kroków obliczeń", {"steps": 64}), "luzniej": ("słabsze trzymanie się wzoru i tekstu", {"cfg": 2.0, "cfg2": 2.0}), "wolniej": ("pół sekundy więcej na zdanie", {"dur": D + .8})}
def hi(x): S = abs(np.fft.rfft(x)) ** 2; q = np.fft.rfftfreq(len(x), 1 / SR); return 10 * np.log10(S[(q > 5000) & (q < 11000)].sum() / S[(q > 100) & (q < 5000)].sum())

if __name__ == "__main__":
    if sys.argv[3] == "prep":
        (W / "in").mkdir(parents=True, exist_ok=True); shutil.copy(B / "out/anger_even/in/gniew.wav", W / "in"); base = next(i for i in json.load(open(B / "out/anger_even/in/manifest.json"))["items"] if i["out"] == "3-gniew-0.wav")
        json.dump({"items": [dict(base, seed=q, out=f"{k}-{q}.wav", **v) if "dur" not in v else dict(base, **{**v, "seed": q, "out": f"{k}-{q}.wav"}) for q in range(2) for k, (_, v) in V.items()]}, open(W / "in/manifest.json", "w"), ensure_ascii=False)
    else:
        import soundfile as sf
        L.mkdir(parents=True, exist_ok=True); h = ""
        for n, (k, (name, _)) in enumerate(V.items(), 1):
            X = [sf.read(W / f"out/{k}-{q}.wav")[0] for q in range(2)]; print(f"{k:10s} highs, dB: {hi(X[0]):.1f} {hi(X[1]):.1f}"); sf.write(L / f"{n}.wav", level(X[0]), SR); h += f"<p><b>{n}.</b> {name}</p><audio controls preload='none' src='{n}.wav'></audio>"
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Skąd ten robot</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}p{{margin:20px 0 4px}}audio{{width:100%}}</style><h1>Skąd ten robot?</h1><p>„{TEXT}” gniewnie. Każda wersja różni się od pierwszej jedną rzeczą.</p>{h}""")
