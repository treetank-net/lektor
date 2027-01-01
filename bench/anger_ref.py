"""Does an angry sample make the generated voice angrier? X-Voice, one character (Dulska), the same sentence twice: sample made of four pieces the owner confirmed as angry, sample made of four confirmed as not angry (listen/dulska_gniew).
Same text, same length, same seed, both samples and both results at the same loudness: only the manner of the sample differs. Length is fixed, so a faster angry tempo cannot show.
Last argument "even" = second round: two pieces a side of equal height (8.6 and 11.9 st against 8.6 and 11.7 above 100 Hz), cut straight from the source file (the first round used pieces compressed twice).
(venv/od) anger_ref.py x BENCH prep | (jmpc, venv/xv) xvoice_run.py out/anger_ref/in out/anger_ref/out | (venv/fw) ... check | (venv/od) ... page"""
import html, json, sys
from pathlib import Path
B = Path(sys.argv[2]); W = B / "out/anger_ref"; SR = 24000; L = B / "listen/gniew_wzor"
REF = {"gniew": [(1, "Jezus Maria! Tylko się za kieszeń trzymaj."), (2, "Zbyszko, milcz! Jak śmiesz!"), (3, "Jak Boga chcesz mieć przy skonaniu."), (4, "Wyszła ze szpitala. Skandal!")],
       "spokoj": [(5, "Hanka, idź posprzątaj u panicza."), (6, "Oddam ci książeczkę."), (7, "Ty i twój ojciec to jedna dusza."), (8, "Widzę, że pani zdrowa.")]}
SAY = [("Znowu nie zamknąłeś drzwi na klucz.", 2.1), ("Mówiłam ci to już trzy razy.", 1.8), ("Nie chcę o tym teraz rozmawiać.", 2.0), ("Oddaj mi to i idź do domu.", 1.8)]

EVEN = sys.argv[-1] == "even"
if EVEN:
    W, L = B / "out/anger_even", B / "listen/gniew_wzor2"
    REF = {"gniew": [((2, 1055.2), REF["gniew"][0][1]), ((1, 578.0), REF["gniew"][1][1])], "spokoj": [((0, 1190.4), REF["spokoj"][2][1]), ((0, 2913.4), REF["spokoj"][0][1])]}

def piece(i):
    if not EVEN: return rd(B / f"listen/dulska_gniew/{i}.mp3")
    import subprocess
    import numpy as np
    from play_openers import C, F
    u = min((u for u in json.load(open(C / "unclear.json")) if u["act"] == i[0]), key=lambda u: abs(u["t0"] - i[1])); return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{u['t0'] - .03:.2f}", "-to", f"{u['t1'] + .03:.2f}", "-i", str(C.parent / f"dulska/{F['dulska'][i[0]]}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float)
def rd(p):
    import voice_tools
    s = voice_tools.Sound(str(p)); return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR).values[0]
def level(x, db=-24):
    """Same loudness by the louder half of 50 ms pieces. -24, not -20 as in the first rounds, so that peaks are not cut."""
    import numpy as np
    h = SR // 20; e = np.sort([np.mean(x[i:i + h] ** 2) for i in range(0, len(x) - h, h)]); return np.clip(x * 10 ** (db / 20) / np.sqrt(np.mean(e[len(e) // 2:])), -.98, .98)

if __name__ == "__main__":
    if sys.argv[3] == "prep":
        import numpy as np, soundfile as sf
        (W / "in").mkdir(parents=True, exist_ok=True); items = []
        for k, G in REF.items():
            x = np.concatenate([np.r_[level(piece(i)), np.zeros(int(.15 * SR))] for i, _ in G]); sf.write(W / f"in/{k}.wav", x, SR); print(k, round(len(x) / SR, 1), "s, clipped", int((abs(x) >= .98).sum()))
            items += [dict(ref=f"{k}.wav", ref_text=" ".join(t for _, t in G), ref_lang="pl", text=s, dur=d + .3, seed=q, out=f"{n}-{k}-{q}.wav") for n, (s, d) in enumerate(SAY) for q in range(2)]
        json.dump({"items": sorted(items, key=lambda i: (i["seed"], i["out"]))}, open(W / "in/manifest.json", "w"), ensure_ascii=False)
    elif sys.argv[3] == "check":
        import subprocess
        import numpy as np
        from faster_whisper import WhisperModel
        wav = lambda p: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)  # its own reader does not fit the installed av
        m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4); R = {}
        for p in sorted((W / "out").glob("*.wav")): R[p.stem] = " ".join(s.text.strip() for s in m.transcribe(wav(p), language="pl")[0]); print(p.stem, "|", R[p.stem])
        json.dump(R, open(W / "heard.json", "w"), ensure_ascii=False)
    else:
        import soundfile as sf, re, difflib
        R = json.load(open(W / "heard.json")); c = lambda t: re.sub(r"[^\w ]", "", t.lower()); L.mkdir(parents=True, exist_ok=True); h = ""
        for n, (s, _) in enumerate(SAY):
            ok = [min(difflib.SequenceMatcher(None, c(s), c(R[f"{n}-{k}-{q}"])).ratio() for k in REF) for q in range(2)]; q = 0 if ok[0] >= ok[1] else 1; print(n, "seed", q, [round(o, 2) for o in ok]); h += f"<h2>{n + 1}. {html.escape(s)}</h2>"
            for k, name in (("spokoj", "według spokojnego wzoru"), ("gniew", "według gniewnego wzoru")): sf.write(L / f"{n + 1}-{k}.wav", level(rd(W / f"out/{n}-{k}-{q}.wav")), SR); h += f"<p>{name}</p><audio controls preload='none' src='{n + 1}-{k}.wav'></audio>"
        for k in REF: sf.write(L / f"wzor-{k}.wav", rd(W / f"in/{k}.wav"), SR)
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gniew z wzoru</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Gniew z wzoru</h1><p>To samo zdanie, ta sama długość i głośność. Różni się tylko nagranie, które generator dostał jako wzór. {'Tym razem oba wzory mają tę samą wysokość. ' if EVEN else ''}Czy drugie brzmi gniewniej?</p>{h}<h2>Same wzory</h2><p>spokojny</p><audio controls preload='none' src='wzor-spokoj.wav'></audio><p>gniewny</p><audio controls preload='none' src='wzor-gniew.wav'></audio>""")
