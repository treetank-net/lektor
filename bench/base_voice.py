"""Polish base lines as the sample of every actor (the owner, 2026-12-30: a good base of Polish clips, the actor's voice put on them; a shouted line needs a shouted sample, a calm one gives little).
base BENCH            cuts the base from the recordings: BENCH/corpora/base/{m,f}-{quiet,normal,loud,emotion}.wav + base.json (texts); men for men, a woman for women
lines BENCH PROJECT OUT WHO=m|f..  the form of every line from how the ACTOR says it (loudness and pitch against his own middle), and the jobs for the GPU:
   OUT/tap1 (vc_run: the actor's voice put on the base)  OUT/cbx (cbx_run: Chatterbox reads the line from the sample of its form, 3 takes)  OUT/form.json (why each form)
Sources: Wolne Lektury; Jednoralski (Rozmowy przez telefon) and Koszucki (Szewcy) CC BY-SA 4.0, Bogucka (Moralnosc pani Dulskiej) Free Art License. The quotes in BASE from "Rozmowy przez telefon" (Victoria Benedictsson): translation by Elżbieta Frątczak-Nowotny, 2024, Free Art License 1.3 (https://artlibre.org/licence/lal/en/), not covered by the MIT licence of this repo. Audio stays out of the repo."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
R, K, D = "wl/benedictsson-rozmowy-przez-telefon.mp3", "wl/szewcy.mp3", "dulska/moralnosc-pani-dulskiej_00%s.mp3"
BASE = {
 "m-quiet": [(R, 311.0, 315.95, "Dobrze. A teraz żegnaj, maleńka. I nie smuć się, że zostajesz w domu."), (K, 1811.95, 1815.55, "Ha, dosyć. Kimś trzeba być w tej matni.")],
 "m-normal": [(R, 1792.55, 1796.75, "Miałbym później żałować? Żałuję już od dawna. Ale koniec z tym."), (R, 1931.85, 1935.65, "Nie, to wcale nie straszne. I jestem panience wdzięczny.")],
 "m-loud": [(K, 1292.75, 1301.05, "To jedno nie! Tego jednego mi nie zabierajcie!")],
 "m-emotion": [(R, 1999.8, 2009.45, "Drogi chłopcze! Dobry wieczór, dobry wieczór. A więc jesteś tu. Okropna sprawa. Dowiedziałem się o wszystkim dopiero dzisiaj wieczorem.")],
 "f-quiet": [(D % "3_akt-iii", 2332.4, 2338.2, "Hesia, nie śmiej się... tu stało się coś bardzo złego.")],
 "f-normal": [(D % "1_akt-i", 2993.55, 2996.45, "Trzeba jednak przyznać, że mężczyźni mają szczególny gust."), (D % "2_akt-ii", 2210.95, 2212.6, "Zobacz się z panem Zbyszkiem."), (D % "1_akt-i", 1615.9, 1617.3, "Widzę, że pani zdrowa.")],
 "f-loud": [(D % "1_akt-i", 185.3, 189.0, "Jak palisz? jak palisz? skaranie Boże z tym tłomokiem."), (D % "1_akt-i", 258.7, 265.2, "Ani mi się waż. Ja za ciebie zapłaciłam w kantorze. Musisz dalej służyć. A to mi się podoba!")],
 "f-emotion": [(D % "2_akt-ii", 2059.6, 2068.4, "Jezus, Maria! Co? jak? Kłamiesz — kłamiesz. Chcesz mnie chyba zabić! Strach!")]}


def base(B):
    import soundfile as sf
    O = B / "corpora/base"; O.mkdir(exist_ok=True); T = {}
    for n, L in BASE.items():
        X = []
        for f, a, b, t in L:
            y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-to", str(b), "-i", str(B / "corpora" / f), "-ac", "1", "-ar", "24000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).copy(); k = 480
            y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k); X += [y, np.zeros(4800, "float32")]
        x = np.concatenate(X); sf.write(O / f"{n}.wav", x * .7 / abs(x).max(), 24000); T[n] = " ".join(t for *_, t in L); print(n, round(len(x) / 24000, 1), "s")
    json.dump(T, open(O / "base.json", "w"), ensure_ascii=False, indent=1)


def forms(P, who):  # quiet: 5 dB under his middle; loud: 4 dB or 4 semitones over it; both: full of emotion
    import parselmouth, soundfile as sf
    V = P / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; r = sf.info(V).samplerate; Q = {}
    for l in json.load(open(P / "lines.json")):
        if l[1] != who: continue
        x = sf.read(V, start=int(l[2] * r), stop=int(l[3] * r), dtype="float32")[0]; x = x.mean(1) if x.ndim > 1 else x; h = r // 50; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-10); q = parselmouth.Sound(x.astype(float), r).to_pitch_ac(pitch_floor=70., pitch_ceiling=500.).selected_array["frequency"]; q = q[q > 0]
        Q[l[0]] = (float(np.median(e[e > e.max() - 25])), float(np.median(q)) if len(q) > 9 else None)
    d, z = np.median([a for a, _ in Q.values()]), np.median([b for _, b in Q.values() if b]); O = {}
    for i, (a, b) in Q.items():
        up, st = a - d, 12 * np.log2(b / z) if b else 0; O[i] = dict(form="emotion" if up > 4 and st > 4 else "loud" if up > 4 or st > 4 else "quiet" if up < -5 else "normal", db=round(float(up), 1), st=round(float(st), 1))
    return O


def lines(B, P, out, who):
    import shutil
    L = {l[0]: l for l in json.load(open(P / "lines.json"))}; T = json.load(open(B / "corpora/base/base.json")); F = {}; tap, cbx = [], []
    for d in ("tap1/src", "tap1/ref_raw", "cbx/ref"): (out / d).mkdir(parents=True, exist_ok=True)
    for w in who:
        w, sex = w.split("="); shutil.copy(P / f"out/night_in/ref/{w}.wav", out / f"tap1/ref_raw/{w}.wav"); G = forms(P, w)
        for n in ("quiet", "normal", "loud", "emotion"): shutil.copy(B / f"corpora/base/{sex}-{n}.wav", out / "tap1/src"); tap.append(dict(src=f"src/{sex}-{n}.wav", target=f"ref/{w}.wav", out=f"{w}-{n}.wav"))
        for i, g in G.items(): F[i] = dict(who=w, ref_text=T[f"{sex}-{g['form']}"], **g); cbx += [dict(ref=f"ref/{w}-{g['form']}.wav", text=L[i][5], out=f"{int(i):04d}-{s}.wav", seed=3000 + s) for s in range(3)]
        print(w, {n: sum(g["form"] == n for g in G.values()) for n in ("quiet", "normal", "loud", "emotion")})
    json.dump(dict(items=tap), open(out / "tap1/manifest.json", "w")); json.dump(dict(items=cbx), open(out / "cbx/manifest.json", "w"), ensure_ascii=False); json.dump(F, open(out / "form.json", "w"), ensure_ascii=False, indent=1); print(len(cbx), "takes")


if __name__ == "__main__":
    B = Path(sys.argv[2]).expanduser()
    base(B) if sys.argv[1] == "base" else lines(B, Path(sys.argv[3]).expanduser(), Path(sys.argv[4]).expanduser(), sys.argv[5:])
