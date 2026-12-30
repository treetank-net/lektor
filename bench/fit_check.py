"""Numbers and page for fit_scene.py, called through it: fit_scene.py check|test|page BENCH. Every number is a distance from the original film's
sound, so 0 is the film; `now` = the present mix (learn/fit/now.wav, a copy of mix-llm/dubbing.wav), `new` = the fitted one.
Direct (venv/fw): fit_check.py words BENCH -> what whisper understands of the Polish in both mixes, and any English left in the background."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
F = 44100; W = (BANDS := 1000 * 2. ** (np.arange(-13, 14) / 3)) > 95; W &= BANDS < 8500


def words(B, T):
    from faster_whisper import WhisperModel; from faster_whisper.vad import get_speech_timestamps
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2); L = json.load(open(B / "learn/fit/report.json"))["lines"]; norm = lambda s: re.findall(r"\w+", s.lower()); out = {}
    rd = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    def lost(a, b):  # which words of a are missing or changed in b (edit distance, traced back)
        d = np.zeros((len(a) + 1, len(b) + 1), int); d[:, 0], d[0] = np.arange(len(a) + 1), np.arange(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1): d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
        i, j, bad = len(a), len(b), []
        while i:
            if j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]): a[i - 1] != b[j - 1] and bad.append(i - 1); i, j = i - 1, j - 1
            elif d[i, j] == d[i - 1, j] + 1: bad.append(i - 1); i -= 1
            else: j -= 1
        return bad
    groups = [[]]
    for t in T:  # several lines in one 28 s window of whisper: ten times faster than line by line
        if groups[-1] and L[t[0]]["at"] + L[t[0]]["len"] - L[groups[-1][0][0]]["at"] > 27: groups.append([])
        groups[-1].append(t)
    for k, x in dict(now=rd(B / "learn/fit/now.wav"), new=rd(B / "learn/fit/mix.wav"), clean=None).items():
        for g in groups:
            y = np.concatenate([np.r_[rd(B / f"learn/fit/clean/{int(t[0]):04d}.wav"), np.zeros(4800, np.float32)] for t in g]) if x is None else x[int((L[g[0][0]]["at"] - .2) * 16000):int((L[g[-1][0]]["at"] + L[g[-1][0]]["len"] + .3) * 16000)]
            said = " ".join(z.text.strip() for z in m.transcribe(y, language="pl", beam_size=1, condition_on_previous_text=False)[0]); ref = [(t[0], w) for t in g for w in norm(t[5])]
            for t in g: out.setdefault(t[0], {})[k] = [0, len(norm(t[5]))]
            for i in lost([w for _, w in ref], norm(said)): out[ref[i][0]][k][0] += 1
            out.setdefault("heard " + k, []).append(said)
        print(k, "words lost or changed: %d of %d" % tuple(np.sum([r[k] for n, r in out.items() if "heard" not in n], 0)), flush=True)
    left = [(round(s["start"] / 16000, 1), round(s["end"] / 16000, 1)) for s in get_speech_timestamps(rd(B / "learn/fit/back.wav")[:268 * 16000])]
    json.dump(dict(lines=out, left=left), open(B / "learn/fit/words.json", "w"), ensure_ascii=False, indent=1); print("speech left in the background (s):", left)
    for n, r in out.items(): "heard" not in n and r["new"][0] > r["now"][0] and print("  worse than now", n, {k: "%d of %d" % tuple(q) for k, q in r.items()})


def check(B, T, a):
    import fit_scene as S; O = B / a.out; R = json.load(open(O / "report.json")); L = R["lines"]; v, b = S.stems(B); o, bm, vm = (v + b).mean(1), b.mean(1), v.mean(1); now = S.read(B / "learn/fit/now.wav").mean(1); cut = lambda x, p, q: x[int(p * F):int(q * F)]
    n = min(len(o), len(now)); q = np.r_[int(84 * F):int(87 * F), int(187 * F):int(196 * F)]; k = float(now[q] @ o[q] / (o[q] @ o[q])); now = now[:n] / k; new = S.read(O / "mix.wav").mean(1)[:n] / R["scale"]; back = S.read(O / "back.wav").mean(1)[:n] / R["scale"]; print("present mix: the film's sound turned by %.1f dB to make room for the voice; the new one by %.1f dB" % (20 * np.log10(k), 20 * np.log10(R["scale"])))
    rows = {}; m = lambda x: S.measure(x)
    for t in T:
        l = L[t[0]]; p, e = l["at"], l["at"] + l["len"]; A = dict(film=cut(vm, t[2], t[3]), now=cut(now - bm[:n], p, e), new=cut(new - back, p, e)); rows[t[0]] = {w: m(x) | dict(loud=S.loud(x), back=S.db(np.mean(S.kweight(cut(z, p, e)) ** 2))) for (w, x), z in zip(A.items(), (bm, bm, back))}
    get = lambda w, key: np.array([rows[t[0]][w][key] for t in T]); lf = get("film", "loud"); d = lambda x: np.abs(np.diff(x)); out = {}
    for w in ("film", "now", "new"):
        lw, sp = get(w, "loud"), get(w, "spec")[:, W]; same = [(i, max(j for j in range(i) if T[j][1] == T[i][1])) for i in range(len(T)) if any(T[j][1] == T[i][1] for j in range(i))]
        out[w] = {"voice level minus the film's, mean dB": (lw - lf).mean(), "  its spread from line to line": (lw - lf).std(), "jump of level between neighbouring lines, mean dB": d(lw).mean(), "  largest": d(lw).max(), "spectrum of a line against the English one, dB (100-8000 Hz)": abs(sp - get("film", "spec")[:, W]).mean(), "difference of spectrum between neighbouring lines of one speaker, dB": np.mean([abs(sp[i] - sp[j]).mean() for i, j in same]),
                  "voice over background, median dB": np.median(lw - get(w, "back")), "  lowest": (lw - get(w, "back")).min(), "harmonicity, distance dB": np.nanmean(abs(get(w, "hnr") - get("film", "hnr"))), "crest, distance dB": np.nanmean(abs(get(w, "crest") - get("film", "crest"))), "speed of dying away, distance %": 100 * np.nanmean(abs(np.log(get(w, "decay") / get("film", "decay"))))}
    from scipy.signal import stft; E = [60, 120, 250, 500, 1000, 2000, 4000, 8000]; f = np.fft.rfftfreq(2048, 1 / F); on = np.zeros(n // 1024 + 9, bool)
    for p, e in R["speech"]: on[int(p * F / 1024) + 4:max(int(e * F / 1024) - 4, 0)] = True
    fl = {}
    for w, x in dict(film=o, now=bm, new=back).items():  # backgrounds alone: the quietest tenth of every 8 s, under speech
        P = abs(stft(x[:n], F, nperseg=2048, noverlap=1024)[2]) ** 2; B_ = np.array([P[(f >= p) & (f < q)].sum(0) for p, q in zip(E, E[1:])]); fl[w] = np.array([S.db(np.percentile(B_[:, i:i + 344][:, on[i:i + 344]], 10, axis=1)) for i in range(int(12 * F / 1024), int(262 * F / 1024), 344) if on[i:i + 344].sum() > 40])
    for w in fl: out[w]["noise floor under speech against the film's, dB (60-8000 Hz)"] = (fl[w] - fl["film"]).mean()
    step = {w: [] for w in fl}; bd = lambda x, p, q: S.spec(np.r_[cut(x, p, q)], 1024)[W] + S.db(np.mean(S.band(cut(x, p, q)) ** 2)); Z = R["speech"]
    for i, (p, e) in enumerate(Z):  # the background just inside a stretch of speech against just outside it, where the pause is longer than 1.5 s (the present mix opens only those)
        for here, out_, room_ in ((p + .1, p - .35, p - (Z[i - 1][1] if i else 0)), (e - .35, e + .1, (Z[i + 1][0] if i + 1 < len(Z) else 999) - e)):
            if room_ > 1.5 and p > 13 and e < 266: [step[w].append((bd(x, here, here + .25) - bd(x if w == "new" else o, out_, out_ + .25)).mean()) for w, x in dict(film=o, now=bm, new=back).items() if w != "film"]
    step["film"] = [0]; [out[w].update({"background at the edge of speech: inside minus outside, median dB": np.median(step[w]), "  worst tenth": np.percentile(step[w], 10)}) for w in out]
    for w, x in dict(film=o, now=now, new=new).items():
        raw = x * dict(film=1, now=k, new=R["scale"])[w]; out[w]["samples at the limit"] = int((abs(raw) > .999).sum()); out[w]["silent lines"] = int((get(w, "loud") < lf - 20).sum())
    print(f"{'':72}{'film':>8}{'now':>8}{'new':>8}"); [print(f"{key:72}" + "".join(f"{out[w][key]:8.1f}" for w in out)) for key in out["film"]]
    for i, t in enumerate(T): print(t[0], t[1], "level film/now/new %.0f %.0f %.0f" % tuple(rows[t[0]][w]["loud"] for w in out), "| over background %.0f %.0f %.0f" % tuple(rows[t[0]][w]["loud"] - rows[t[0]][w]["back"] for w in out), "| spectrum now/new %.1f %.1f" % tuple(abs(rows[t[0]][w]["spec"] - rows[t[0]]["film"]["spec"])[W].mean() for w in ("now", "new")), "| room", L[t[0]]["room"], "drive", L[t[0]]["drive"], "rough", L[t[0]]["rough"], "help", L[t[0]]["help"])
    out["lines"] = {k: {w: dict(loud=r[w]["loud"], over=r[w]["loud"] - r[w]["back"], spec=abs(r[w]["spec"] - r["film"]["spec"])[W].mean(), top=r[w]["spec"][(BANDS > 4500) & (BANDS < 9000)].mean()) for w in r} for k, r in rows.items()}; json.dump(out, open(O / "check.json", "w"), indent=1, default=float)


def test(B, T, a):
    """Known answers. Background: 54 s of the film without speech + the film's own separated voice, separated again (learn/fit/exp: truth, voice, sep/). Room: clean clips given a room we chose."""
    import fit_scene as S; X = B / "learn/fit/exp"
    if not (X / "sep").exists():  # about 7 minutes
        import soundfile as sf; X.mkdir(exist_ok=True); v, b = S.stems(B); c = lambda x, p, q: x[int(p * F):int(q * F)]; tr = np.r_[c(v + b, 102, 142), c(v + b, 185, 199)]; y = tr + c(v, 14, 68)[:len(tr)]; g = .9 / max(.9, abs(y).max()); np.save(X / "g.npy", g); [sf.write(X / f"{k}.wav", q, F, "FLOAT") for k, q in (("truth", tr), ("mixed", y * g))]
        subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-j", "1", "--overlap", "0.1", "--float32", "-o", str(X / "sep"), str(X / "mixed.wav")], check=True)
    z = float(np.load(X / "g.npy")); tr = S.read(X / "truth.wav"); D = X / "sep/htdemucs/mixed"; v, b = S.read(D / "vocals.wav") / z, S.read(D / "no_vocals.wav") / z; n = min(len(tr), len(b)); m = np.zeros(n * 100 // F, bool)
    for t in T: m[max(int((t[2] - 14 - .1) * 100), 0):max(int((t[3] - 14 + .2) * 100), 0)] = True
    from scipy.signal import stft; E = [60, 120, 250, 500, 1000, 2000, 4000, 8000]; f = np.fft.rfftfreq(2048, 1 / F); on = np.interp(np.arange(n // 1024 + 1) * 1024 / F, np.arange(len(m)) / 100, m) > .99
    def lev(x): P = abs(stft(x[:n].mean(1), F, nperseg=2048, noverlap=1024)[2]) ** 2; Q = np.array([P[(f >= p) & (f < q)].sum(0) for p, q in zip(E, E[1:])]); return S.db(np.array([np.convolve(q, np.ones(9) / 9, "same") for q in Q]))[:, :len(on)]
    # 13-27 s of the test holds speech of the film itself: left out
    g = lev(tr); at = np.arange(len(on)) * 1024 / F; quiet = on & (at > 27) & (at < 39.5); music = on & ((at < 13) | (at > 40.2)); print("background under speech against the true one, dB: mean error (0 = right, minus = too quiet) / mean distance (lower is better)")
    same = lambda x, q: np.median([np.corrcoef(a_, b_)[0, 1] for a_, b_ in zip(S.band(x[:n].mean(1))[:n // 4096 * 4096].reshape(-1, 4096)[q], S.band(tr[:n].mean(1))[:n // 4096 * 4096].reshape(-1, 4096)[q])])
    for w, x in ({"separated only": b, "+ quietest-moment floor": S.ground(v, b, m, lift=0, fill=1)[0], "+ floor from pauses": S.ground(v, b, m, lift=0)[0]} | {f"  stem lifted by {k} dB": S.ground(v, b, m, lift=k)[0] for k in (3, 6, 9)}).items():
        d = lev(x) - g; print(f"  {w:24}", *["%s %.1f / %.1f" % (n_, d[:, q].mean(), abs(d[:, q]).mean()) for n_, q in (("music", music), ("| quiet place", quiet))], "| music by band", d[:, music].mean(1).round(1), "| likeness of the wave, music %.2f quiet %.2f (1 = the same)" % (same(x, music[2::4][:n // 4096]), same(x, quiet[2::4][:n // 4096])))
    C = [S.read(B / f"learn/fit/clean/{int(T[i][0]):04d}.wav") for i in range(len(T))]
    print("room put on 20 lines in a row -> room found (median of the 20; the voice it is compared with is the other half of the lines)")
    A, Q = list(range(0, 40, 2)), list(range(1, 41, 2)); ma = {r: [dict(decay=S.decay(S.band(S.room(C[i], *r))), sec=len(C[i]) / F) for i in Q] for r in S.ROOMS}
    for r in ((0, 99), (.3, 9), (.5, 6), (.8, 9), (.8, 3)):
        o = [dict(decay=S.decay(S.band(S.room(C[i], *r, seed=99))), sec=len(C[i]) / F) for i in A]; got = [min(S.ROOMS, key=lambda c: np.abs(np.log(np.nanmedian([x["decay"] for x in ma[c]], 0) / np.nanmedian([x["decay"] for x in o], 0))).mean() + .01 * (0 if not c[0] else 1 + (12 - c[1]) / 3))]; print("  ", r, "->", got[0])


def page(B, T, a):
    import html, fit_scene as S; from scene_night import loudness; import soundfile as sf
    O, P = B / a.out, B / "listen/dopasowanie"; P.mkdir(parents=True, exist_ok=True); L = json.load(open(O / "report.json"))["lines"]; C = json.load(open(O / "check.json"))["lines"]; v, b = S.stems(B); sf.write(O / "film.wav", v + b, F, "PCM_24"); V = dict(teraz=B / "learn/fit/now.wav", dopasowany=O / "mix.wav", oryginal=O / "film.wav"); cuts = {}
    for k, f in V.items(): cuts[k] = O / f"cut-{k}.wav"; subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "12", "-to", "268", "-i", str(f), "-c:a", "pcm_s24le", str(cuts[k])], check=True)
    Q = {k: loudness(f) for k, f in cuts.items()}; goal = min(min(i for i, _ in Q.values()), min(i - p - 1.5 for i, p in Q.values())); print("loudness LUFS, peak:", Q, "-> all", round(goal, 1))
    for k, f in cuts.items(): subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(B / "learn/hand/mix/acc/obraz.mp4"), "-i", str(f), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f"volume={goal - Q[k][0]:.2f}dB", "-ar", "44100", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(P / f"{k}.mp4")], check=True)
    who, li = dict(S0="Barbra", S1="Johnny", R="radio"), ""
    for t in T:
        l, c = L[t[0]], C[t[0]]; s = l["at"] - 12; e = max(s + l["len"], t[3] - 12); d = c["new"]["loud"] - c["now"]["loud"]; w = []
        x = c["now"]["top"] - c["new"]["top"]; w.append("wysokie tony " + ("mocno " if x > 10 else "trochę " if x > 3 else "prawie nie") + ("ściszone" if x > 3 else "ruszone")); g = l["eq"]; np.mean([g[i] for i in range(27) if 2000 <= BANDS[i] <= 4100]) > 3 and w.append("środek i góra głosu podbite, jak z głośniczka"); low = float(np.mean([g[i] for i in range(27) if BANDS[i] < 110])); low < -6 and w.append("dudnienie na dole usunięte")
        l["room"][0] and w.append(("lekki" if l["room"][1] >= 9 else "wyraźny") + " pogłos"); l["drive"] and w.append("głos lekko ściśnięty" if l["drive"] < 2 else "głos mocniej ściśnięty"); l["rough"] and w.append("dodana " + ("lekka" if l["rough"] < .2 else "wyraźna") + " szorstkość"); w.append(f"głos {abs(d):.0f} dB {'ciszej' if d < 0 else 'głośniej'} względem muzyki i szumów filmu niż teraz" if abs(d) >= 1 else "głośność jak teraz"); l["help"] >= 1 and w.append(f"podniesiony o {l['help']:.0f} dB, bo tło go zasłaniało"); z = ", ".join(w)
        li += f'<div class="k"><span data-t="{max(s - .15, 0):.2f}" data-e="{e + .3:.2f}">{int(s) // 60}:{int(s) % 60:02d} </span><b>{who[t[1]]}:</b> {html.escape(t[5])}<p class="s">{z[0].upper() + z[1:]}.</p></div>'
    (P / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Dopasowanie do filmu</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.45 system-ui;margin:20px auto;max-width:1250px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start}}video{{width:620px;max-width:100%;display:block}}p{{margin:3px 0}}.k{{margin:0 0 16px}}.s{{font-size:14px;opacity:.75}}button{{font:inherit;padding:3px 12px;cursor:pointer;margin:0 6px 6px 0}}button.on,button.on2{{background:#2563eb;color:#fff}}.l{{flex:1;min-width:320px}}</style>
<h1>Głos dopasowany do filmu</h1><p>Nagrania głosu są w 1 i 2 te same. W 2 program sam zmienił ich brzmienie i głośność według angielskiego oryginału i naprawił tło pod głosem. W obecnej wersji głos jest około 10 dB za głośny wobec filmu. Cała scena ma w każdej wersji tę samą głośność. Cyfry przy linijce grają tylko ją.</p><div class="w"><div class="v"><div id="m"></div><video controls preload="auto"></video></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),M=[["teraz","1. Teraz"],["dopasowany","2. Dopasowany do filmu"],["oryginal","3. Oryginał (angielski)"]],m=document.getElementById("m");function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.dataset.n==n))}}
M.forEach(([n,t])=>{{const b=document.createElement("button");b.textContent=t;b.dataset.n=n;b.onclick=()=>{{end=0;go(n)}};m.append(b)}});let end=0;v.ontimeupdate=()=>{{if(end&&v.currentTime>=end){{end=0;v.pause()}}}};document.querySelectorAll("[data-t]").forEach(b=>M.forEach(([n,t],i)=>{{const c=document.createElement("button");c.textContent=i+1;c.title=t;c.onclick=()=>{{const s=()=>{{v.currentTime=+b.dataset.t;end=+b.dataset.e;v.play()}};document.querySelectorAll(".on2").forEach(x=>x.classList.remove("on2"));c.classList.add("on2");v.pause();if(m.querySelector(".on").dataset.n==n)s();else{{go(n);v.onloadedmetadata=s}}}};b.append(c)}}));go("dopasowany")</script></html>""")


if __name__ == "__main__":
    import argparse; sys.path.insert(0, str(Path(__file__).parent)); B = Path(sys.argv[2]).expanduser(); src = (Path(__file__).parent / "scene_full.py").read_text(); T = eval(src[src.index("T = [") + 4:src.index("\n]\n") + 2]); words(B, T)
