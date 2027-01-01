"""The whole 4-minute scene in Polish, no English left. Sample for each line = the character's base sample + the line itself, so the
voice stays the same and the acting still comes from the line.
(venv/od) scene_full.py prep|pick|mix BENCH_DIR ; data in learn/full, page in listen/cala"""
import json, os, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B, SR = Path(sys.argv[2]).expanduser(), 24000
L = B / "learn/full"
VOC = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"
POOLT = {"S0": "Well, if it really bugged you, Johnny, you wouldn't do it. I think you complain just to hear yourself talk.",
         "S1": "You think I wanna blow Sunday on a scene like this? Oh, look, I already lost an hour's sleep in the time change."}
OUT, ONE = "listen/cala", "learn/one/pick"  # scene_live.py points these at its own folders
POOLED = ("6", "7", "27", "28")  # these lines are the base sample
# key, who, spoken from-to in the film (word times), English as spoken, Polish. S0 Barbra, S1 Johnny, R the radio announcer.
T = [
 ("0", "S0", 14.3, 17.3, "They ought to make the day the time changes the first day of summer.", "Zmiana czasu powinna być pierwszego dnia lata."),
 ("1", "S1", 17.6, 18.0, "What?", "Słucham?"),
 ("2", "S0", 18.5, 20.2, "Well, it's eight o'clock and it's still light.", "No, już ósma, a wciąż jest jasno."),
 ("3", "S1", 21.1, 23.1, "A lot of good the extra daylight does us.", "Dużo nam z tego dodatkowego światła."),
 ("4", "S1", 23.8, 25.6, "Now we've still got a three-hour drive back.", "A przed nami trzy godziny drogi."),
 ("5", "S1", 25.76, 27.4, "We're not going to be home until after midnight.", "Nie będzie nas w domu aż do północy."),
 ("6", "S0", 27.5, 29.9, "", "Cóż, gdyby cię to naprawdę wkurzało, to byś tego nie robił."),
 ("7", "S1", 30.5, 32.9, "", "Myślisz, że chcę marnować niedzielę na coś takiego?"),
 ("8", "S1", 33.5, 37.7, "You know, I figure we're either going to have to move mother out here or move the grave into Pittsburgh.",
  "Wiesz co, albo trzeba będzie tu ściągnąć mamę, albo przenieść grób do Pitsburga."),
 ("10", "S0", 38.2, 39.8, "She can't make a trip like this.", "Ona nie zniesie takiej drogi."),
 ("11", "S1", 40.3, 41.9, "I don't know that she can't.", "Nie wiem, czy nie zniesie."),
 ("12", "S1", 42.3, 43.8, "Is there any of that candy left?", "Zostały jeszcze jakieś cukierki?"),
 ("13", "S0", 45.7, 46.2, "No.", "Nie."),
 ("14", "S1", 46.7, 48.4, "Look at this thing. We still remember.", "Patrz na to. Wciąż pamiętamy."),
 ("15", "S1", 48.7, 51.8, "I don't. You know, I don't even remember what the man looks like.", "Ja nie. Ja nawet nie pamiętam, jak on wyglądał."),
 ("16", "S0", 52.2, 53.7, "Johnny, it takes you five minutes.", "Dżoni, to zajmie pięć minut."),
 ("17", "S1", 54.1, 58.0, "Yeah, five minutes to put the wreath on the grave and six hours to drive back and forth.",
  "Tak, pięć minut na położenie wieńca i sześć godzin jazdy w obie strony."),
 ("18", "S1", 58.8, 63.1, "Mother wants to remember, so we trot two hundred miles into the country and she stays at home.",
  "Mama chce pamiętać, więc my tłuczemy się dwieście mil na wieś, a ona siedzi w domu."),
 ("20", "S0", 63.4, 65.0, "Well, we're here, John, all right?", "No ale jesteśmy, co nie, Dżoni?"),
 ("21", "R", 72.3, 77.5, "Ladies and gentlemen, we're coming back on the air after an interruption due to technical problems.",
  "Panie i panowie, wracamy na antenę po przerwie spowodowanej problemami technicznymi."),
 ("23", "S1", 90.1, 93.0, "There's nothing wrong with the radio. Must've been the station.", "Z radiem wszystko w porządku. To pewnie stacja."),
 ("24", "S0", 93.5, 94.6, "Which row is it in?", "W którym to rzędzie?"),
 ("25", "S1", 115.8, 117.0, "There's no one around.", "Nikogo tu nie ma."),
 ("26", "S0", 118.1, 120.4, "Well, it's late. If you'd gotten up earlier.", "No bo późno. Trzeba było wstać wcześniej."),
 ("27", "S1", 120.8, 123.7, "", "No patrz, już straciłem godzinę snu przez zmianę czasu."),
 ("28", "S0", 123.8, 126.1, "", "Ty chyba narzekasz, żeby siebie posłuchać."),
 ("29", "S0", 127.2, 127.8, "There it is.", "To tutaj."),
 ("30", "S1", 144.1, 146.6, "I wonder what happened to the one from last year.", "Ciekawe, co się stało z tym z zeszłego roku."),
 ("31", "S1", 148.0, 150.3, "Each year we spend good money on these things.", "Co roku wydajemy na to kupę forsy."),
 ("32", "S1", 150.6, 152.9, "We come out here, and the one from last year is gone.", "Przyjeżdżamy tu, a zeszłorocznego już nie ma."),
 ("33", "S0", 153.3, 157.7, "Well, the flowers die, and the caretaker or somebody takes them away.", "No, kwiaty usychają, a dozorca albo ktoś inny je wyrzuca."),
 ("35", "S1", 158.4, 160.9, "Yeah, a little spit and polish, he can clean this up.", "Tak, trochę go wyczyści i jest jak nowy."),
 ("36", "S1", 162.0, 162.9, "Sell it next year.", "I sprzeda za rok."),
 ("37", "S1", 163.6, 165.6, "Wonder how many times we bought the same one?", "Ciekawe, ile razy kupiliśmy ten sam."),
 ("38", "S1", 183.0, 184.9, "Come on, Barb, church was this morning, huh?", "Daj spokój, msza była rano."),
 ("39", "S1", 204.7, 207.8, "Hey, I mean, praying's for church, huh? Come on.", "No co ty, modlić się trzeba w kościele. Chodź."),
 ("40", "S0", 209.2, 211.0, "I haven't seen you in church lately.", "Dawno cię nie widziałam w kościele."),
 ("41", "S1", 213.1, 215.5, "Well, there's not much sense in my going to church.", "Bo nie ma sensu, żebym chodził do kościoła."),
 ("42", "S1", 216.9, 219.9, "Do you remember one time when we were small, we were out here?", "Pamiętasz, jak raz byliśmy tu jako małe dzieciaki?"),
 ("43", "S1", 220.8, 222.1, "It was from right over there.", "Dokładnie stamtąd."),
 ("44", "S1", 222.6, 225.8, "I jumped out at you from behind the tree, and grandpa got all excited,", "Wyskoczyłem na ciebie zza drzewa, a dziadek się wściekł."),
 ("45", "S1", 225.9, 229.0, "and he shook his fist at me, and he said, boy, you'll be damned to hell.", "Pogroził mi pięścią i krzyknął: chłopcze, będziesz się smażył w piekle!"),
 ("47", "S1", 230.3, 231.7, "Remember that? Right over there.", "Pamiętasz? Właśnie tam."),
 ("48", "S1", 233.3, 234.9, "Well, you used to really be scared here.", "Kiedyś strasznie się tu bałaś."),
 ("49", "S0", 236.1, 236.6, "Johnny.", "Dżoni!"),
 ("50", "S1", 237.5, 238.7, "You're still afraid.", "Nadal się boisz."),
 ("51", "S0", 239.3, 240.9, "Stop it now. I mean it.", "Przestań już. Mówię serio."),
 ("52", "S1", 245.25, 248.0, "They're coming to get you, Barbara.", "Idą po ciebie, Barbaro."),
 ("53", "S0", 248.7, 250.7, "Stop it. You're ignorant.", "Przestań. Jesteś okropny."),
 ("54", "S1", 251.2, 253.2, "They're coming for you, Barbara.", "Idą po ciebie, Barbaro."),
 ("55", "S0", 253.9, 256.2, "Stop it. You're acting like a child.", "Przestań. Zachowujesz się jak dziecko."),
 ("56", "S1", 256.7, 257.9, "They're coming for you.", "Idą po ciebie."),
 ("57", "S1", 259.0, 261.0, "Look! There comes one of them now.", "Patrz! Już idzie."),
 ("58", "S0", 262.3, 263.2, "He'll hear you.", "Usłyszy cię."),
 ("59", "S1", 263.4, 265.6, "Here he comes now. I'm getting out of here.", "Idzie. Spadam stąd."),
 ("60", "S0", 265.8, 266.3, "Johnny!", "Dżoni!"),
]
import project  # noqa: E402
T = project.lines(B) or T  # a project folder brings its own lines
if os.environ.get("SCRIPT"):  # the screenwriter's script instead of the texts above
    import direction, script_goals
    script_goals.use(T, direction)
TAIL, TAKES = 0.35, 2
PLAYED = ("52", "54", "57", "59")  # drawn out by the actor: keep his length


def syl(t):
    t = re.sub(r"i(?=[aeouyąęó])", "", t.lower())
    return len(re.findall(r"[aeiouyąęó]", t))


def rd(p, a=None, b=None):
    import voice_tools
    s = voice_tools.Sound(str(p))
    s = s.convert_to_mono() if s.n_channels > 1 else s
    return (s.extract_part(a, b) if a is not None else s).resample(SR).values[0]


def slot(k):
    return (T[k + 1][2] if k + 1 < len(T) else 268.0) - T[k][2] - 0.05


def prep():
    import voice_tools
    (L / "vc-in/ref").mkdir(parents=True, exist_ok=True)
    r = lambda x: x / np.sqrt(np.mean(x ** 2))
    pool = {s: r(rd(B / f"learn/xv/vc-in/ref/pool-{s}.wav")) for s in POOLT}
    items = []
    for k, (n, who, a, b, en, pl) in enumerate(T):
        if n in POOLED:
            x, t = pool[who], POOLT[who]
        else:
            own = r(rd(VOC, a - 0.08, b + 0.08))
            x, t = (own, en) if who == "R" else (np.r_[pool[who], np.zeros(int(0.12 * SR)), own], POOLT[who] + " " + en)
        voice_tools.Sound(0.9 * x / np.abs(x).max(), SR).save(str(L / f"vc-in/ref/{n}.wav"), "WAV")
        c = syl(pl)
        d = min(float(np.clip(b - a, c / 6.0, max(c / 4.0, 0.6) if n not in PLAYED else b - a)), max(slot(k), c / 7.0))
        flag = "TIGHT" if c / d > 6.4 else ""
        print(n, who, f"film {b - a:.1f} s, slot {slot(k):.1f}, {c} syl -> {d:.2f} s ({c / d:.1f}/s) sample {len(x) / SR:.1f} s", flag)
        for q in range(TAKES):
            items.append({"ref": f"ref/{n}.wav", "ref_text": t, "ref_lang": "en", "text": pl, "dur": round(d + TAIL, 2), "seed": q,
                          "out": f"{int(n):04d}-mix-{q}.wav"})
    items.sort(key=lambda x: x["seed"])
    (L / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(items), "items")


NAMES = ("dżoni", "barbar", "pitsburg")  # Whisper does not know our spelling


def level(x):
    h = int(0.01 * SR)
    e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
    return e - e.max()


def pick(src="vc-out", tag="mix", out="pick"):
    """Reject takes with a cut end or a lost word, then the nearest voice and melody win."""
    import voice_tools
    from build_xv import shape, warp
    from spk_sim import Spk
    K, P = Spk(B), np.load(B / "learn/spk-profile.npz")
    W = json.load(open(L / src / "stt.json"))
    (L / out).mkdir(exist_ok=True)
    sims, R = [], {}
    for n, who, a, b, en, pl in T:
        i, c = int(n), []
        try:
            act = shape(voice_tools.Sound(rd(VOC, a - 0.05, b + 0.05), SR))
        except ValueError:
            act = None
        for f in sorted((L / src).glob(f"{i:04d}-{tag}-*.wav")):
            x = rd(f)
            w = min([v for t, v in W[f.name]["words"] if not t.lower().startswith(NAMES)] or [0])
            try:
                d = warp(act, shape(voice_tools.Sound(x, SR))) if act is not None else 0
            except ValueError:
                d = 9
            v = float(K.emb(x, SR) @ P[who]) if who in P else 0
            e = float(level(x)[-3:].mean())
            c.append({"f": f.name, "sim": round(v, 2), "melody": round(float(d), 1), "word": w, "end": round(e), "x": x,
                      "cost": 0.25 * d - 2 * v + (2 if e > -20 else 0) + max(-w - 2, 0)})
        c.sort(key=lambda q: q["cost"])
        z = c[0]
        bad = [t for t, q in (("CUT", z["end"] > -20), ("WORD", z["word"] < -3), ("VOICE", who != "R" and z["sim"] < 0.25)) if q]
        if who != "R":
            sims.append(z["sim"])
        print(n, who, z["f"][5:-4], "voice", z["sim"], "melody", z["melody"], "word", z["word"], "end", z["end"], *bad,
              "| other:", *[(q["f"][-5], q["sim"], q["melody"], q["word"], q["end"]) for q in c[1:]])
        y = z["x"].copy()
        m = int(0.03 * SR)
        y[-m:] *= np.linspace(1, 0, m)
        voice_tools.Sound(0.9 * y / np.abs(y).max(), SR).save(str(L / out / f"{i:04d}.wav"), "WAV")
        R[n] = {k: z[k] for k in ("f", "sim", "melody", "word", "end")} | {"bad": bad}
    json.dump(R, open(L / out / "pick.json", "w"))
    print("voice mean %.2f worst %.2f, flagged %d of %d" % (np.mean(sims), min(sims), sum(bool(r["bad"]) for r in R.values()), len(R)))


def mix():
    """Two versions: dub (English voices out, background stays) and lektor (the original turned down under the Polish voices)."""
    import subprocess
    import voice_tools
    F, T0, T1 = 44100, 12.0, 268.0
    O = B / OUT
    O.mkdir(parents=True, exist_ok=True)

    def st(p):
        s = voice_tools.Sound(str(p))
        y, r = s.values, int(s.sampling_frequency)
        if r != F:
            from math import gcd
            from scipy.signal import resample_poly
            y = resample_poly(y, F // gcd(F, r), r // gcd(F, r), axis=1)  # parselmouth's resampling, used here once, was far slower
        return y if len(y) == 2 else np.repeat(y, 2, 0)
    voc, bg = st(VOC), st(VOC.with_name("no_vocals.wav"))
    n = min(voc.shape[1], bg.shape[1])
    voc, bg = voc[:, :n], bg[:, :n]
    mono = voc.mean(0)

    def loud(x):
        h = int(0.01 * F)
        e = (x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1)
        return float(np.sqrt(e[e > e.max() * 0.01].mean()))

    def dip(g, a, b, to, r):
        a, b, r = max(int((a - r) * F), 0), min(int((b + r) * F), n), int(r * F)
        w = np.full(b - a, to)
        w[:r], w[-r:] = np.linspace(1, to, r), np.linspace(to, 1, r)
        g[a:b] = np.minimum(g[a:b], w)
    one = B / ONE  # third build: places and levels come with it
    when = json.load(open(one / "times.json")) if "one" in sys.argv else {}
    chosen = {} if when else json.load(open(B / "listen/cala/use.json")) if (B / "listen/cala/use.json").exists() else {}
    gd, gl, ad, al, rows, over = np.ones(n), np.ones(n), np.zeros(n), np.zeros(n), [], []
    for u, w in ((67.3, 72.3), (44.3, 44.8), (207.9, 209.2), (211.2, 213.1), (229.2, 230.3), (258.2, 259.0)):
        dip(gd, u, w, 0.0, 0.05)  # radio "testing... back on", a loose "Well...", ends of words the word times missed
    ref = np.median([loud(mono[int(t[2] * F):int(t[3] * F)]) for t in T if t[1] != "R"])
    for k, (i, who, a, b, en, pl) in enumerate(T):
        p = one / f"{int(i):04d}.wav" if when else B / chosen[i] if i in chosen else L / f"pick/{int(i):04d}.wav"
        x = st(p).mean(0)
        if not when:
            h = int(0.01 * F)
            e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
            v = np.where(e > e.max() - 38)[0]
            x = x[max(v[0] - 1, 0) * h:(v[-1] + 3) * h]
            m = int(0.02 * F)
            x[:m // 4] *= np.linspace(0, 1, m // 4)
            x[-m:] *= np.linspace(1, 0, m)
        d, u = len(x) / F, 0.05 if when else loud(x)
        la, lb = when[i]["loud"] if when else (a, b)
        act = loud(mono[int(la * F):int(lb * F)])
        nxt = T[k + 1][2] if k + 1 < len(T) else T1
        if when:
            nxt = max(nxt, when[T[k + 1][0]]["at"]) if k + 1 < len(T) else T1
            dip(gd, a - 0.2, b + 0.25, 0.0, 0.05)
            a = when[i]["at"]
        if a + d > nxt:
            over.append((i, round(a + d - nxt, 2)))
        # dub: the actor's own loudness, held within 6 dB of the scene's; lektor: even loudness, may start a little after the actor
        s = int(a * F)
        ad[s:s + len(x)] += x * float(np.clip(act, ref / 2, ref * 2)) / u
        dip(gd, a - 0.2, max(b + 0.25, a + d), 0.0, 0.05)
        late = 0.0 if when else float(np.clip(nxt - (a + d) - 0.05, 0, 0.25))
        s = int((a + late) * F)
        al[s:s + len(x)] += x * float(np.clip(act, ref * 0.8, ref * 1.5)) * 1.15 / u
        dip(gl, a + late, max(b, a + late + d), 10 ** (-14 / 20), 0.15)
        rows.append((i, who, T[k][2], pl))
    for t, w in zip(T, T[1:]):  # no scraps of the English stem in short gaps: they open and close mid-sound
        if w[2] - t[3] < 1.5:
            dip(gd, t[3], w[2], 0.0, 0.05)
    left = mono * gd
    q = int(0.1 * F)
    e = np.sqrt((left[int(T0 * F):int(T1 * F)][:(int((T1 - T0) * F) // q) * q].reshape(-1, q) ** 2).mean(1))
    print("overruns (s):", over)
    print("English stem still audible in the dub at (s):", [round(float(T0 + j * 0.1), 1) for j in np.where(e > ref * 0.35)[0]])
    jobs = []
    for name, y in (("dubbing", bg + voc * gd + ad), ("lektor", (bg + voc) * gl + al)):
        print(name, "peak", round(float(np.abs(y).max()), 2))
        y = y * min(1, 0.95 / np.abs(y).max())
        voice_tools.Sound(y, F).save(str(O / f"{name}.wav"), "WAV")
    v = O / "obraz.mp4"
    if not v.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(T0), "-to", str(T1), "-i", str(B / "clips/notld-dvd/scene-2m-8m.mp4"), "-an", "-c:v",
                        "libx264", "-crf", "23", "-preset", "veryfast", "-threads", "6", str(v)], check=True)
    for name in ("dubbing", "lektor"):
        jobs.append(subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-i", str(v), "-ss", str(T0), "-to", str(T1), "-i", str(O / f"{name}.wav"),
                                      "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                                      str(O / f"{name}.mp4")]))
    assert all(j.wait() == 0 for j in jobs)
    page(rows, T0)


def page(rows, T0):
    import html
    who = {"S0": "Barbra", "S1": "Johnny", "R": "radio"}
    li = "".join(f'<p><button data-t="{max(a - T0 - 1, 0):.1f}">{int(a - T0) // 60}:{int(a - T0) % 60:02d}</button> <b>{who[w]}:</b> {html.escape(p)}</p>'
                 for _, w, a, p in rows)
    (B / OUT / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Cała scena</title><style>:root{{color-scheme:light dark}}
body{{font:17px/1.5 system-ui;margin:20px auto;max-width:1150px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start}}
video{{width:640px;max-width:100%;display:block}}p{{margin:6px 0}}button{{font:inherit;padding:3px 14px;cursor:pointer;margin-right:6px}}button.on{{background:#2563eb;color:#fff}}
.l{{flex:1;min-width:300px}}</style><h1>Cała scena po polsku</h1><div class="w"><div class="v"><p id="m"></p><video controls preload="auto"></video></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),M=[["dubbing","Pełny dubbing"],["lektor","Oryginał przyciszony"]],m=document.getElementById("m");
function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.dataset.n==n))}}
M.forEach(([n,t])=>{{const b=document.createElement("button");b.textContent=t;b.dataset.n=n;b.onclick=()=>go(n);m.append(b)}});
document.querySelectorAll("[data-t]").forEach(b=>b.onclick=()=>{{v.currentTime=+b.dataset.t;v.play()}});go("dubbing")</script></html>""")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
