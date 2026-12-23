"""The whole 4-minute scene in Polish, no English left. Sample for each line = the character's base sample + the line itself, so the
voice stays the same and the acting still comes from the line.
(venv/od) scene_full.py prep|pick|mix BENCH_DIR ; data in learn/full, page in listen/cala"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B, SR = Path(sys.argv[2]).expanduser(), 24000
L = B / "learn/full"
VOC = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"
POOLT = {"S0": "Well, if it really bugged you, Johnny, you wouldn't do it. I think you complain just to hear yourself talk.",
         "S1": "You think I wanna blow Sunday on a scene like this? Oh, look, I already lost an hour's sleep in the time change."}
POOLED = ("6", "7", "27", "28")  # these lines are the base sample
# key, who, spoken from-to in the film (word times), English as spoken, Polish. S0 Barbra, S1 Johnny, R the radio announcer.
T = [
 ("0", "S0", 14.3, 17.3, "They ought to make the day the time changes the first day of summer.", "Zmiana czasu powinna być pierwszego dnia lata."),
 ("1", "S1", 17.6, 18.0, "What?", "Co?"),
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
 ("26", "S0", 118.1, 120.4, "Well, it's late. If you'd gotten up earlier.", "No bo już późno. Gdybyś wstał wcześniej."),
 ("27", "S1", 120.8, 123.7, "", "No patrz, już straciłem godzinę snu przez zmianę czasu."),
 ("28", "S0", 123.8, 126.1, "", "Ty chyba narzekasz, żeby siebie posłuchać."),
 ("29", "S0", 127.2, 127.8, "There it is.", "O, to tutaj."),
 ("30", "S1", 144.1, 146.6, "I wonder what happened to the one from last year.", "Ciekawe, co się stało z tym z zeszłego roku."),
 ("31", "S1", 148.0, 150.3, "Each year we spend good money on these things.", "Co roku wydajemy na to kupę forsy."),
 ("32", "S1", 150.6, 152.9, "We come out here, and the one from last year is gone.", "Przyjeżdżamy tu, a zeszłorocznego już nie ma."),
 ("33", "S0", 153.3, 157.7, "Well, the flowers die, and the caretaker or somebody takes them away.", "No, kwiaty więdną, a dozorca albo ktoś inny je wyrzuca."),
 ("35", "S1", 158.4, 160.9, "Yeah, a little spit and polish, he can clean this up.", "Tak, trochę go odpucuje i jest jak nowy."),
 ("36", "S1", 162.0, 162.9, "Sell it next year.", "I sprzeda za rok."),
 ("37", "S1", 163.6, 165.6, "Wonder how many times we bought the same one?", "Ciekawe, ile razy kupiliśmy ten sam."),
 ("38", "S1", 183.0, 184.9, "Come on, Barb, church was this morning, huh?", "Daj spokój, msza była rano."),
 ("39", "S1", 204.7, 207.8, "Hey, I mean, praying's for church, huh? Come on.", "No co ty, modlić się trzeba w kościele. Chodź."),
 ("40", "S0", 209.2, 211.0, "I haven't seen you in church lately.", "Dawno cię nie widziałam w kościele."),
 ("41", "S1", 213.1, 215.5, "Well, there's not much sense in my going to church.", "Bo nie ma sensu, żebym chodził do kościoła."),
 ("42", "S1", 216.9, 219.9, "Do you remember one time when we were small, we were out here?", "Pamiętasz, jak raz byliśmy tu jako małe dzieciaki?"),
 ("43", "S1", 220.8, 222.1, "It was from right over there.", "O, dokładnie tam."),
 ("44", "S1", 222.6, 225.8, "I jumped out at you from behind the tree, and grandpa got all excited,", "Wyskoczyłem na ciebie zza drzewa, a dziadek się wściekł."),
 ("45", "S1", 225.9, 229.0, "and he shook his fist at me, and he said, boy, you'll be damned to hell.", "Pogroził mi pięścią i mówi: chłopcze, będziesz się smażył w piekle!"),
 ("47", "S1", 230.3, 231.7, "Remember that? Right over there.", "Pamiętasz? O, tam."),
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
TAIL, TAKES = 0.35, 2
PLAYED = ("52", "54", "57", "59")  # drawn out by the actor: keep his length


def syl(t):
    t = re.sub(r"i(?=[aeouyąęó])", "", t.lower())
    return len(re.findall(r"[aeiouyąęó]", t))


def rd(p, a=None, b=None):
    import parselmouth
    s = parselmouth.Sound(str(p))
    s = s.convert_to_mono() if s.n_channels > 1 else s
    return (s.extract_part(a, b) if a is not None else s).resample(SR).values[0]


def slot(k):
    return (T[k + 1][2] if k + 1 < len(T) else 268.0) - T[k][2] - 0.05


def prep():
    import parselmouth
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
        parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(L / f"vc-in/ref/{n}.wav"), "WAV")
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


if __name__ == "__main__":
    globals()[sys.argv[1]]()
