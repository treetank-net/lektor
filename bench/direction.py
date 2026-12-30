"""What each sentence of the scene is told to do. Two directors for the same tools (goal U6 of notes/goals-and-unknowns.md):
LLM = Claude read the whole scene and wrote this from the text, before listening | plain(text) = no LLM: punctuation, a list of question words and of commands, and the neutral stress of Polish (the last word).
A sentence: kind say | wh (question with a question word, falls) | ask (yes/no, rises) | order | call; main = the word which carries the stress; lift = its height, st; long = its vowel, times; loud = dB on it; shift = the whole sentence higher or lower, st; how = the note as the director says it; no = what our tools cannot do yet."""
import re
WH = "co kto gdzie kiedy jak ile który którym jakie jaki dlaczego czemu czyj skąd".split(); ORDER = "patrz przestań chodź daj idź stój czekaj słuchaj zostaw puść cicho uważaj weź zobacz".split()
SMALL = "się cię mi ci go je ją mu nam was i a w z na do to tu już ten tam".split()
split = lambda t: re.split(r"(?<=[.?!])\s+", t); words = lambda t: re.sub(r"[^\w ]", " ", t.lower()).split()


OTHER = {}  # second ways, only with a script (script_goals.py)


def plain(text):
    o = []
    for t in split(text):
        w = words(t); d = dict(lift=4., long=1.2, loud=0., shift=0.); q = next((x for x in w[:3] if x in WH), None); last = next((x for x in w[::-1] if x not in SMALL), w[-1])
        if t.endswith("?"): o.append(dict(d, kind="wh" if q else "ask", main=q or last))
        elif w[0] in ORDER: o.append(dict(d, kind="order", main=w[0], verbs=[x for x in w if x in ORDER], lift=5.))
        elif len(w) == 1 and t.endswith("!"): o.append(dict(d, kind="call", main=w[0]))
        else: o.append(dict(d, kind="say", main=last))
    return o


def s(kind, main, how, lift=4., long=1.2, loud=0., shift=0., no="", **k): return dict(kind=kind, main=main, how=how, lift=lift, long=long, loud=loud, shift=shift, no=no, **k)


# 2026-12-30: main words of 3, 24, 27, 33, 50, 52, 54, 56 changed after reading the original actors (learn/actor/lines.json); before that they were guessed from the text
LLM = {
 0: [s("say", "lata", "Marudzi, ale lekko. Ciężar na końcu: „lata”. Nie jak komunikat.")], 1: [s("ask", "słucham", "Nie dosłyszał. Krótko w górę, nie urażony.")],
 2: [s("say", "jasno", "Zdziwienie. Kontrast: ósma, a „jasno”. Nie smutno.", 5.)],
 3: [s("say", "dużo", "Kpina. Aktor akcentuje „lot”, czyli „dużo”: niby chwali, a mówi, że to nic nie daje.", 6., 1.4), s("say", "trzy", "Wylicza powód złości: aż „trzy” godziny.", 5.), s("say", "będzie", "Aktor akcentuje „not”: „nie BĘDZIE nas”. Potem coraz niżej, zrezygnowany.", 5.)],
 6: [s("say", "naprawdę", "Docina mu spokojnie. „Naprawdę” wyżej, reszta leci w dół. Nie krzyczy.", 5., 1.3)],
 7: [s("ask", "niedzielę", "Oburzony. Pyta, ale odpowiedź jest oczywista.", 5.), s("say", "grób", "Czarny humor. Dwa człony: albo mama, albo „grób”.", 5., 1.3)],
 10: [s("say", "zniesie", "Stanowczo, zamyka temat. Nie płaczliwie.", 4.)], 11: [s("say", "zniesie", "Wątpi, wzrusza ramionami.", 3.), s("ask", "cukierki", "Zmienia temat jak dziecko. Lekko w górę.", 4.)], 13: [s("say", "nie", "Sucho, krótko, w dół.", 3., 1.)],
 14: [s("order", "patrz", "Pokazuje palcem, kpi.", verbs=["patrz"]), s("say", "pamiętamy", "Czyta napis z wieńca, przesadnie uroczyście.", 3., 1.4), s("say", "ja", "Kontrast do napisu: „ja” nie.", 5.), s("say", "wyglądał", "Obojętnie, bez żalu. Nie smutno.", 3.)],
 16: [s("say", "pięć", "Uspokaja go: tylko „pięć” minut.", 4.)], 17: [s("say", "sześć", "Zestawia: pięć minut tu, a „sześć godzin” jazdy. Druga połowa mocniejsza.", 6., 1.4, 2.)],
 18: [s("say", "ona", "Pretensja: my się tłuczemy, a „ona” siedzi w domu.", 5., 1.3)], 20: [s("ask", "dżoni", "Prosi o zgodę. Końcówka w górę, pojednawczo.", 3.)],
 21: [s("say", "antenę", "Spiker: równo, oficjalnie, bez emocji.", 3., 1.1)], 23: [s("say", "wszystko", "Stwierdza, trochę zdziwiony.", 3.5), s("say", "stacja", "Zgaduje i zamyka sprawę.", 4.)],
 24: [s("wh", "którym", "Rzuca w przestrzeń, idąc przed nim. Aktorka zaczyna wysoko na „which”, a koniec zostawia zawieszony.", 5., 1.4, melody="wonder")], 25: [s("say", "nikogo", "Rozgląda się. „Nikogo” najwyżej.", 5.)],
 26: [s("say", "późno", "Oczywista rzecz, lekka przygana.", 4.), s("say", "wcześniej", "Wypomina. Nie jak rada, tylko jak pretensja.", 5., 1.3)],
 27: [s("say", "już", "Jęczy. Aktor akcentuje „already”: „JUŻ straciłem”.", 5., 1.3)], 28: [s("say", "siebie", "Przekomarza się, z uśmiechem.", 5., no="uśmiechu w głosie")], 29: [s("say", "tutaj", "Znalazła. Krótko, z ulgą.", 4.)],
 30: [s("say", "stało", "Zastanawia się na głos. Nie pyta wprost.", 4.)], 31: [s("say", "kupę", "Narzeka na pieniądze: „kupę” forsy.", 5., 1.3), s("say", "nie", "Rozkłada ręce: już „nie” ma.", 4.)],
 33: [s("say", "usychają", "Tłumaczy cierpliwie. Aktorka akcentuje „flowers die”, resztę mówi niżej.", 4.)], 35: [s("say", "nowy", "Kpina z dozorcy: i jest jak „nowy”.", 5., 1.4)], 36: [s("say", "rok", "Dopowiada żart. Sucho.", 4.), s("say", "razy", "Rozbawiony domysłem. Nie jak pytanie z ankiety.", 5.)],
 38: [s("order", "daj", "Zniecierpliwiony, pogania.", verbs=["daj"], loud=2.)], 39: [s("say", "kościele", "Poucza ją: modlić się, ale w „kościele”.", 5.), s("order", "chodź", "Krótkie polecenie.", verbs=["chodź"], loud=2.)],
 40: [s("say", "dawno", "Przytyk. „Dawno” najwyżej, potem spokojnie w dół.", 5., 1.3)], 41: [s("say", "sensu", "Odcina się: nie ma „sensu”.", 5., 1.3)], 42: [s("ask", "dzieciaki", "Ożywia się wspomnieniem. Cieplej, w górę.", 4.)],
 43: [s("say", "stamtąd", "Pokazuje miejsce.", 4.), s("say", "wściekł", "Opowiada z przyjemnością, żywo. Puenta: „wściekł”.", 6., 1.3), s("say", "piekle", "Udaje dziadka. Groźnie, „w piekle” na sam dół.", 6., 1.5, 2., no="udawania starego głosu")],
 47: [s("ask", "pamiętasz", "Zaczepnie.", 4.), s("say", "tam", "Pokazuje, niżej.", 3.)], 48: [s("say", "strasznie", "Drażni się. „Strasznie” rozciągnięte.", 5., 1.5)], 49: [s("call", "dżoni", "Karci go. Imię z góry w dół, nie pytająco.", 5.)],
 50: [s("say", "boisz", "Odkrył jej słabość. Aktor akcentuje „afraid”, a nie „still”.", 5., 1.4)], 51: [s("order", "przestań", "Zła. Ucina.", 6., verbs=["przestań"], loud=3.), s("say", "serio", "Ciszej i niżej, ale twardo.", 3., shift=-1.)],
 52: [s("say", "ciebie", "Straszy jak duch. Aktor podnosi „get you”, imię mówi niżej.", 5., 1.6, no="głosu ducha")], 53: [s("order", "przestań", "Zła, bez proszenia.", 6., verbs=["przestań"], loud=3.), s("say", "okropny", "Wyrzuca mu to. Mocno, w dół.", 5., 1.2, 1.)],
 54: [s("say", "idą", "Drugi raz, natrętniej. Aktor zaczyna wysoko na „coming”, imię mówi najniżej.", 6., 1.5, no="głosu ducha")], 55: [s("order", "przestań", "Traci cierpliwość.", 6., verbs=["przestań"], loud=3.), s("say", "dziecko", "Karci. „Dziecko” z góry w dół.", 5., 1.2)],
 56: [s("say", "idą", "Dalej straszy, prosto do niej. Aktor akcentuje „coming”.", 5., 1.4)], 57: [s("order", "patrz", "Udawany strach.", 6., verbs=["patrz"], loud=3.), s("say", "idzie", "Udawany strach, ciszej.", 4.)],
 58: [s("say", "usłyszy", "Wstyd jej. Ściszona, szybka.", 4., 1., -2., no="szeptu")], 59: [s("say", "idzie", "Zgrywa panikę.", 5.), s("say", "spadam", "Szybko, w śmiechu.", 5., 1., no="śmiechu")], 60: [s("call", "dżoni", "Woła za nim, bezradnie. Imię opada.", 6., 1.3)]}
