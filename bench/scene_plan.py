"""What every line of the scene is meant to do, decided by the LLM (Claude) from the text alone, before any take was made or heard (2026-12-30).
KEY of the clip -> one entry per sentence: (ending, main word, what it is). down = the voice falls to the end: statement, command, and a Polish question with a question word ("W którym to rzędzie?"); up = a yes/no question."""
PLAN = {
 0: [("down", "lata", "complaint")], 1: [("up", "słucham", "did not hear")], 2: [("down", "jasno", "surprise")],
 3: [("down", "światła", "irony"), ("down", "godziny", "complaint"), ("down", "północy", "complaint")],
 7: [("up", "niedzielę", "reproach")  , ("down", "grób", "sour joke")], 10: [("down", "drogi", "firm")],
 11: [("down", "nie", "doubt"), ("up", "cukierki", "question")], 13: [("down", "nie", "short refusal")],
 14: [("down", "patrz", "command, mocking"), ("down", "pamiętamy", "reads the wreath"), ("down", "ja", "contrast"), ("down", "wyglądał", "indifferent")],
 16: [("down", "pięć", "calming")], 17: [("down", "sześć", "irony, contrast: five minutes / six hours")], 18: [("down", "domu", "complaint, contrast: we / she")],
 20: [("up", "jesteśmy", "asks for peace")], 21: [("down", "antenę", "radio announcer, official")], 23: [("down", "porządku", "statement"), ("down", "stacja", "guess")],
 24: [("down", "którym", "question with a question word")], 25: [("down", "nikogo", "statement")], 26: [("down", "późno", "reproach"), ("down", "wcześniej", "reproach")],
 27: [("down", "godzinę", "complaint")], 28: [("down", "siebie", "teasing")], 29: [("down", "tutaj", "found it")], 30: [("down", "stało", "wonders")],
 31: [("down", "forsy", "complaint"), ("down", "nie", "complaint")], 33: [("down", "wyrzuca", "explains")], 35: [("down", "nowy", "irony")],
 36: [("down", "rok", "irony"), ("down", "razy", "wonders, amused")], 38: [("down", "spokój", "command, impatient")], 39: [("down", "kościele", "scolds"), ("down", "chodź", "command")],
 40: [("down", "dawno", "reproach")], 41: [("down", "sensu", "statement")], 42: [("up", "pamiętasz", "yes/no question")],
 43: [("down", "stamtąd", "points"), ("down", "wściekł", "story, lively"), ("down", "piekle", "story, plays the grandfather's threat")], 47: [("up", "pamiętasz", "yes/no question"), ("down", "tam", "points")],
 48: [("down", "strasznie", "teasing")], 49: [("down", "dżoni", "scolding call")], 50: [("down", "boisz", "teasing")], 51: [("down", "przestań", "command, angry"), ("down", "serio", "firm")],
 52: [("down", "ciebie", "plays a ghost, slow")], 53: [("down", "przestań", "command, angry"), ("down", "okropny", "angry")], 54: [("down", "ciebie", "plays a ghost, slow")],
 55: [("down", "przestań", "command, angry"), ("down", "dziecko", "scolds")], 56: [("down", "ciebie", "plays a ghost")], 57: [("down", "patrz", "command, mock fear"), ("down", "idzie", "mock fear")],
 58: [("down", "usłyszy", "ashamed, hushed")], 59: [("down", "idzie", "mock fear"), ("down", "spadam", "quick")], 60: [("down", "dżoni", "calls after him")]}
