"""One film passage = one project folder with the same inner layout as the bench folder, so every tool here works on it unchanged: they take the folder as BENCH. In it: project.json (title, about, language, people), lines.json ([key, who, from, to, English, Polish]), film.mp4, out/, learn/.
conf(B) -> project.json, or the values of the first scene when B is the bench folder itself."""
import json
from pathlib import Path
FIRST = dict(title="Night of the Living Dead (1968), the opening", about="a brother and a sister drive to a cemetery and look for their father's grave", names="Johnny, Barbra, a cemetery.", t0=12., film="learn/hand/mix/acc/obraz.mp4",
             people=dict(S0="Barbra (woman, about 20)", S1="Johnny (man, about 25, her brother)", R="a radio announcer"))


def conf(B): p = Path(B) / "project.json"; return dict(t0=0., film="film.mp4", about="", names="", people={}) | json.load(open(p)) if p.exists() else FIRST


def lines(B): p = Path(B) / "lines.json"; return [tuple(l) for l in json.load(open(p))] if p.exists() else None
