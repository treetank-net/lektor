"""Does X-Voice lose words because the sample already says the very line it is asked for? (the owner's question, 2026-12-31). Same draws, lengths and pieces as P and M of the second pass. Usage (venv/od, from bench/, after second_mixed.py): second_repeat.py BENCH -> out/repeat
N = P without the line itself (other Polish lines only); W = P with the line itself FIRST instead of last; K = M with another Polish line of the same character at the end instead of the line itself."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
B = Path(sys.argv[1]).expanduser(); O = B / "out/repeat"; (O / "ref").mkdir(parents=True, exist_ok=True); P = B / "projects/cellar-match"; items = []
night = lambda n: B / f"out/reg/clean/{n}.wav"; peek = lambda k: B / f"out/peek1/clean/{k}-f0.wav"; polish = lambda k: night(f"{k}-d0") if k in ("0042", "0022") else peek(k); film = lambda k: P / f"out/match/clean_film/{k}.wav"
PL = {"0013": ["0042", "0022"], "0019": ["0042", "0022"], "0005": ["0021", "0028"], "0028": ["0021", "0005"], "0012": ["0037"], "0037": ["0012"]}; EN = PL | {"0013": ["0027", "0019"], "0019": ["0027"]}
second = {i["out"]: i for i in json.load(open(B / "out/second/manifest.json"))["items"]}; mixed = {i["out"]: i for i in json.load(open(B / "out/mixed/manifest.json"))["items"]}
T = json.load(open(B / "out/ben_texts.json")) | {k: second[f"{k}-a0.wav"]["text"] for k in ("0005", "0028", "0012", "0037")}; T["0021"] = second["0028-p0.wav"]["ref_text"].split(" Zwariowałeś.")[0]
rms = lambda x: np.sqrt(np.mean(x[abs(x) > .02 * abs(x).max()] ** 2)); load = lambda f: sf.read(f, dtype="float32")[0]
for k in PL:
    own = load(B / f"out/second/first/{k}-e0.wav"); last = PL[k][-1]
    for w, F, text in (("n", [polish(q) for q in PL[k]], " ".join(T[q] for q in PL[k])), ("w", [None] + [polish(q) for q in PL[k]], " ".join(T[q] for q in [k] + PL[k])), ("k", [film(q) for q in EN[k]] + [polish(last)], mixed[f"{k}-m0.wav"]["ref_text"].split("‖")[0] + "‖ " + T[last])):
        y = []
        for f in F: x = own if f is None else load(f); y += [x * rms(own) / rms(x), np.zeros(12000, "float32")]
        y = np.concatenate(y[:-1]); sf.write(O / f"ref/{k}-{w}.wav", y * min(1, .9 / abs(y).max()), 48000, subtype="FLOAT")
        items += [dict(second[f"{k}-a{n}.wav"], ref=f"ref/{k}-{w}.wav", ref_text=text, out=f"{k}-{w}{n}.wav", **({"base_lang": "en"} if w == "k" else {})) for n in (0, 1)]
items.sort(key=lambda i: i["seed"]); json.dump(dict(items=items), open(O / "manifest.json", "w"), ensure_ascii=False, indent=1); [print(i["out"], round(sf.info(O / i["ref"]).duration, 1), i["dur"], i["ref_text"]) for i in items[:18]]
