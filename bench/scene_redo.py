"""Second and third takes only for the lines whose first take failed a check. (any python) scene_redo.py BENCH_DIR -> learn/full2/vc-in"""
import json, shutil, sys
from pathlib import Path
B = Path(sys.argv[1]).expanduser() / "learn"
LINES = [1, 2, 11, 13, 16, 17, 25, 28, 29, 33, 40, 45, 55, 56, 57, 58, 59, 60]
TEXT = {1: "Słucham?", 29: "To tutaj.", 33: "No, kwiaty usychają, a dozorca albo ktoś inny je wyrzuca.",
        45: "Pogroził mi pięścią i krzyknął: chłopcze, będziesz się smażył w piekle!"}
MIN = {1: 1.0, 13: 0.95, 49: 1.0, 60: 1.0, 29: 1.1}  # very short lines need room (with the 0.35 s of spare time)
(B / "full2/vc-in/ref").mkdir(parents=True, exist_ok=True)
items = []
for x in json.load(open(B / "full/vc-in/manifest.json"))["items"]:
    i = int(x["out"][:4])
    if i in LINES:
        k = x["seed"] + 2
        shutil.copy(B / "full/vc-in" / x["ref"], B / "full2/vc-in" / x["ref"])
        items.append(x | {"text": TEXT.get(i, x["text"]), "seed": k, "dur": max(x["dur"], MIN.get(i, 0)), "out": f"{i:04d}-mix-{k}.wav"})
(B / "full2/vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
print(len(items), "items")
