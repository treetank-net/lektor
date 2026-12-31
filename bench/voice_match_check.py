"""The table of voice_match.py on Ben's clips the owner has heard, every way on the same lines: do the numbers say what he said? Usage (venv/od, from bench/): voice_match_check.py BENCH"""
import json, sys
from pathlib import Path
import soundfile as sf
import voice_match as M
from voice_like import embed, hz
B = Path(sys.argv[1]).expanduser(); O = B / "out/reg"; H = json.load(open(O / "clean/heard.json")) if (O / "clean/heard.json").exists() else {}; F = {}
for f in sorted((O / "sidon").glob("*.wav")): F[int(f.stem)] = dict(who="S1", hz=hz(f), v=embed(*sf.read(f, dtype="float32")).tolist())
for lines in (("0003", "0006", "0011", "0013", "0019", "0022", "0027", "0042"), ("0003", "0013", "0019", "0042")):
    print(len(lines), "lines")
    for w in "defhij":
        for n in "01":
            C = {int(k): dict(file=str(p), who="S1") for k in lines if (p := (O / ("four/clean" if w == "j" else "clean")) / f"{k}-{w}{n}.wav").exists()}
            if len(C) == len(lines): r = M.table(F, C)["S1"]; print(f"  {w.upper()}{n} one voice {r['one_voice']} ±{r['margin']} | himself {r['himself']} | height off {r['height']} st | kept {r['kept']} |", "; ".join(r["warn"]))
