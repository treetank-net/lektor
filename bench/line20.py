"""Line 20 again: a tag that asks for agreement ("co nie?") instead of the flat "prawda". line20.py BENCH_DIR -> learn/xve/vc-in"""
import json, sys
from pathlib import Path
D = Path(sys.argv[1]).expanduser() / "learn/xve/vc-in"
T = {"a": ("No ale dojechaliśmy, co nie, Dżoni?", 2.34), "b": ("No ale jesteśmy, co nie, Dżoni?", 2.2)}
json.dump({"items": [{"ref": "ref/own-20.wav", "ref_text": "Well, we're here, John, all right?", "ref_lang": "en", "text": t, "dur": d,
                      "seed": k, "out": f"0020-{n}-{k}.wav"} for k in range(8) for n, (t, d) in T.items()]},
          open(D / "manifest.json", "w"), ensure_ascii=False)
