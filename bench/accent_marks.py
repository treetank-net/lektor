"""Does the ordered word stand out? Reads the stress-mark trial (notes/learning/ear.md). Usage (venv/od, from bench/): accent_marks.py out/accent_night_out"""
import sys,json,numpy as np; from pathlib import Path
B=Path("~/.cache/lektor-bench").expanduser(); sys.path.insert(0,"/home/jm/projects/personal/lektor/bench"); D=B/sys.argv[1]; sys.argv=["x","x",str(B)]
import torch; torch.set_num_threads(1); import clip_report as c
T={i["out"]:i for i in json.load(open(B/"out/accent_night_in/manifest.json"))["items"]}; W={40:"dawno",41:"sensu",28:"siebie",54:"idą",25:"nikogo"}
for f in sorted(D.glob("*.wav")):
    r=c.clip(f,T[f.name]["text"]); s=r["strength"]; w=W[int(f.name[:4])]; o=max(v for k,v in s.items() if k!=w); print(f.stem,"ordered",w,"%.1f against the strongest other %.1f"%(s.get(w,-9),o),"FIRST" if s.get(w,-9)>o else "",r["stress"],r["seconds"],"s, range",r["range"],r["melody"])
