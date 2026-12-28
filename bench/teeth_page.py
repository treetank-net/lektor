"""Angry nEMO clips with a jaw more closed than in the same person's neutral version of the sentence and a hard voice: candidates for "through the teeth". Only to check the meter. Usage: x BENCH -> listen/zeby"""
import json, subprocess, sys
from pathlib import Path
B = Path(sys.argv[2]).expanduser(); N = B / "corpora/nEMO"; O = B / "listen/zeby"; O.mkdir(parents=True, exist_ok=True); M = [json.loads(l) for l in open(N / "meta.jsonl")]; h = ""
for n, f in enumerate(["TP0_anger_58", "EB0_anger_78", "MK0_anger_15", "KD0_anger_57", "MP0_anger_2", "EB0_anger_24"], 1):
    m = next(r for r in M if r["file_id"] == f); q = next(r for r in M if r["speaker_id"] == m["speaker_id"] and r["emotion"] == "neutral" and r["normalized_text"] == m["normalized_text"])
    for k, r in (("gniew", m), ("zwykle", q)): subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(N / "wav" / (r["file_id"] + ".wav")), "-b:a", "128k", str(O / f"{n}-{k}.mp3")], check=True)
    h += f"<section><h2>{n}. {m['raw_text']}</h2><label>w gniewie<audio controls preload='none' src='{n}-gniew.mp3'></audio></label><label>zwykle<audio controls preload='none' src='{n}-zwykle.mp3'></audio></label></section>"
(O / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Przez zęby?</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:760px;padding:0 16px}}h2{{font-size:20px;margin:0 0 8px}}section{{margin:32px 0}}label{{display:grid;grid-template-columns:110px 1fr;align-items:center;margin:8px 0}}audio{{width:100%}}</style>
<h1>Przez zęby?</h1><p>Ta sama osoba mówi to samo zdanie w gniewie i zwyczajnie. Czy w gniewie cedzi przez zęby?</p>{h}""")
