"""Listening page for the ceiling test: does a line sound right when Edge gets the PERFECT score?
Per nEMO sentence: human recording | Edge as is | Edge + the human's own melody and syllable lengths | the same after VC.
usage: ceiling_page.py BENCH_DIR  -> BENCH_DIR/listen/sufit/index.html (corpus audio: stays in the cache, CC BY-NC-SA)
Clips are only loudness-matched (ffmpeg loudnorm) and converted to mp3."""
import html, json, subprocess, sys
from pathlib import Path

B = Path(sys.argv[1]).expanduser()
A, OUT = B / "learn/abs", B / "listen/sufit"
OUT.mkdir(parents=True, exist_ok=True)
meta = {}
for l in open(B / "corpora/nEMO/meta.jsonl"):
    d = json.loads(l)
    meta[str(d.get("file_id", d.get("id"))).removesuffix(".wav")] = d
EMO = {"neutral": "neutralnie", "sadness": "smutek", "happiness": "radość", "anger": "złość", "fear": "strach",
       "surprised": "zaskoczenie"}
COLS = ["człowiek", "sam Edge", "Edge + melodia i tempo człowieka", "to samo po podmianie głosu"]


def clip(src, name, cut=None):
    if not src or not src.exists():
        return "<td>brak</td>"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af",
                    (f"atrim=0:{cut},afade=t=out:st={cut - 0.09}:d=0.09," if cut else "") + "loudnorm=I=-20:TP=-2", "-ar", "44100",
                    "-b:a", "128k", str(OUT / name)], check=True)
    return f'<td><audio controls preload="none" src="{name}"></audio></td>'


rows, missing = [], 0
for it in json.loads((A / "vc-in/manifest.json").read_text())["items"]:
    fid, kind = it["out"][:-4].split("__")
    if kind != "abs":
        continue
    edge = next((p for p in sorted((A / "edge" / f"{fid}_r+0").glob("*")) if p.suffix in (".wav", ".mp3")), None)
    cut = float(next((A / "edge" / f"{fid}_r+0").glob("*.cut")).read_text())  # Edge says a trailing "tak"
    cells = [clip(s, f"{fid}-{k}.mp3", cut if k == 1 else None) for k, s in enumerate(
        [B / f"corpora/nEMO/wav/{fid}.wav", edge, A / "vc-in" / it["src"], A / "vc-out" / it["out"]])]
    missing += sum("brak" in c for c in cells)
    d = meta[fid]
    rows.append(f"<tr><th>{html.escape(d.get('raw_text') or d['normalized_text'])}<small>{EMO[fid.split('_')[1]]}</small></th>"
                + "".join(cells) + "</tr>")
(OUT / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Test sufitu</title>
<style>:root{{color-scheme:light dark}}body{{font:16px/1.45 system-ui;margin:24px;max-width:1500px}}
table{{border-collapse:collapse}}th,td{{padding:8px;border-bottom:1px solid #8884;text-align:left}}
small{{display:block;font-weight:400;opacity:.7}}audio{{width:230px}}</style>
<h1>Czy z idealną partyturą brzmi to dobrze?</h1>
<p>Trzecia kolumna to głos Edge'a, który dostał melodię i długości sylab wprost z nagrania człowieka.
Lepszej partytury dla tego nagrania nie będzie.</p>
<table><tr><th>zdanie</th>{''.join(f'<th>{c}</th>' for c in COLS)}</tr>{''.join(rows)}</table>""")
print(len(rows), "rows, missing", missing, OUT / "index.html")
