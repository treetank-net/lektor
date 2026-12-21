"""Build a local listening page from benchmark outputs: same corpus lines across voices, plus lektor mixes.

Usage: python make_listen_page.py BENCH_DIR   (writes BENCH_DIR/listen/index.html; audio linked by relative path)
Voices = every out/<run>/ that has NNN.wav files; WER from out/<run>/asr.json when present (lower is better).
"""
import html
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
listen = base / "listen"
corpus = [l.strip() for l in open(Path(__file__).with_name("corpus-pl.txt"), encoding="utf-8") if l.strip()]
PICK = [4, 9, 14, 21, 22, 26]  # plain, time "7:45", foreign name, long, very long, tongue twister

runs = sorted(d for d in (base / "out").iterdir() if d.is_dir() and (d / "000.wav").exists())
rows = []
for d in runs:
    s = json.load(open(d / "result.json"))["summary"] if (d / "result.json").exists() else {}
    a = json.load(open(d / "asr.json"))["summary"] if (d / "asr.json").exists() else {}
    rows.append((d, s, a))

h = ["<!DOCTYPE html><meta charset=utf-8><title>lektor: odsłuch głosów</title>",
     "<style>body{font:15px system-ui;max-width:1100px;margin:2em auto;padding:0 1em}"
     "td,th{padding:4px 8px;border-bottom:1px solid #ddd;vertical-align:top}audio{width:220px;height:32px}"
     "small{color:#666}</style>",
     "<h1>lektor: odsłuch głosów</h1>",
     "<p><small>RTF = czas syntezy ÷ długość nagrania (mniej = szybciej; poniżej 1 = szybciej niż czas rzeczywisty). "
     "WER = odsetek słów, których Whisper medium nie rozpoznał (mniej = wyraźniej). Wszystko zmierzone na laptopie "
     "(i7-1265U), chyba że nazwa zaczyna się od jmpc.</small></p>"]

mixes = sorted((listen / "mix").glob("*")) if (listen / "mix").exists() else []
if mixes:
    h.append("<h2>Lektor na filmie (Noc żywych trupów, 1968, domena publiczna)</h2><table>")
    for m in mixes:
        h.append(f"<tr><td>{html.escape(m.stem)}</td><td><audio controls preload=none src='mix/{m.name}'></audio></td></tr>")
    h.append("</table>")

h.append("<h2>Te same zdania, różne głosy</h2><table><tr><th>głos</th><th>RTF</th><th>WER</th>")
h += [f"<th>{html.escape(corpus[i])}</th>" for i in PICK]
h.append("</tr>")
for d, s, a in rows:
    rel = Path("..") / "out" / d.name
    wer = f"{a['corpus_wer'] * 100:.1f} %" if "corpus_wer" in a else ""
    h.append(f"<tr><td><b>{html.escape(d.name)}</b></td><td>{s.get('rtf', '')}</td><td>{wer}</td>")
    h += [f"<td><audio controls preload=none src='{rel}/{i:03d}.wav'></audio></td>" for i in PICK]
    h.append("</tr>")
h.append("</table>")

ref = base / "src" / "pocket-pl" / "reference.wav"
if ref.exists():
    h.append("<h2>Próbka, z której Pocket TTS sklonował głos (reference.wav z karty modelu)</h2>"
             "<p><audio controls preload=none src='../src/pocket-pl/reference.wav'></audio> "
             "<small>Każdy plik WAV może być takim głosem; tę samą próbkę dostaną Chatterbox i konwersja barwy "
             "w nocy na jmpc.</small></p>")

card = listen / "pocket-card"
if card.exists():
    h.append("<h2>Pocket TTS po polsku: próbki z karty modelu (opublikowane przez autora, nie nasz pomiar)</h2><table>")
    texts = {}
    if (card / "texts.txt").exists():
        texts = dict(l.split("\t", 1) for l in (card / "texts.txt").read_text(encoding="utf-8").splitlines() if "\t" in l)
    for w in sorted(card.glob("*.wav")):
        h.append(f"<tr><td>{html.escape(texts.get(w.stem, w.stem))}</td>"
                 f"<td><audio controls preload=none src='pocket-card/{w.name}'></audio></td></tr>")
    h.append("</table>")

(listen / "index.html").write_text("\n".join(h), encoding="utf-8")
print(listen / "index.html")
