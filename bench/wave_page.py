"""Curves redrawn the way the owner listens: consonants bridged, one smooth wave, the steady fall as a straight line, the movement around it
filled in, the character's usual height, letters on the wave where they are heard, words below. Usage: wave_page.py x BENCH EDITOR_PORT -> listen/fale/index.html"""
import html, json, re, sys, urllib.request
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import words_of
from scene_full import SR, T, VOC, rd
from waves import B, LOG as log, MED, O, POOLED, spans, stroke_stats, strokes, svg, wave
SAY = {52: "Najważniejszy przykład: zaśpiew, który chcesz odtworzyć.", 54: "Krótsza powtórka tej samej kwestii.", 55: "Za nisko i za mało dramatycznie.", 56: "U nas stały zjazd, u aktora góra, dół, góra, dół.", 58: "U nas dobra emocja.", 60: "U aktora szczyt fali, u nas płasko.",
       10: "Aktor akcentuje „she” i „this”, my nic szczególnie.", 27: "U nas melodia podkreśla „zmianę” i „czasu”, słychać gniew.", 32: "Zaśpiew w „gone”. U nas trochę akcentu w „nie ma”.",
       38: "Irytacja z dużej melodii i z pocięcia na kawałki."}
edit = lambda i: B / f"learn/owner/curves-20261223/{i:04d}-good.wav"
out = ""
for i in SAY:
    e = next(t for t in T if t[0] == str(i)); f = B / f"learn/one/pick/{i:04d}.wav"
    text = e[5]
    if edit(i).exists() and i in (10, 27, 32, 38, 52, 54):
        f = edit(i); text = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[3]}/line/{i}?take=0"))["text"]
    A = parselmouth.Sound(rd(VOC, e[2], e[3]), SR); M = parselmouth.Sound(str(f)).convert_to_mono(); c = "";
    for n, (snd, tx, nm) in enumerate(((A, " ".join(re.sub(r"[^a-z' ]", " ", (e[4] or POOLED[i]).lower()).split()), "aktor"), (M, " ".join(words_of(text)), "my, po Twoich poprawkach" if "good" in f.name else "my"))):
        y = snd.values[0]; fn = f"{i}-{n}.wav"; parselmouth.Sound(.8 * y / np.abs(y).max(), snd.sampling_frequency).save(str(O / fn), "WAV")
        wl = spans(snd, tx, f'{i}-{n}'); q = wave(snd, MED[e[1], n], *wl, raw=text if n else e[4]); log.append((i, nm, f"spoken {wl[0][-1][2] - wl[0][0][1]:.2f} s, last word {wl[0][-1][2] - wl[0][-1][1]:.2f} s, slope {q[3]:+.1f} moves {q[5]:.1f} height {q[6]:+.1f}"))
        z = stroke_stats(strokes(*q[:3])); log.append((i, nm, {k: round(float(v), 1) for k, v in z.items()}, 'off', round(q[5], 1), 'sections', len(q[7])))
        cap = lambda q: f"załamania: {z['bends']:.1f}/s · stromość: {z['steep']:.0f} półtonów/s · odchylenie od niebieskiej: {q[5]:.0f}".replace(".", ",")
        box = lambda fn, nm, q: f"<div><button onclick=\"p('{fn}')\">▶ {nm}</button>{svg(q, wl, wl[0][-1][2] + .12, 'aeiouyąęó' if n else 'aeiouy')}<small>{cap(q)}</small></div>"
        c += box(fn, nm, q)
    out += f"<section><h2>{i}. {html.escape(text)}</h2><p>{'' if i in (52, 54) else 'Twoja uwaga: '}{SAY[i]}</p><div class='g'>{c}</div></section>"
(O / "index.html").write_text(f"""<!DOCTYPE html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><link rel="icon" href="data:,"><title>Fale melodii</title><style>
:root{{color-scheme:light dark;--me:light-dark(#c2410c,#fb923c);--s:light-dark(#2563eb,#7aa8ff);--l:light-dark(#ddd,#444)}}body{{max-width:1080px;margin:auto;padding:20px;font:16px/1.5 system-ui}}
.g{{display:flex;flex-wrap:wrap;gap:14px}}svg{{max-width:100%;display:block;margin:6px 0;border:1px solid var(--l);border-radius:6px}}svg text{{font-size:12.5px;stroke:none;text-anchor:middle;fill:currentColor}}
.v{{font-weight:800;font-size:15px!important}}.c{{opacity:.6}}.n{{font-weight:800;font-size:15px!important;opacity:.35;text-decoration:underline dotted}}.w{{stroke:light-dark(#aaa,#777);stroke-width:2}}.m{{fill:none;stroke:var(--me);stroke-width:6;opacity:.45;stroke-linecap:round;stroke-linejoin:round}}.f{{fill:var(--me);opacity:.25}}.k{{fill:none;stroke:light-dark(#dc0000,#ff5a5a);stroke-width:2}}.o{{fill:light-dark(#dc0000,#ff5a5a)}}.s{{fill:none;stroke:var(--s);stroke-width:2}}.z{{stroke:light-dark(#888,#999);stroke-dasharray:4 5}}
button{{font:inherit;padding:4px 12px;border:1px solid var(--l);border-radius:6px;background:none;color:inherit;cursor:pointer}}section{{border-top:1px solid var(--l);margin-top:22px}}h2{{font-size:19px;margin:14px 0 0}}p{{margin:4px 0 10px}}small{{opacity:.8}}</style>
<h1>Fale melodii</h1><p><b style="color:var(--me)">Pomarańczowa fala</b> to melodia bez cichych spółgłosek. <b style="color:var(--s)">Niebieska linia</b> to ogólny kierunek, osobno dla każdej sekcji kwestii. Wypełnienie między nimi to drobniejszy ruch na sylabach. <b style="color:light-dark(#dc0000,#ff5a5a)">Czerwone kreski</b> to ta sama melodia narysowana odcinkami, jak u Ciebie. Skala czasu jest wszędzie jednakowa, więc tak samo stroma kreska znaczy tak samo szybką zmianę. Przerywana linia to zwykła wysokość głosu tej postaci. Przerwa w fali to pauza. Litery stoją tam, gdzie je słychać: samogłoski grubo, spółgłoski blado. Blada, podkreślona samogłoska: głos za cichy lub zbyt szorstki, żeby zmierzyć wysokość. Załamanie: miejsce, gdzie melodia zawraca o co najmniej 2 półtony.</p>{out}
<script>let a;function p(f){{if(a)a.pause();a=new Audio(f);a.play()}}</script></html>""")
for r in log: print(*r)
