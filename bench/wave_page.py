"""Curves redrawn the way the owner listens: consonants bridged, one smooth wave, the steady fall as a straight line, the movement around it
filled in, the character's usual height, letters on the wave where they are heard, words below. Usage: wave_page.py x BENCH EDITOR_PORT -> listen/fale/index.html"""
import html, json, re, sys, urllib.request
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import words_of
from scene_full import SR, T, VOC, rd
from waves import bend, B, LOG as log, MED, O, POOLED, spans, svg, wave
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
    A = parselmouth.Sound(rd(VOC, e[2], e[3]), SR); M = parselmouth.Sound(str(f)).convert_to_mono(); c = ""; D = max(A.xmax, M.xmax); Q = []
    for n, (snd, tx, nm) in enumerate(((A, " ".join(re.sub(r"[^a-z' ]", " ", (e[4] or POOLED[i]).lower()).split()), "aktor"), (M, " ".join(words_of(text)), "my, po Twoich poprawkach" if "good" in f.name else "my"))):
        y = snd.values[0]; fn = f"{i}-{n}.wav"; parselmouth.Sound(.8 * y / np.abs(y).max(), snd.sampling_frequency).save(str(O / fn), "WAV")
        wl = spans(snd, tx, f'{i}-{n}'); q = wave(snd, MED[e[1], n], wl[0]); log.append((i, nm, f"spoken {wl[0][-1][2] - wl[0][0][1]:.2f} s, last word {wl[0][-1][2] - wl[0][-1][1]:.2f} s, slope {q[3]:+.1f} moves {q[5]:.1f} height {q[6]:+.1f}"))
        cap = lambda q: f"łuk: {q[4][0]:+.0f} → {q[4][len(q[4]) // 2]:+.0f} → {q[4][-1]:+.0f} · średnio {q[6]:+.0f}".replace("-", "−")
        box = lambda fn, nm, q: f"<div><button onclick=\"p('{fn}')\">▶ {nm}</button>{svg(q, wl, D, 'aeiouyąęó' if n else 'aeiouy')}<small>{cap(q)}</small></div>"
        c += box(fn, nm, q); Q.append((q, wl[0]))
    (qa, wa), (qo, wo) = Q
    far = abs(qa[6] - qo[6]) >= 2; nm2 = i in (52, 54); K = [("s", "my z łukiem aktora", 0, 0)] + [("h", "my z łukiem aktora i jego wysokością", 1, 0)] * far
    K += [("f", "my z całą falą aktora", 0, 1)] * nm2 + [("g", "my z całą falą aktora i jego wysokością", 1, 1)] * (nm2 and far)
    for s_, nm, height, full in K:
        X, d = bend(M, qo, wo, qa, wa, height, full=full, name=nm2, cap=10. if full else 8.); fn = f"{i}-{s_}.wav"; y = X.values[0]
        parselmouth.Sound(.8 * y / np.abs(y).max(), X.sampling_frequency).save(str(O / fn), "WAV")
        qx = wave(X, MED[e[1], 1], wo); log.append((i, s_, f"shift {d.min():+.1f}..{d.max():+.1f}, got {qx[4][0]:+.1f} {qx[4][-1]:+.1f} mean {qx[6]:+.1f}"))
        c += box(fn, nm, qx)
    out += f"<section><h2>{i}. {html.escape(text)}</h2><p>{'' if i in (52, 54) else 'Twoja uwaga: '}{SAY[i]}</p><div class='g'>{c}</div></section>"
(O / "index.html").write_text(f"""<!DOCTYPE html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><link rel="icon" href="data:,"><title>Fale melodii</title><style>
:root{{color-scheme:light dark;--me:light-dark(#c2410c,#fb923c);--s:light-dark(#2563eb,#7aa8ff);--l:light-dark(#ddd,#444)}}body{{max-width:1080px;margin:auto;padding:20px;font:16px/1.5 system-ui}}
.g{{display:grid;gap:14px}}svg{{width:100%;display:block;margin:6px 0;border:1px solid var(--l);border-radius:6px}}svg text{{font-size:12.5px;stroke:none;text-anchor:middle;fill:currentColor}}
.v{{font-weight:800;font-size:15px!important}}.c{{opacity:.6}}.n{{font-weight:800;font-size:15px!important;opacity:.35;text-decoration:underline dotted}}.w{{stroke:light-dark(#aaa,#777);stroke-width:2}}.m{{fill:none;stroke:var(--me);stroke-width:4;stroke-linecap:round;stroke-linejoin:round}}.f{{fill:var(--me);opacity:.25}}.s{{fill:none;stroke:var(--s);stroke-width:2}}.z{{stroke:light-dark(#888,#999);stroke-dasharray:4 5}}
button{{font:inherit;padding:4px 12px;border:1px solid var(--l);border-radius:6px;background:none;color:inherit;cursor:pointer}}section{{border-top:1px solid var(--l);margin-top:22px}}h2{{font-size:19px;margin:14px 0 0}}p{{margin:4px 0 10px}}small{{opacity:.8}}</style>
<h1>Fale melodii</h1><p><b style="color:var(--me)">Pomarańczowa fala</b> to melodia bez cichych spółgłosek. <b style="color:var(--s)">Niebieska krzywa</b> to łagodny łuk całej kwestii. Wypełnienie między nimi to drobniejszy ruch na sylabach. „My z łukiem aktora”: podmieniony tylko niebieski łuk, drobny ruch został nasz. Przerywana linia to zwykła wysokość głosu tej postaci. Przerwa w fali to pauza. Litery stoją tam, gdzie je słychać: samogłoski grubo, spółgłoski blado. Blada, podkreślona samogłoska: głos za cichy lub zbyt szorstki, żeby zmierzyć wysokość. Liczby pod wykresem: początek → środek → koniec łuku, w półtonach od zwykłej wysokości.</p>{out}
<script>let a;function p(f){{if(a)a.pause();a=new Audio(f);a.play()}}</script></html>""")
for r in log: print(*r)
