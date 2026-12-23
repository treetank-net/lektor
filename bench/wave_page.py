"""Curves redrawn the way the owner listens: consonants bridged, one smooth wave, the steady fall as a straight line, the movement around it
filled in, the character's usual height, letters on the wave where they are heard, words below. Usage: wave_page.py x BENCH EDITOR_PORT -> listen/fale/index.html"""
import html, json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
import pl_align
from abs_loop import _fa, words_of
from melody_repr_weight import weight
from pitch_track import track
from scene_full import SR, T, VOC, rd
B = Path(sys.argv[2]).expanduser(); O = B / "listen/fale"; TMP = O / "tmp"
(TMP / "wav").mkdir(parents=True, exist_ok=True)
MED = {("S0", 0): 259, ("S0", 1): 258, ("S1", 0): 143, ("S1", 1): 113}  # usual height in Hz, actor / ours, bench/line_height.py
POOLED = {27: "Oh look I already lost an hour's sleep in the time change"}
W, H, LO, HI = 1000, 250, -13, 17


def wave(snd, med, ws):
    t, hz, db = track(snd)
    said = np.zeros(len(t), bool)
    for _, p, e in ws:  # only while a word is spoken: the scene's own sounds have pitch too (owner, 23:22, line 56)
        said |= (t >= p - .03) & (t <= e + .03)
    db = np.where(said, db, -100.); db -= db.max(); w = weight(db, t)
    y = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1) / med), np.nan)
    k = np.where(said & np.isfinite(y) & (w > .4) & (db > -25))[0]
    cut = np.where((np.diff(y[k]) ** 2 > 25) | (np.diff(k) > 6))[0] + 1       # pieces between jumps and holes
    P = [p for p in np.split(k, cut) if len(p) >= 3] or [k]
    keep = []
    for i, p in enumerate(P):  # a short piece about an octave from its neighbours is a tracker's slip; any other jump is real (owner, 23:24: "they're" in 56 was lost)
        nb = [np.median(y[P[j]]) for j in (i - 1, i + 1) if 0 <= j < len(P) and len(P[j]) > len(p)]
        if not (len(p) < 10 and nb and all(10.5 < abs(np.median(y[p]) - m) < 13.5 for m in nb)):
            keep.append(p)
    k = np.concatenate(keep); x, v, u = t[k], y[k], w[k]
    g = np.arange(x[0], x[-1] + .005, .01)
    K = np.exp(-.5 * ((g[:, None] - x[None]) / .045) ** 2) * u[None]; s = K.sum(1)
    c = np.where(s > .5, (K @ v) / np.maximum(s, 1e-9), np.nan)
    ok = np.isfinite(c); c = np.interp(g, g[ok], c[ok])
    gap = np.array([np.abs(x - q).min() for q in g])                          # distance to the nearest heard moment
    a, b = np.polyfit(x, v, 1, w=np.sqrt(u))
    r = c - (a * g + b); hrd = gap < .03
    return g, c, gap, a, b, float(np.percentile(r[hrd], 95) - np.percentile(r[hrd], 5)), float(np.average(v, weights=u))


def spans(snd, text, name):
    """-> words [(word, from, to)], letters [(letter, time, first of a word)]"""
    import torch, torchaudio
    snd.save(str(TMP / "wav" / f"{name}.wav"), "WAV"); F = _fa(); fs = F["b"].sample_rate
    cl = [w for w in ("".join(c for c in w if c.translate(pl_align.ROMAN) in F["dic"]) for w in text.lower().split()) if w]
    x = torchaudio.functional.resample(torch.tensor(snd.values[:1], dtype=torch.float32), int(snd.sampling_frequency), fs)
    with torch.inference_mode():
        em, _ = F["model"](x)
        sp = F["al"](em[0], F["tok"]([w.translate(pl_align.ROMAN) for w in cl]))
    fr = x.size(1) / em.size(1) / fs
    pl_align.FA_CACHE[name] = {"words": cl, "spans": [[(q.start, q.end, q.score) for q in w] for w in sp], "fr": fr}  # one pass serves both
    m = {"file_id": name, "normalized_text": text, "raw_text": text, "emotion": "", "speaker_id": "", "gender": "", "dur": snd.xmax}
    W_ = [(q["w"], q["t0"], q["t1"]) for q in pl_align.align_one(TMP, m, F["model"], F["tok"], F["al"], F["dic"], fs)["words"]]
    assert all(len(w) == len(q) for w, q in zip(cl, sp)), "letters and spans differ"
    return W_, [(c, (q.start + q.end) / 2 * fr, i == 0) for w, qs in zip(cl, sp) for i, (c, q) in enumerate(zip(w, qs))]


def svg(q, wl, dur, vowels):
    ws, ls = wl
    g, c, gap, a, b, mv, h = q
    X = lambda x: 8 + x / dur * (W - 16); Y = lambda v: 6 + (HI - np.clip(v, LO, HI)) / (HI - LO) * (H - 36)
    s = f'<line x1="0" x2="{W}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" class="z"/>'
    brk = np.r_[0, np.where(np.abs(np.diff((gap > .1).astype(int))) > 0)[0] + 1, len(g)]  # over 0.2 s without voice = a real break
    for i, j in zip(brk[:-1], brk[1:]):
        if gap[i:j].max() > .1 or j - i < 3:
            continue
        P = " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(g[i:j], c[i:j])); L = f"{X(g[j-1]):.1f},{Y(a*g[j-1]+b):.1f} {X(g[i]):.1f},{Y(a*g[i]+b):.1f}"
        s += f'<polygon points="{P} {L}" class="f"/><polyline points="{P}" class="m"/>'
    s += f'<line x1="{X(g[0]):.1f}" y1="{Y(a*g[0]+b):.1f}" x2="{X(g[-1]):.1f}" y2="{Y(a*g[-1]+b):.1f}" class="s"/>'
    at = -99; miss = []
    for ch, p, first in ls:  # letters keep their time, but never overlap
        at = max(X(p), at + (12 if first else 9.5))
        no = ch in vowels and np.interp(p, g, gap, left=9, right=9) > .05  # a vowel whose pitch could not be measured
        miss += [ch] * int(no)
        s += f'<text x="{at:.1f}" y="{max(Y(np.interp(p, g, c)) - 11, 13):.1f}" class="{"n" if no else "v" if ch in vowels else "c"}">{html.escape(ch)}</text>'
    for w, p, e in ws:
        s += f'<line x1="{X(p):.1f}" x2="{X(e):.1f}" y1="{H - 30}" y2="{H - 30}" class="w"/>'
    last = -99
    for w, p, e in ws:
        x = (X(p) + X(e)) / 2; low = x - last < 4.2 * len(w) + 14; last = x if not low else -99
        s += f'<text x="{x:.0f}" y="{H - (4 if low else 17)}">{html.escape(w)}</text>'
    log.append(("  vowels without a curve:", len(miss), "of", sum(q[0] in vowels for q in ls), "".join(miss)))
    return f'<svg viewBox="0 0 {W} {H}">{s}</svg>'


SAY = {55: "Za nisko i za mało dramatycznie.", 56: "U nas stały zjazd, u aktora góra, dół, góra, dół.", 58: "U nas dobra emocja.", 60: "U aktora szczyt fali, u nas płasko.",
       10: "Aktor akcentuje „she” i „this”, my nic szczególnie.", 27: "U nas melodia podkreśla „zmianę” i „czasu”, słychać gniew.", 32: "Zaśpiew w „gone”. U nas trochę akcentu w „nie ma”.",
       38: "Irytacja z dużej melodii i z pocięcia na kawałki."}
edit = lambda i: B / f"learn/owner/curves-20261223/{i:04d}-good.wav"
out, log = "", []
for i in SAY:
    e = next(t for t in T if t[0] == str(i)); f = B / f"learn/one/pick/{i:04d}.wav"
    text = e[5]
    if i in (10, 27, 32, 38):
        f = edit(i); text = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[3]}/line/{i}?take=0"))["text"]
    A = parselmouth.Sound(rd(VOC, e[2], e[3]), SR); M = parselmouth.Sound(str(f)).convert_to_mono(); c = ""; D = max(A.xmax, M.xmax)
    for n, (snd, tx, nm) in enumerate(((A, " ".join(re.sub(r"[^a-z' ]", " ", (e[4] or POOLED[i]).lower()).split()), "aktor"), (M, " ".join(words_of(text)), "my"))):
        y = snd.values[0]; fn = f"{i}-{n}.wav"; parselmouth.Sound(.8 * y / np.abs(y).max(), snd.sampling_frequency).save(str(O / fn), "WAV")
        wl = spans(snd, tx, f'{i}-{n}'); q = wave(snd, MED[e[1], n], wl[0]); log.append((i, nm, f"slope {q[3]:+.1f} moves {q[5]:.1f} height {q[6]:+.1f}"))
        z = lambda v: f"{v:.0f}" if abs(v) >= 1 else f"{v:.1f}".replace(".", ",")
        hh = "tak wysoko jak zwykle" if abs(q[6]) < .75 else f"{'wyżej' if q[6] > 0 else 'niżej'} niż zwykle o {z(abs(q[6]))}"
        dd = "nie opada" if abs(q[3]) < 1 else f"{'opada' if q[3] < 0 else 'rośnie'} o {z(abs(q[3]))} na sekundę"
        c += f"<div><button onclick=\"p('{fn}')\">▶ {nm}</button>{svg(q, wl, D, 'aeiouyąęó' if n else 'aeiouy')}<small>ruch {z(q[5])} · {dd} · {hh}</small></div>"
    out += f"<section><h2>{i}. {html.escape(text)}</h2><p>Twoja uwaga: {SAY[i]}</p><div class='g'>{c}</div></section>"
(O / "index.html").write_text(f"""<!DOCTYPE html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><link rel="icon" href="data:,"><title>Fale melodii</title><style>
:root{{color-scheme:light dark;--me:light-dark(#c2410c,#fb923c);--s:light-dark(#2563eb,#7aa8ff);--l:light-dark(#ddd,#444)}}body{{max-width:1080px;margin:auto;padding:20px;font:16px/1.5 system-ui}}
.g{{display:grid;gap:14px}}svg{{width:100%;display:block;margin:6px 0;border:1px solid var(--l);border-radius:6px}}svg text{{font-size:12.5px;stroke:none;text-anchor:middle;fill:currentColor}}
.v{{font-weight:800;font-size:15px!important}}.c{{opacity:.6}}.n{{font-weight:800;font-size:15px!important;opacity:.35;text-decoration:underline dotted}}.w{{stroke:light-dark(#aaa,#777);stroke-width:2}}.m{{fill:none;stroke:var(--me);stroke-width:4;stroke-linecap:round;stroke-linejoin:round}}.f{{fill:var(--me);opacity:.25}}.s{{stroke:var(--s);stroke-width:2}}.z{{stroke:light-dark(#888,#999);stroke-dasharray:4 5}}
button{{font:inherit;padding:4px 12px;border:1px solid var(--l);border-radius:6px;background:none;color:inherit;cursor:pointer}}section{{border-top:1px solid var(--l);margin-top:22px}}h2{{font-size:19px;margin:14px 0 0}}p{{margin:4px 0 10px}}small{{opacity:.8}}</style>
<h1>Fale melodii</h1><p><b style="color:var(--me)">Pomarańczowa fala</b> to melodia bez cichych spółgłosek. <b style="color:var(--s)">Niebieska prosta</b> to ogólny zjazd lub wzrost. Wypełnienie między nimi to ruch góra-dół: im go więcej, tym żywiej. Przerywana linia to zwykła wysokość głosu tej postaci. Przerwa w fali to pauza. Litery stoją tam, gdzie je słychać: samogłoski grubo, spółgłoski blado. Blada, podkreślona samogłoska: głos za cichy lub zbyt szorstki, żeby zmierzyć wysokość. Liczby są w półtonach.</p>{out}
<script>let a;function p(f){{if(a)a.pause();a=new Audio(f);a.play()}}</script></html>""")
for r in log: print(*r)
