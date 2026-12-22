"""Prosogram-style syllable view (owner, 14:05: draw the voice per syllable, see which changes are worth carrying over,
see the English high/low alternation). In the spirit of Mertens' Prosogram: per syllable nucleus (intensity peak,
frames within 3 dB of it, voiced) the pitch is stylised to a level or a glide (start -> end); a glide below the
glissando threshold (0.32 / T^2 st/s, T = nucleus duration) is not heard as a movement and is drawn level.

Per line, rows: the actor, a neutral English reading (Edge EN), Edge Polish, and the chosen outputs. Under each row:
range = p90 - p10 of syllable levels, alternation = mean |level difference| between neighbouring syllables (the
"higher, lower, higher" of English), glides = share of syllables with a heard movement.

(venv/edge) VOCALS PLAN WP_DIR OUT_DIR NAME=PATTERN ...   PATTERN with {i} for the 4-digit line id
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prosody_transfer import load, f0_track  # noqa: E402
from word_prosody import intensity, nuclei  # noqa: E402

PX, H, LO, HI = 320, 110, -9.0, 11.0


def stylize(snd):
    t, f = f0_track(snd)
    v = f > 0
    if v.sum() < 8:
        return [], 0.0, t, f
    st = np.where(v, 12 * np.log2(np.where(v, f, 1.0)), np.nan)
    med = float(np.nanmedian(st))
    ok = v & (np.abs(st - med) <= 9)
    ti, iv = intensity(snd)
    vo = lambda x: bool(np.interp(x, t, ok.astype(float)) > 0.5)
    pk = nuclei(ti, iv, 0, snd.xmax, vo, float(np.percentile(iv, 90)) - 25)
    syl = []
    for k in pk:
        a = b = k
        while a > 0 and iv[a - 1] > iv[k] - 3:
            a -= 1
        while b < len(iv) - 1 and iv[b + 1] > iv[k] - 3:
            b += 1
        m = (t >= ti[a]) & (t <= ti[b]) & ok
        if m.sum() < 3:
            continue
        x, y = t[m], st[m] - med
        T = max(x[-1] - x[0], 0.03)
        c = np.polyfit(x - x[0], y, 1)
        s0, s1 = float(c[1]), float(c[1] + c[0] * T)
        glide = abs(c[0]) >= 0.32 / T ** 2
        if not glide:
            s0 = s1 = float(np.mean(y))
        syl.append((float(x[0]), float(x[-1]), s0, s1, glide))
    return syl, med, t, f


def measures(syl):
    if len(syl) < 2:
        return {}
    lv = np.array([(a + b) / 2 for _, _, a, b, _ in syl])
    return {"range": float(np.percentile(lv, 90) - np.percentile(lv, 10)),
            "alt": float(np.mean(np.abs(np.diff(lv)))), "glides": sum(g for *_, g in syl) / len(syl)}


def row_svg(name, snd, words, w_px):
    syl, med, t, f = stylize(snd)
    t0 = syl[0][0] - 0.15 if syl else 0.0
    X = lambda x: (x - t0) * PX + 110
    Y = lambda v: 6 + (HI - float(np.clip(v, LO, HI))) / (HI - LO) * (H - 12)
    out = [f'<svg width={w_px} height={H + 18} style="display:block;background:#fafafa;border-bottom:1px solid #ddd">',
           f'<text x=4 y=16 font-size=12 font-weight=bold>{name}</text>']
    for lvl in (-6, -3, 0, 3, 6, 9):
        out.append(f'<line x1=105 x2={w_px} y1={Y(lvl):.1f} y2={Y(lvl):.1f} stroke="#{"bbb" if lvl == 0 else "eee"}"/>'
                   f'<text x=78 y={Y(lvl) + 4:.1f} font-size=10 fill="#999">{lvl:+d}</text>')
    v = f > 0
    if v.any():
        st = 12 * np.log2(np.where(v, f, 1.0)) - med
        pts, seg = [], []
        for tt, ok, s in zip(t, v & (np.abs(st) <= 9), st):
            if ok:
                seg.append(f"{X(tt):.1f},{Y(s):.1f}")
            elif seg:
                pts.append(seg)
                seg = []
        pts.append(seg)
        for sg in pts:
            if len(sg) > 1:
                out.append(f'<polyline points="{" ".join(sg)}" fill=none stroke="#9cf" stroke-width=1 />')
    for a, b, s0, s1, g in syl:
        out.append(f'<line x1={X(a):.1f} x2={X(b):.1f} y1={Y(s0):.1f} y2={Y(s1):.1f} stroke="{"#c00" if g else "#000"}" '
                   f'stroke-width=4 stroke-linecap=round />')
    for w, a, b in words or []:
        out.append(f'<text x={X(a):.1f} y={H + 14} font-size=11 fill="#555">{w}</text>')
    m = measures(syl)
    if m:
        out.append(f'<text x=4 y=34 font-size=11 fill="#333">zakres {m["range"]:.1f} st</text>'
                   f'<text x=4 y=48 font-size=11 fill="#333">skoki {m["alt"]:.1f} st</text>'
                   f'<text x=4 y=62 font-size=11 fill="#333">ruch {100 * m["glides"]:.0f} %</text>')
    out.append("</svg>")
    return "".join(out), m


def main():
    vocals, plan, wp, outd = sys.argv[1:5]
    tracks = [a.split("=", 1) for a in sys.argv[5:]]
    wp, outd = Path(wp), Path(outd)
    outd.mkdir(parents=True, exist_ok=True)
    lines = {str(ln["id"]): ln for ln in json.load(open(plan))["lines"]}
    fa = json.load(open(wp / "en_words_fa.json"))
    html = ['<!doctype html><meta charset=utf-8><title>Prozogram</title><style>body{font:14px sans-serif;margin:1em 2em}'
            '</style><h2>Prozogram: wysokość głosu sylaba po sylabie</h2><p>Każda kreska to jądro sylaby: '
            '<b>czarna</b> = ton płaski (ruch za mały lub za krótki, żeby ucho go usłyszało: próg glissanda 0,32/T² '
            'półtonu/s), <b>czerwona</b> = słyszalny ruch (wznoszenie / opadanie). Niebieska cienka linia = surowa '
            'wysokość. Oś pionowa: półtony względem mediany kwestii. Po lewej: <b>zakres</b> = rozpiętość poziomów '
            'sylab (p90 − p10), <b>skoki</b> = średnia różnica między sąsiednimi sylabami (to „raz wyżej, raz niżej”), '
            '<b>ruch</b> = odsetek sylab ze słyszalnym ruchem. Skala czasu wspólna (320 px/s), każdy wiersz od '
            'pierwszej sylaby.</p>']
    agg = {}
    for i in fa:
        ln = lines[i]
        o0 = ln["start"] - 0.3
        rows = [("aktor (EN)", load(vocals, o0, ln["end"] - ln["start"] + 0.6),
                 [(w, s - o0, e - o0) for w, s, e in fa[i]])]
        pe = wp / f"{int(i):04d}-edge-en.mp3"
        if pe.exists():
            rows.append(("Edge EN neutralny", load(pe), json.loads((wp / f"{int(i):04d}-edge-en.json").read_text())))
        rows.append(("Edge PL", load(wp / f"{int(i):04d}-edge.mp3"),
                     json.loads((wp / f"{int(i):04d}-edge.json").read_text())))
        for name, pat in tracks:
            p = Path(pat.format(i=f"{int(i):04d}"))
            if p.exists():
                rows.append((name, load(p), None))
        w_px = int(max(r[1].xmax for r in rows) * PX + 140)
        html.append(f"<h3>{i}. {ln['say']}</h3><p><i>{ln.get('text', '')}</i></p>")
        for name, snd, words in rows:
            svg, m = row_svg(name, snd, words, w_px)
            html.append(svg)
            for k, v in m.items():
                agg.setdefault(name, {}).setdefault(k, []).append(v)
    summ = ["<h3>Średnio na 14 kwestiach</h3><table border=1 cellpadding=4 style='border-collapse:collapse'>"
            "<tr><th>wiersz</th><th>zakres (st)</th><th>skoki (st)</th><th>ruch (%)</th></tr>"]
    for name, d in agg.items():
        summ.append(f"<tr><td>{name}</td><td>{np.mean(d['range']):.1f}</td><td>{np.mean(d['alt']):.1f}</td>"
                    f"<td>{100 * np.mean(d['glides']):.0f}</td></tr>")
    summ.append("</table>")
    html[1:1] = summ
    (outd / "index.html").write_text("\n".join(html))
    for name, d in agg.items():
        print(f"{name:<28} range {np.mean(d['range']):.1f}  alt {np.mean(d['alt']):.1f}  glides {100 * np.mean(d['glides']):.0f}%")


if __name__ == "__main__":
    main()
