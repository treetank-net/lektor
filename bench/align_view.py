"""Spectrogram of the actor's lines with three word/syllable segmentations drawn over it, to judge by eye which one
fits (owner, 11:41: compare Whisper's word edges against a spectrogram):
  - Whisper word timestamps (en_words.json),
  - CTC forced alignment, wav2vec2 (en_words_fa.json),
  - syllable nuclei from intensity peaks (word_prosody.nuclei),
plus the pitch track. (venv/edge) VOCALS PLAN WP_DIR OUT_DIR  ->  OUT_DIR/NNNN.png + index.html
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prosody_transfer import load, f0_track  # noqa: E402
from word_prosody import intensity, nuclei  # noqa: E402

W, H = 1400, 360


def main():
    vocals, plan, wp, out = sys.argv[1:5]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = {str(ln["id"]): ln for ln in json.load(open(plan))["lines"]}
    wh = json.load(open(Path(wp) / "en_words.json"))
    fa = json.load(open(Path(wp) / "en_words_fa.json"))
    html = ["<!doctype html><meta charset=utf-8><title>Granice słów</title><style>body{font:14px sans-serif;"
            "background:#111;color:#ddd} svg text{font:12px sans-serif} .k{display:inline-block;width:14px;"
            "height:4px;margin:0 4px 2px 12px}</style><h2>Granice słów na spektrogramie (wokal z Demucs)</h2>"
            "<p><span class=k style=background:#f55></span>Whisper (górny pas)"
            "<span class=k style=background:#5f5></span>forced alignment wav2vec2 (środkowy pas)"
            "<span class=k style=background:#ff5></span>sylaby z głośności (pionowe kreski)"
            "<span class=k style=background:#5cf></span>wysokość głosu (80-400 Hz, skala log)</p>"]
    for i in wh:
        ln = lines[i]
        s0 = max(0.0, min(ln["start"] - 0.3, wh[i][0][1] - 0.2, fa[i][0][1] - 0.2))
        s1 = max(ln["end"] + 0.3, wh[i][-1][2] + 0.3, fa[i][-1][2] + 0.3)
        d = s1 - s0
        png = out / f"{int(i):04d}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(s0), "-t", str(d), "-i", vocals, "-lavfi",
                        f"aresample=16000,showspectrumpic=s={W}x{H}:legend=0:scale=log:color=intensity:fscale=log",
                        str(png)], check=True)
        snd = load(vocals, s0, d)
        t, f = f0_track(snd)
        ti, iv = intensity(snd)
        vo = lambda x: bool(np.interp(x, t, (f > 0).astype(float)) > 0.5)
        pk = nuclei(ti, iv, 0, snd.xmax, vo, float(np.percentile(iv, 90)) - 25)
        X = lambda tt: (tt) / d * W
        Y = lambda hz: H - (np.log(hz / 80) / np.log(400 / 80)) * H
        svg = [f'<svg width={W} height={H + 60} style="display:block">',
               f'<image href="{png.name}" x=0 y=60 width={W} height={H} preserveAspectRatio="none"/>']
        for row, (words, col) in enumerate(((wh[i], "#f55"), (fa[i], "#5f5"))):
            y = 4 + row * 28
            for w, a, b in words:
                xa, xb = X(a - s0), X(b - s0)
                svg.append(f'<rect x={xa:.1f} y={y} width={max(xb - xa, 1):.1f} height=22 fill="{col}" '
                           f'fill-opacity=0.25 stroke="{col}"/><text x={xa + 3:.1f} y={y + 15} fill="{col}">{w}</text>')
                svg.append(f'<line x1={xa:.1f} x2={xa:.1f} y1=60 y2={H + 60} stroke="{col}" stroke-opacity=0.5 '
                           f'stroke-dasharray="{4 if row == 0 else 1},3"/>')
        for k in pk:
            x = X(ti[k])
            svg.append(f'<line x1={x:.1f} x2={x:.1f} y1={H + 20} y2={H + 60} stroke="#ff5" stroke-width=3 />')
        pts = " ".join(f"{X(tt):.1f},{Y(hz) + 60:.1f}" if hz > 0 else "M" for tt, hz in zip(t, f))
        segs = [s.strip() for s in pts.split("M") if s.strip()]
        for sgm in segs:
            svg.append(f'<polyline points="{sgm}" fill=none stroke="#5cf" stroke-width=2 />')
        svg.append("</svg>")
        html.append(f"<h3>{i}: {ln.get('text', '')}</h3>" + "".join(svg))
    (out / "index.html").write_text("\n".join(html))
    print(out / "index.html")


if __name__ == "__main__":
    main()
