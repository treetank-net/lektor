"""The actor's clip of each line for the listening page ("oryginał"): from the line's own words (word_prosody.own_words:
no neighbour cue's words, no other speaker's voice at the edges), 0.06 s before the first word, and to the end of the
voice's decay rather than a fixed 0.1 s after the last word (owner, 21:27: "all clips have their endings cut"; 5 of
14 originals ended above -25 dB of their loudest 50 ms). The end: the first frame 35 dB under the loudest within 0.35 s
after the last word, else the quietest frame there (the valley before the next voice); never past another voice
(pitch > 12 st over the speaker's median, 59's "John!"); 30 ms fade-out.

Usage (venv/edge): actor_clips.py VOCALS PLAN.json WP_DIR OUT_DIR [ids]
Writes OUT_DIR/NNNN-0-oryginal.wav (44.1 kHz mono).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parent))
import word_prosody as wpm  # noqa: E402
from pitch_track import track  # noqa: E402

vocals, plan_p, wp, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
SR = 44100
plan = json.load(open(plan_p))
lines = {str(ln["id"]): ln for ln in plan["lines"]}
order = sorted(plan["lines"], key=lambda l_: l_["start"])
wpm.NEIGHBOURS.update({str(l_["id"]): ((order[k - 1].get("text") or "") if k else "",
                                       (order[k + 1].get("text") or "") if k + 1 < len(order) else "")
                       for k, l_ in enumerate(order)})
enw = json.load(open(wp / "en_words_fa.json"))
ids = sys.argv[5].split(",") if len(sys.argv) > 5 else list(enw)


def load(s, d):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{s:.3f}", "-t", f"{d:.3f}", "-i", vocals, "-ac", "1",
                          "-ar", str(SR), "-f", "f64le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float64).copy()


for i in ids:
    ln = lines[i]
    hz = plan["profiles"][ln["spk"]]["hz"]
    words = wpm.own_words(vocals, ln, [tuple(x) for x in enw[i]], hz)
    # 0.06 s before the first word, faded in (0.15 s caught Johnny's breath before Barbra's line 6, owner 21:57)
    s0, e0 = max(0.0, words[0][1] - 0.06), words[-1][2]
    x = load(s0, e0 - s0 + 0.4)
    snd = parselmouth.Sound(x, SR)
    it = snd.to_intensity(time_step=0.01, minimum_pitch=75)
    t, hzs, _ = [np.array(v, float) for v in track(snd)]
    hzs = np.nan_to_num(hzs)
    top = float(np.max(it.values))
    # the first frame 35 dB under the loudest; if the sound never gets that quiet (Demucs' residue, the next line
    # coming in: 5 and 27 ran into Barbra's reply), the quietest frame of the window, the valley before what follows;
    # never past another voice
    end, best = e0 - s0, (1e9, e0 - s0)
    for q in np.arange(e0 - s0, e0 - s0 + 0.35, 0.01):
        lv = it.get_value(q)
        f = float(np.interp(q, t, hzs, left=0, right=0)) if len(t) else 0.0
        if f > 0 and 12 * np.log2(f / hz) > 12:
            break
        if lv is None or np.isnan(lv) or lv < top - 35:
            best = (-1e9, q)
            break
        if lv < best[0]:
            best = (lv, q)
    end = best[1] + 0.01
    n = int(end * SR)
    y = x[:n]
    k = min(len(y), int(0.03 * SR))
    y[len(y) - k:] *= np.linspace(1, 0, k)
    k = min(len(y), int(0.02 * SR))
    y[:k] *= np.linspace(0, 1, k)
    parselmouth.Sound(y, SR).save(str(out / f"{int(i):04d}-0-oryginal.wav"), "WAV")
    print(i, f"words end +{end - (e0 - s0):.2f} s")
