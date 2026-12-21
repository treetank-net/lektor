"""Context padding (owner, 2026-12-22): synthesise a line together with its neighbours (previous line before, next
line after) so the TTS phrases it as part of a conversation, then cut the target words out using the TTS's own
word timings (Edge WordBoundary). Question: does the surrounding text improve the target's prosody?

Usage (venv/edge): python -I context_pad.py SCRIPT.json ROWS.json OUTDIR
SCRIPT.json: lektor work/script.json (units with id/say); ROWS.json: [{"id", "say", "f0"}] lines to render.
Writes OUTDIR/NNNN-ctx.wav (24 kHz mono) and NNNN-ctx.json (what was synthesised, cut points).
"""
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import numpy as np

script, rows, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), Path(sys.argv[3])
say = {u["id"]: re.sub(r"\bJohnny\b", "Dżoni", u["say"]) for u in script if not u.get("drop") and u.get("say")}
order = sorted(say)
SR = 24000


def words(t):
    return re.findall(r"\w+", t.lower())


async def synth(text, voice):
    c = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    mp3, wb = b"", []
    async for ch in c.stream():
        if ch["type"] == "audio":
            mp3 += ch["data"]
        elif ch["type"] == "WordBoundary":
            wb.append((ch["text"], ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7))
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         input=mp3, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32), wb


async def main():
    for r in rows:
        i = r["id"]
        k = order.index(i)
        prev = say[order[k - 1]] if k > 0 else ""
        nxt = say[order[k + 1]] if k + 1 < len(order) else ""
        voice = "pl-PL-ZofiaNeural" if r["f0"] > 185 else "pl-PL-MarekNeural"
        x, wb = await synth(" ".join(t for t in (prev, r["say"], nxt) if t), voice)
        n_prev, n_tgt = len(words(prev)), len(words(r["say"]))
        if len(wb) < n_prev + n_tgt:
            print(i, "word boundaries do not match, skipped", len(wb), n_prev, n_tgt)
            continue
        first, last = wb[n_prev], wb[n_prev + n_tgt - 1]
        # cut in the middle of the pause before the first and after the last target word (max 0.15 s of pause)
        a = first[1] - min(0.15, (first[1] - wb[n_prev - 1][2]) / 2) if n_prev else 0.0
        b = last[2] + min(0.25, ((wb[n_prev + n_tgt][1] if len(wb) > n_prev + n_tgt else len(x) / SR) - last[2]) / 2)
        y = x[int(a * SR):int(b * SR)].copy()
        f = int(0.01 * SR)
        y[:f] *= np.linspace(0, 1, f)
        y[-f:] *= np.linspace(1, 0, f)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        str(out / f"{i:04d}-ctx.wav")], input=y.tobytes(), check=True)
        json.dump({"prev": prev, "say": r["say"], "next": nxt, "cut": [round(a, 3), round(b, 3)],
                   "target_words": [w[0] for w in wb[n_prev:n_prev + n_tgt]]},
                  open(out / f"{i:04d}-ctx.json", "w"), ensure_ascii=False, indent=1)
        print(i, round(a, 2), round(b, 2), [w[0] for w in wb[n_prev:n_prev + n_tgt]])


asyncio.run(main())
