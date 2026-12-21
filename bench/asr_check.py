"""Intelligibility check: transcribe each synthesized line with Whisper and compare with the input text.

Usage: python asr_check.py CORPUS.txt OUTDIR [model] [lang]
Writes OUTDIR/asr.json: per-line hypothesis and WER, plus the corpus WER (word error rate, 0 = every word recognised,
lower is better). Text is normalised (lowercase, punctuation stripped); numbers in the corpus are compared as
written, so a line where the TTS spells "1968" correctly but Whisper writes digits can still count as an error:
look at the hypotheses for those lines.
"""
import json
import re
import sys
from pathlib import Path

import subprocess

import jiwer
import numpy as np
from faster_whisper import WhisperModel

corpus, outdir = sys.argv[1], Path(sys.argv[2])
model_name = sys.argv[3] if len(sys.argv) > 3 else "medium"
lang = sys.argv[4] if len(sys.argv) > 4 else "pl"
lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]


def norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\s:]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


model = WhisperModel(model_name, device="cpu", compute_type="int8")
rows = []
for i, ref in enumerate(lines):
    wav = outdir / f"{i:03d}.wav"
    if not wav.exists():
        continue
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    segs, _ = model.transcribe(np.frombuffer(pcm, np.float32), language=lang, beam_size=5, vad_filter=False,
                               condition_on_previous_text=False)
    hyp = " ".join(s.text.strip() for s in segs)
    w = jiwer.wer(norm(ref), norm(hyp)) if norm(hyp) else 1.0
    rows.append({"i": i, "ref": ref, "hyp": hyp, "wer": round(w, 3)})

refs = [norm(r["ref"]) for r in rows]
hyps = [norm(r["hyp"]) or "-" for r in rows]
summary = {"lines": len(rows), "corpus_wer": round(jiwer.wer(refs, hyps), 4),
           "lines_with_errors": sum(1 for r in rows if r["wer"] > 0), "asr_model": model_name}
json.dump({"summary": summary, "rows": rows}, open(outdir / "asr.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary))
for r in rows:
    if r["wer"] > 0:
        print(f'{r["i"]:3d} {r["wer"]:.2f} | {r["ref"]} | {r["hyp"]}')
