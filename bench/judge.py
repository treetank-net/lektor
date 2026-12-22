"""Automatic dub-line checks, to see whether cheap metrics reproduce the owner's ear.

Usage (venv/od: faster-whisper + sherpa-onnx): python -I judge.py DIR SPK_MODEL.onnx [--variants a,b,...]
DIR holds rows.json [{"id", "say"}], NNNN-0-oryginal.wav (the actor) and NNNN-VARIANT.wav.
Per variant (mean over lines):
  cer      character error rate of Whisper (medium, language not forced) against the intended text; lower is better
  pl_prob  Whisper's language-ID probability for Polish (not forced); a foreign accent should lower it; higher better
  spk_sim  cosine similarity of 3D-Speaker ERes2Net embeddings, dub line vs the actor's line; higher = closer timbre
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx as so
from faster_whisper import WhisperModel

d, spk_model = Path(sys.argv[1]), sys.argv[2]
rows = json.load(open(d / "rows.json"))
variants = (sys.argv[sys.argv.index("--variants") + 1].split(",") if "--variants" in sys.argv else
            sorted({p.stem.split("-", 1)[1] for p in d.glob("[0-9][0-9][0-9][0-9]-*.wav")} - {"0-oryginal"}))
asr = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=4)
ext = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=spk_model, num_threads=4))


def load16(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def emb(x):
    s = ext.create_stream()
    s.accept_waveform(16000, x)
    s.input_finished()
    e = np.array(ext.compute(s))
    return e / np.linalg.norm(e)


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return dp[-1] / max(1, len(r))


per = {v: [] for v in variants}
for r in rows:
    i = r["id"]
    actor = emb(load16(d / f"{i:04d}-0-oryginal.wav"))
    for v in variants:
        p = d / f"{i:04d}-{v}.wav"
        if not p.exists():
            continue
        x = load16(p)
        # one pass, language not forced: the hypothesis feeds CER and the language-ID probabilities feed pl_prob
        segs, info = asr.transcribe(x, beam_size=1, without_timestamps=True)
        hyp = " ".join(s.text for s in segs)
        pl = dict(info.all_language_probs or []).get("pl", 0.0)
        m = {"id": i, "hyp": hyp.strip(), "cer": round(cer(r["say"], hyp), 3), "pl_prob": round(pl, 3),
             "spk_sim": round(float(actor @ emb(x)), 3)}
        per[v].append(m)
        print(v, json.dumps(m, ensure_ascii=False), flush=True)
        with open(d / "judge.jsonl", "a") as f:
            f.write(json.dumps({"v": v, **m}, ensure_ascii=False) + "\n")
summary = {v: {k: round(float(np.mean([m[k] for m in ms])), 3) for k in ("cer", "pl_prob", "spk_sim")}
           for v, ms in per.items() if ms}
json.dump({"summary": summary, "lines": per}, open(d / "judge.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summary, indent=1))
