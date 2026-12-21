"""Canora Polish (Kokoro-82M fine-tune, Apache-2.0) via ONNX Runtime on CPU, for the listening comparison.

Usage: python -I canora_tts.py CANORA_DIR ROWS.json OUTDIR [--suffix canora]
ROWS.json: [{"id", "say", "f0"}]; f0 > 185 Hz -> voice zofia, else jakub. Writes OUTDIR/NNNN-SUFFIX.wav (24 kHz).
G2P is the model card's g2p_pl.py, which calls the espeak-ng (or espeak) program.
"""
import importlib
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

cd, rows, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
suffix = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else "canora"
sys.path.insert(0, str(cd))
g2p = importlib.import_module("g2p_pl").PolishG2P()
vocab = json.load(open(cd / "config.json"))["vocab"]
sess = ort.InferenceSession(str(cd / "onnx/model.onnx"), providers=["CPUExecutionProvider"])
voices = {v: np.fromfile(cd / f"voices/{v}.bin", dtype=np.float32).reshape(-1, 1, 256) for v in ("zofia", "jakub")}
stats = []
for r in rows:
    ph, _ = g2p(r["say"])
    ids = [0] + [vocab[p] for p in ph if p in vocab] + [0]
    v = voices["zofia" if r.get("f0", 0) > 185 else "jakub"]
    t = time.perf_counter()
    audio = sess.run(None, {"input_ids": np.array([ids], np.int64), "style": v[min(len(ph), len(v)) - 1],
                            "speed": np.ones(1, np.float32)})[0].reshape(-1)
    took = time.perf_counter() - t
    with wave.open(str(out / f"{r['id']:04d}-{suffix}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    stats.append(round(took / (len(audio) / 24000), 3))
print("rtf per line", stats)
