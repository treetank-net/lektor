"""Short Polish samples from more natural voices for the listening page: Supertonic 3 (sherpa-onnx, 10 voices, local
CPU) and Edge TTS (Microsoft online, Marek/Zofia). Usage: voice_samples.py SUPERTONIC_DIR OUTDIR"""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TEXT = ("Zmianę czasu powinni zrobić pierwszego dnia lata. Jest ósma, a wciąż jest jasno. "
        "Matka chce pamiętać, a my jedziemy dwieście mil.")
st_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
stats = {}

import sherpa_onnx as so  # noqa: E402
cfg = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
    supertonic=so.OfflineTtsSupertonicModelConfig(
        duration_predictor=str(st_dir / "duration_predictor.int8.onnx"),
        text_encoder=str(st_dir / "text_encoder.int8.onnx"),
        vector_estimator=str(st_dir / "vector_estimator.int8.onnx"),
        vocoder=str(st_dir / "vocoder.int8.onnx"), tts_json=str(st_dir / "tts.json"),
        unicode_indexer=str(st_dir / "unicode_indexer.bin"), voice_style=str(st_dir / "voice.bin")),
    num_threads=4))
tts = so.OfflineTts(cfg)
print("speakers", tts.num_speakers, file=sys.stderr)
for sid in range(tts.num_speakers):
    g = so.GenerationConfig()
    g.sid, g.speed, g.num_steps = sid, 1.0, 8
    g.extra = {"lang": "pl"}
    t0 = time.perf_counter()
    a = tts.generate(TEXT, g)
    took = time.perf_counter() - t0
    x = np.asarray(a.samples, np.float32)
    p = out / f"supertonic3-{sid}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(a.sample_rate), "-ac", "1", "-i", "-",
                    str(p)], input=x.tobytes(), check=True)
    stats[p.name] = {"rtf": round(took / (len(x) / a.sample_rate), 3)}


async def edge():
    import edge_tts
    for v in ["pl-PL-MarekNeural", "pl-PL-ZofiaNeural"]:
        t0 = time.perf_counter()
        await edge_tts.Communicate(TEXT, v).save(str(out / f"edge-{v}.mp3"))
        stats[f"edge-{v}.mp3"] = {"seconds": round(time.perf_counter() - t0, 2)}
asyncio.run(edge())
print(json.dumps(stats))
