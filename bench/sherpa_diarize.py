"""Token-free diarization with sherpa-onnx (pyannote segmentation 3.0 as ONNX + a speaker-embedding model), to
compare with proto/diarize.py and as a drop-in for open-dubbing's pyannote step.

  python sherpa_diarize.py AUDIO.wav MODELS_DIR [--subs SUBS.srt --offset S] [--threshold 0.5] [--speakers N]

Prints speaker turns; with --subs, the speaker of each cue (largest overlap) next to its text.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("models")
    ap.add_argument("--embedding", default="3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx")
    ap.add_argument("--subs")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--speakers", type=int, default=-1)
    ap.add_argument("--json")
    a = ap.parse_args()
    m = Path(a.models)
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(m / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(m / a.embedding)),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=a.speakers, threshold=a.threshold),
        min_duration_on=0.3, min_duration_off=0.5)
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a.audio, "-ac", "1", "-ar", str(sd.sample_rate),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    t0 = time.perf_counter()
    segs = sd.process(x).sort_by_start_time()
    took = time.perf_counter() - t0
    turns = [(s.start + a.offset, s.end + a.offset, f"S{s.speaker}") for s in segs]
    print(json.dumps({"audio_s": round(len(x) / sd.sample_rate, 1), "took_s": round(took, 1),
                      "speakers": len({t[2] for t in turns}), "turns": len(turns)}))
    if a.json:
        Path(a.json).write_text(json.dumps(turns))
    if a.subs:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "proto"))
        from lektor import parse_subs
        lo, hi = a.offset, a.offset + len(x) / sd.sample_rate
        for c in parse_subs(a.subs):
            if not (lo <= c["start"] < hi) or not c["text"]:
                continue
            ov = {}
            for s, e, spk in turns:
                o = min(e, c["end"]) - max(s, c["start"])
                if o > 0:
                    ov[spk] = ov.get(spk, 0) + o
            spk = max(ov, key=ov.get) if ov else "-"
            print(f"{c['start']:6.0f} {spk:4} {c.get('label', '')[:6]:6} {c['text'][:60]}")
    else:
        for s, e, spk in turns:
            print(f"{s:7.1f} {e:7.1f} {spk}")


if __name__ == "__main__":
    main()
