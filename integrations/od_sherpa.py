"""Run open-dubbing (Softcatalà) with sherpa-onnx diarization instead of the gated pyannote 3.1 pipeline, so no
HuggingFace token is needed. Same CLI as `open-dubbing`; models from $OD_SHERPA_MODELS (default
~/.cache/lektor-bench/src/sherpa) and threshold from $OD_SHERPA_THRESHOLD (default 0.9).

  OD_SHERPA_MODELS=... python od_sherpa.py --input_file v.mp4 --target_language pol --tts cli ...
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("OD_SHERPA_MODELS", Path.home() / ".cache/lektor-bench/src/sherpa"))
THRESHOLD = float(os.environ.get("OD_SHERPA_THRESHOLD", "0.9"))


def sherpa_timestamps(*, audio_file, pipeline=None, device="cpu"):
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(MODELS / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx")),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=THRESHOLD),
        min_duration_on=0.3, min_duration_off=0.5)
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", audio_file, "-ac", "1", "-ar", str(sd.sample_rate),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    segs = sd.process(np.frombuffer(raw, np.float32)).sort_by_start_time()
    return [{"start": s.start, "end": s.end, "speaker_id": f"SPEAKER_{s.speaker:02d}"} for s in segs]


def main():
    from open_dubbing import audio_processing, dubbing, main as od_main
    audio_processing.create_pyannote_timestamps = sherpa_timestamps
    dubbing.Dubber.pyannote_pipeline = property(lambda self: "sherpa-onnx")   # truthy: skips the token check
    os.environ.setdefault("HF_TOKEN", "not-needed")                            # get_token() insists on one
    sys.argv[0] = "open-dubbing"
    od_main.main()


if __name__ == "__main__":
    main()
