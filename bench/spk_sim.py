"""Same voice? Cosine of speaker embeddings (3D-Speaker ERes2Net) between a clip and a character's profile.
import: Spk(BENCH).emb(samples, rate)"""
from pathlib import Path
import numpy as np


class Spk:
    def __init__(self, bench):
        import sherpa_onnx
        m = Path(bench) / "src/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
        self.x = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(m), num_threads=4))

    def emb(self, y, sr):
        if sr != 16000:  # its own resampler prints a notice for every clip
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(sr), 16000)
            y, sr = resample_poly(y, 16000 // g, int(sr) // g), 16000
        s = self.x.create_stream()
        s.accept_waveform(sr, np.asarray(y, np.float32))
        s.input_finished()
        e = np.array(self.x.compute(s))
        return e / np.linalg.norm(e)
