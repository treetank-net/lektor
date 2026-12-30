"""Is it still the same actor? Likeness of a clip to the actor's own sample: cosine of 3D-Speaker ERes2Net embeddings, higher = closer, and the height of the voice.
Measured on the first scene (2026-12-30): the actor's real lines .5, raw takes .4, after Sidon and the fitting .3, another actor .1. Part of the fall after cleaning may be the sound of the recording, not the person.
Clips under 1.2 s say little. Usage (venv/od, from bench/): voice_like.py BENCH SPEAKER WAV..."""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np, soundfile as sf
MODEL = Path("~/.cache/lektor-bench/src/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx").expanduser()


@lru_cache(1)
def model():
    import sherpa_onnx; return sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODEL), num_threads=1))


def voice(f):
    from scipy.signal import resample_poly
    x, r = sf.read(f, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x; g = np.gcd(r, 16000); x = resample_poly(x, 16000 // g, r // g).astype("float32"); s = model().create_stream(); s.accept_waveform(16000, x); s.input_finished(); v = np.array(model().compute(s)); return v / np.linalg.norm(v)


def hz(f):
    import parselmouth
    q = parselmouth.Sound(str(f)).convert_to_mono().to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array; h = q["frequency"][(q["frequency"] > 0) & (q["strength"] > .5)]; return float(np.median(h)) if len(h) > 9 else None


@lru_cache(16)
def sample(B, who):
    f = Path(B) / f"out/night_in/ref/{who}.wav"; return (voice(f), hz(f)) if f.exists() else None


def like(B, who, f):  # -> dict, or None without a sample of this speaker
    s = sample(str(B), who)
    if s is None or not MODEL.exists(): return None
    h = hz(f); return dict(like=round(float(voice(f) @ s[0]), 2), hz=h and round(h), sample_hz=s[1] and round(s[1]), higher=round(12 * np.log2(h / s[1]), 1) if h and s[1] else None)


if __name__ == "__main__":
    B, w = Path(sys.argv[1]).expanduser(), sys.argv[2]
    for f in sys.argv[3:]: print(like(B, w, f), f)
