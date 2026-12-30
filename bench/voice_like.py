"""Is it still the same actor? Likeness of a clip to the actor: cosine (NOT per cent) of its 3D-Speaker ERes2Net embedding to the mean of his real lines in the film; higher = closer.
How sure (real lines of four men of the film, 2026-12-30): the man himself .56-.65, another man .19-.23; with the limit at .38 it is wrong in 4 % of clips of 1.2-2 s (n 25/75), 10 % of longer ones (42/126),
15 % of shorter ones (11/33); against ONE sample 10-27 %. Speakers of the second scene were told apart by a program, so some of the errors may be its.
Usage (venv/od, from bench/): voice_like.py BENCH SPEAKER WAV..."""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np, soundfile as sf
MODEL = Path("~/.cache/lektor-bench/src/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx").expanduser()


@lru_cache(1)
def model():
    import sherpa_onnx; return sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODEL), num_threads=1))


def embed(x, r):
    from scipy.signal import resample_poly
    x = x.mean(1) if x.ndim > 1 else x; g = np.gcd(r, 16000); x = resample_poly(x, 16000 // g, r // g).astype("float32"); s = model().create_stream(); s.accept_waveform(16000, x); s.input_finished(); v = np.array(model().compute(s)); return v / np.linalg.norm(v)


def voice(f): return embed(*sf.read(f, dtype="float32"))


def hz(f):
    import parselmouth
    q = parselmouth.Sound(str(f)).convert_to_mono().to_pitch_ac(pitch_floor=60., pitch_ceiling=500.).selected_array; h = q["frequency"][(q["frequency"] > 0) & (q["strength"] > .5)]; return float(np.median(h)) if len(h) > 9 else None


@lru_cache(16)
def usual(B, who):  # the actor: the mean of his real lines over 1.5 s from the separated voice; one sample is wrong far more often
    import json, scene_full
    B = Path(B); V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; f = B / f"out/night_in/ref/{who}.wav"
    L = json.load(open(B / "lines.json")) if (B / "lines.json").exists() else scene_full.T; L = [l for l in L if l[1] == who and l[3] - l[2] >= 1.5][:40]
    u = B / "targets/used.json"; used = json.load(open(u)).get(who, []) if u.exists() else []; rest = [l for l in L if l[0] not in used]; L = rest if len(rest) >= 3 else L  # lines given to the voice changer as its sample would praise it for copying them (Barbra: 7 of 10 with them, 2 without; 2026-12-30)
    if len(L) < 3 or not V.exists(): return (voice(f), hz(f), 1) if f.exists() else None
    r = sf.info(V).samplerate; X = [sf.read(V, start=int(l[2] * r), stop=int(l[3] * r), dtype="float32")[0] for l in L]; m = np.mean([embed(x, r) for x in X], 0); return m / np.linalg.norm(m), f.exists() and hz(f) or None, len(L)


def like(B, who, f):  # -> dict, or None without a sample of this speaker
    s = usual(str(B), who) if MODEL.exists() else None
    if s is None: return None
    h = hz(f); return dict(like=round(float(voice(f) @ s[0]), 2), lines=s[2], hz=h and round(h), sample_hz=s[1] and round(s[1]), higher=round(12 * np.log2(h / s[1]), 1) if h and s[1] else None)


if __name__ == "__main__":
    B, w = Path(sys.argv[1]).expanduser(), sys.argv[2]
    for f in sys.argv[3:]: print(like(B, w, f), f)
