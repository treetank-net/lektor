"""Piper in a process of its own (piper-tts is GPL-3, so nothing of ours imports it): python of venv/piper. Usage: piper_say.py VOICE.onnx
In: one JSON a line, {"text", "scale": 1 = usual length}. Out, for each: rate and number of samples (two 4-byte integers), then the samples, 16 bit."""
import json, struct, sys
try: from piper_tts import PiperVoice, SynthesisConfig
except ImportError: from piper import PiperVoice, SynthesisConfig
if __name__ == "__main__":
    v = PiperVoice.load(sys.argv[1]); o = sys.stdout.buffer
    for q in sys.stdin: q = json.loads(q); C = list(v.synthesize(q["text"], SynthesisConfig(length_scale=q.get("scale", 1.)))); x = b"".join(c.audio_int16_bytes for c in C); o.write(struct.pack("<II", C[0].sample_rate if C else v.config.sample_rate, len(x) // 2) + x); o.flush()
