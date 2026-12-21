#!/usr/bin/env python3
"""Minimal OpenAI-style speech server for local engines, so lektor can swap engines by URL.

  POST /v1/audio/speech {"model", "voice", "input", "speed"?, "response_format": "wav"} -> audio/wav
  GET  /v1/models, GET /v1/audio/voices

Engines (load once, run in the engine's own venv):
  python tts_server.py pocket     --ref REF.wav [--int8] [--port 8791]
  python tts_server.py chatterbox --device auto|cuda|xpu|mps|cpu [--ref REF.wav] [--port 8792]
  python tts_server.py piper      --model MODEL.onnx [--port 8793]
Extension: "reference_audio" (base64 WAV) in the request = clone/style from that clip for this request only.
Voices: "default" = the --ref clip (or the engine's built-in voice); any other voice name = voices/<name>.wav next to
--voices DIR, cloned on first use (engines that clone). Speed: Piper only; for the others lektor uses atempo
(spec ...&speed=0). Binds to 127.0.0.1 only.
"""
import argparse
import io
import json
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def wav_bytes(samples_f32, rate):
    import numpy as np
    a = np.clip(np.asarray(samples_f32, dtype=np.float32).squeeze(), -1, 1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes((a * 32767).astype("<i2").tobytes())
    return buf.getvalue()


class Pocket:
    def __init__(self, a):
        from pocket_tts import TTSModel
        self.m = TTSModel.load_model(config="hf://shefowl/pocket-tts-polish-6l/config.yaml", temp=0.3,
                                     quantize=a.int8)
        if a.threads:
            import torch
            torch.set_num_threads(a.threads)  # pocket_tts sets 1 thread while loading
        self.states, self.a = {"default": self.m.get_state_for_audio_prompt(a.ref)}, a

    def say(self, text, voice, speed):
        if voice not in self.states:
            self.states[voice] = self.m.get_state_for_audio_prompt(str(Path(self.a.voices) / f"{voice}.wav"))
        return wav_bytes(self.m.generate_audio(self.states[voice], text).numpy(), self.m.sample_rate)


class Chatterbox:
    def __init__(self, a):
        import perth  # needs pkg_resources (setuptools < 81); without it the watermarker class is None
        if perth.PerthImplicitWatermarker is None:
            perth.PerthImplicitWatermarker = perth.DummyWatermarker
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        if a.device == "auto":  # GPU when there is one, CPU as the portable fallback (any architecture, slow)
            import torch
            a.device = next((d for d, ok in (("cuda", torch.cuda.is_available()),
                                             ("xpu", hasattr(torch, "xpu") and torch.xpu.is_available()),
                                             ("mps", torch.backends.mps.is_available())) if ok), "cpu")
        print(f"chatterbox device: {a.device}", flush=True)
        self.m, self.a, self.cur = ChatterboxMultilingualTTS.from_pretrained(device=a.device), a, "builtin"
        if a.ref:
            self.m.prepare_conditionals(a.ref)
            self.cur = "default"

    def say(self, text, voice, speed):
        if voice != "default" and voice != self.cur:
            self.m.prepare_conditionals(str(Path(self.a.voices) / f"{voice}.wav"))
            self.cur = voice
        # Chatterbox's alignment analyser crashes on very short text ("Co?", "Nie."): it slices off the last
        # 5 text positions and takes max() of an empty tensor. Pad with a trailing pause and retry.
        for pad in ("", " …", " … …"):
            try:
                return wav_bytes(self.m.generate(text + pad, language_id="pl").cpu().numpy(), self.m.sr)
            except IndexError:
                if pad == " … …":
                    raise


class Piper:
    def __init__(self, a):
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig
        self.v, self.cfg = PiperVoice.load(a.model), SynthesisConfig

    def say(self, text, voice, speed):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self.v.synthesize_wav(text, wf, syn_config=self.cfg(length_scale=1.0 / (speed or 1.0)))
        return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["pocket", "chatterbox", "piper"])
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--ref")
    ap.add_argument("--voices", default="voices")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model")
    a = ap.parse_args()
    engine = {"pocket": Pocket, "chatterbox": Chatterbox, "piper": Piper}[a.engine](a)
    lock = threading.Lock()  # one synthesis at a time; models are not thread-safe

    class H(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/v1/models"):
                return self._json(200, {"data": [{"id": a.engine, "object": "model"}]})
            if self.path.startswith("/v1/audio/voices"):
                names = ["default"] + sorted(p.stem for p in Path(a.voices).glob("*.wav"))
                return self._json(200, {"voices": names})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/audio/speech"):
                return self._json(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                voice = req.get("voice", "default")
                if req.get("reference_audio"):  # lektor extension: a reference clip for this request only
                    import base64
                    import hashlib
                    data = base64.b64decode(req["reference_audio"])
                    voice = "_ref-" + hashlib.sha256(data).hexdigest()[:16]
                    path = Path(a.voices) / f"{voice}.wav"
                    if not path.exists():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(data)
                with lock:
                    audio = engine.say(req["input"], voice, req.get("speed"))
            except Exception as e:  # report, keep serving
                import traceback
                traceback.print_exc()
                sys.stderr.flush()
                return self._json(500, {"error": str(e)[:500]})
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)

        def log_message(self, *args):
            pass

    print(f"{a.engine} ready on http://127.0.0.1:{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
