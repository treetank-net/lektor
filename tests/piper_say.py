"""Stand-in for the voice generators on the card: Piper, on the processor. Usage (venv/piper):
piper_say.py IN_DIR OUT_DIR             every item of IN_DIR/manifest.json whose file is not there yet, like cbx_run.py and xvoice_run.py
piper_say.py --one TEXT_FILE OUT_WAV    one text, as a user's own program (--voice 'cmd:...')
No randomness, so a test which passed passes again; another seed = another tempo only."""
import json, os, sys, wave
from pathlib import Path
try: from piper_tts import PiperVoice, SynthesisConfig
except ImportError: from piper import PiperVoice, SynthesisConfig
MODEL = Path(os.environ.get("LEKTOR_TEST_PIPER") or Path.home() / ".cache/lektor-bench/models/piper/pl_PL-darkman-medium.onnx")


def say(voice, text, to, seed=0):
    part = to.with_suffix(".part")
    with wave.open(str(part), "wb") as w: voice.synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=1 + .04 * (seed % 3), noise_scale=0., noise_w_scale=0.))
    part.rename(to)


if __name__ == "__main__":
    if sys.argv[1] == "--one": say(PiperVoice.load(MODEL), Path(sys.argv[2]).read_text(encoding="utf-8"), Path(sys.argv[3]))
    else:
        I, O = map(Path, sys.argv[1:3]); N = [i for i in json.load(open(I / "manifest.json"))["items"] if not (O / i["out"]).exists()]; voice = PiperVoice.load(MODEL) if N else None
        for i in N:
            if not (I / i["ref"]).is_file(): sys.exit(f"{i['out']}: its sample {i['ref']} was not sent")
            say(voice, i["text"], O / i["out"], i.get("seed", 0))
            if (b := os.environ.get("LEKTOR_TEST_BREAK")) and i["out"].startswith(b): w = wave.open(str(O / i["out"])); q = w.getparams(); w.close(); w = wave.open(str(O / i["out"]), "wb"); w.setparams(q); w.writeframes(bytes(2 * q.nframes)); w.close()  # a broken recording, on purpose: silence
