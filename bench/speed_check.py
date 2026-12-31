"""How long the judging takes on this machine: speech recognition, voice print, Praat pitch on the same six clips, 4 threads. Usage: speed_check.py DIR"""
import sys, time
from pathlib import Path
import soundfile as sf
F = [Path(sys.argv[1]) / f"{k}-0.wav" for k in ("0003", "0007", "0013", "0019", "0028", "0037")]
def go(n, f):
    f(F[0]); t = time.time(); [f(x) for x in F]; print(f"{n}: {(time.time() - t) / len(F):.2f} s a clip", flush=True)  # the first call loads the model, not counted
try: from heard import heard; go("recognition", lambda f: heard(f, "x"))
except Exception as e: print("recognition: not possible here:", repr(e)[:160])
try: from voice_like import voice, hz; go("voice print", voice)
except Exception as e: print("voice print: not possible here:", repr(e)[:160])
try: go("pitch", hz)
except Exception as e: print("pitch:", repr(e)[:160])
