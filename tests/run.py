#!/usr/bin/env python3
"""Tests of the scaffolding, never of the sound.
  python3 tests/run.py                                seconds: subtitles, sentences, the choices (presets, old names), wrong command lines. No card, network or media
  python3 tests/run.py chain        minutes: 19 s of film through every stage of a voice-over (roles, narrator), Piper instead of the card; over 5 minutes = failed
  python3 tests/run.py chain gender quick piper    the same for the presets: gender by fast, the full dubbing by fast (one recording is broken on purpose and must be said again), the narrator by fastest; any of the names alone too
  python3 tests/run.py chain dub    the same for the full dubbing; 17 minutes on a busy laptop, because its takes are judged on the processor, so only when asked for; over 30 = failed"""
import importlib.util, os, signal, subprocess, sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
HERE = Path(__file__).resolve().parent; LIMIT = 300


def program():  # the program `lektor` as a module: it has no .py suffix
    sys.dont_write_bytecode = True; l = SourceFileLoader("lektor_program", str(HERE.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l)); l.exec_module(m); return m


if __name__ == "__main__":
    a = sys.argv[1:]; py = sys.executable; od = program().BASE / "venv/od/bin/python"
    if (a or not all(map(importlib.util.find_spec, ("numpy", "soundfile")))) and od.exists(): py = str(od)
    if a and a[0] != "chain": sys.exit(__doc__)
    p = subprocess.Popen([py, str(HERE / ("chain.py" if a else "units.py")), *a[1:]], start_new_session=True)
    try: sys.exit(p.wait(1800 if "dub" in a else LIMIT if a else 60))
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as e: os.killpg(p.pid, signal.SIGTERM); sys.exit(f"FAILED: {'stopped' if isinstance(e, KeyboardInterrupt) else f'over the time limit of {e.timeout:.0f} s (load of this machine now: {os.getloadavg()[0]:.0f} on {os.cpu_count()} cores)'}")  # its own group: nothing else is touched
