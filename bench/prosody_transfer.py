"""Intonation experiment: Polish TTS line (Edge TTS) vs. the same line with the actor's prosody imposed.

Variants per line, all resynthesised with PSOLA (voice_tools.py; until 2027-01-01 Praat's):
  raw      the TTS output as is
  energy   Polish pitch shape kept; pitch level relative to the actor's own average, pitch range and loudness of the
           original line transferred (language-independent part of the prosody)
  contour  the actor's whole pitch contour time-stretched onto the Polish line (owner's "curve" idea; may sound like
           an English calque because stresses fall on other syllables)
Usage: prosody_transfer.py VOCALS.wav SCRIPT.json OUTDIR --ids 1,3,6 [--offset 0]
SCRIPT.json is lektor's work/script.json (start/end relative to VOCALS, "say", "voice_key"); voices: spk1 male.
"""
import argparse
import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import voice_tools
from voice_tools import call

VOICE = {"m": "pl-PL-MarekNeural", "f": "pl-PL-ZofiaNeural"}


def load(path, start=None, dur=None, sr=24000):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start), "-t", str(dur)] if start is not None else []) + \
          ["-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f64le", "-"]
    return voice_tools.Sound(np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout), sr)


def f0_track(snd, lo=70, hi=500):
    p = snd.to_pitch_ac(time_step=0.01, pitch_floor=lo, pitch_ceiling=hi)
    t, f = p.xs(), p.selected_array["frequency"]
    return t, f


def stats(snd):
    t, f = f0_track(snd)
    v = f[f > 0]
    st = 12 * np.log2(v) if len(v) else np.array([0.0])
    rms = np.sqrt(np.mean(snd.values ** 2)) + 1e-9
    return {"med": float(np.median(st)), "range": float(np.percentile(st, 90) - np.percentile(st, 10)) if len(v) > 5
            else 0.0, "db": float(20 * np.log10(rms)), "voiced": len(v)}


def resynth(snd, new_f0_fn):
    m = call(snd, "To Manipulation", 0.01, 70, 500)
    old = call(m, "Extract pitch tier")
    n = call(old, "Get number of points")
    pts = [(call(old, "Get time from index", i), call(old, "Get value at index", i)) for i in range(1, n + 1)]
    new = call("Create PitchTier", "new", snd.xmin, snd.xmax)
    for t, hz in pts:
        call(new, "Add point", t, float(new_f0_fn(t, hz)))
    call([m, new], "Replace pitch tier")
    return call(m, "Get resynthesis (overlap-add)")


def save(snd, path, gain_db=0.0):
    x = snd.values[0] * 10 ** (gain_db / 20)
    x = x / max(1.0, np.abs(x).max() / 0.95)
    voice_tools.Sound(x, snd.sampling_frequency).save(str(path), "WAV")


async def edge(text, voice, path):
    import edge_tts
    await edge_tts.Communicate(text, voice).save(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocals")
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--male", default="spk1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    units = {u["id"]: u for u in json.load(open(a.script))}
    ids = [int(i) for i in a.ids.split(",")]
    # each actor's own average over all their lines in the script: "this line is +4 st above his normal"
    actor = {}
    for u in units.values():
        if u.get("voice_key") and u["end"] - u["start"] > 0.8:
            actor.setdefault(u["voice_key"], []).append(stats(load(a.vocals, u["start"] + a.offset,
                                                                   u["end"] - u["start"])))
    base = {k: {s: float(np.median([x[s] for x in v if x["voiced"] > 5] or [0])) for s in ("med", "range", "db")}
            for k, v in actor.items()}
    report = []
    for i in ids:
        u = units[i]
        key = u["voice_key"]
        g = "m" if key.endswith(a.male) else "f"
        orig = load(a.vocals, u["start"] + a.offset, u["end"] - u["start"])
        save(orig, out / f"{i:03d}-0-oryginal.wav")
        mp3 = out / f"{i:03d}-edge.mp3"
        if not mp3.exists():
            asyncio.run(edge(u["say"], VOICE[g], mp3))
        tts = load(mp3)
        so, stt = stats(orig), stats(tts)
        b = base[key]
        d_level = np.clip(so["med"] - b["med"], -6, 8)            # semitones above the actor's normal
        k_range = np.clip((so["range"] or b["range"]) / max(stt["range"], 1.0), 0.5, 2.5)
        d_db = np.clip(so["db"] - b["db"], -10, 8)
        save(tts, out / f"{i:03d}-1-edge.wav")

        def energy(t, hz):
            st = 12 * np.log2(hz)
            return 2 ** ((stt["med"] + (st - stt["med"]) * k_range + d_level) / 12)
        save(resynth(tts, energy), out / f"{i:03d}-2-energia.wav", d_db)

        to, fo = f0_track(orig)
        vo = fo > 0
        if vo.sum() > 5:
            # actor's contour in semitones relative to his line median, stretched over the Polish line's duration
            rel_o = 12 * np.log2(fo[vo]) - so["med"]
            pos_o = (to[vo] - to[vo][0]) / max(to[vo][-1] - to[vo][0], 1e-3)
            tt, ft = f0_track(tts)
            vt = ft > 0
            t0, t1 = (tt[vt][0], tt[vt][-1]) if vt.sum() > 1 else (tts.xmin, tts.xmax)
            rel_s = np.convolve(rel_o, np.ones(5) / 5, mode="same")

            def contour(t, hz):
                p = np.clip((t - t0) / max(t1 - t0, 1e-3), 0, 1)
                return 2 ** ((stt["med"] + d_level + float(np.interp(p, pos_o, rel_s))) / 12)
            save(resynth(tts, contour), out / f"{i:03d}-3-krzywa.wav", d_db)
        report.append({"id": i, "say": u["say"], "level_st": round(float(d_level), 1),
                       "range_x": round(float(k_range), 2), "gain_db": round(float(d_db), 1)})
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
