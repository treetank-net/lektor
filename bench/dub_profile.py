"""Dub with a fixed voice profile per character (owner, 2026-12-22: "c z puli" best so far; VC moves only timbre,
so pitch level, range and loudness must be set before VC; one profile per actor for the whole film).

Steps (laptop prep, jmpc VC, laptop mix):
  prep  VOCALS SCRIPT TURNS OUT   diarization turns -> speaker per unit; per speaker a ~10 s profile wav from their
                                  cleanest lines + median pitch; per unit Edge TTS (Marek/Zofia by the profile's
                                  pitch) -> PSOLA: pitch level = speaker's median + this line's deviation from it,
                                  pitch range and loudness of the original line -> OUT/src/NNNN.wav, OUT/plan.json
  vc    OUT                       (jmpc, venv/cbx) Chatterbox VC of every src line to its speaker's profile wav
  mix   OUT BACKGROUND DEST       time-fit (atempo <= 1.3) and place every line, mix over the Demucs background

VOCALS = Demucs vocal stem of the clip; SCRIPT = lektor work/script.json (start/end relative to VOCALS);
TURNS = sherpa_diarize.py --json output (seconds; pass --turn-offset if they were written with --offset).
"""
import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VOICE = {"m": "pl-PL-MarekNeural", "f": "pl-PL-ZofiaNeural"}
FEMALE_HZ = 180       # profile median above this -> female Edge voice
PROFILE_S = 10.0      # Chatterbox VC uses the first 10 s of the target (DEC_COND_LEN)
MAX_SHIFT = 7.0       # semitones, PSOLA artefacts grow beyond this


def prep(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prosody_transfer import load, stats, resynth, save, edge
    out = Path(a.out)
    (out / "src").mkdir(parents=True, exist_ok=True)
    (out / "profiles").mkdir(exist_ok=True)
    units = [u for u in json.load(open(a.script)) if not u.get("drop") and u.get("say")]
    turns = [(s - a.turn_offset, e - a.turn_offset, k) for s, e, k in json.load(open(a.turns))]
    for u in units:
        ov = {}
        for s, e, k in turns:
            o = min(e, u["end"]) - max(s, u["start"])
            if o > 0:
                ov[k] = ov.get(k, 0) + o
        u["spk"] = max(ov, key=ov.get) if ov else "?"
        u["purity"] = round(max(ov.values()) / (u["end"] - u["start"]), 2) if ov else 0.0
    # profile: the speaker's longest clean lines (one speaker covers >= 80 % of the cue), up to 10 s of speech
    prof = {}
    for spk in sorted({u["spk"] for u in units} - {"?"}):
        # VC lands between the source's pitch and the profile's (measured 2026-12-22: Barbra source 248 Hz, longest-
        # lines profile 213 Hz -> result 206 Hz), so the profile must sit at the speaker's typical pitch: lines
        # within 2 semitones of the speaker's median, longest first
        mine = [u for u in units if u["spk"] == spk and u["purity"] >= 0.8]
        snds = {u["id"]: load(a.vocals, u["start"], u["end"] - u["start"]) for u in mine}
        sts = {i: stats(x) for i, x in snds.items()}
        voiced = [s["med"] for s in sts.values() if s["voiced"] > 10]
        center = float(np.median(voiced)) if voiced else 0.0
        mine.sort(key=lambda u: (abs(sts[u["id"]]["med"] - center) > 2, u["start"] - u["end"]))
        parts, total, st = [], 0.0, []
        for u in mine:
            snd, s = snds[u["id"]], sts[u["id"]]
            if s["voiced"] < 20:
                continue
            st.append(s)
            parts.append(snd.values[0])
            total += snd.xmax - snd.xmin
            if total >= PROFILE_S:
                break
        if not parts:
            continue
        gap = np.zeros(int(0.15 * 24000))
        x = np.concatenate([np.concatenate([p, gap]) for p in parts])
        import parselmouth
        save(parselmouth.Sound(x, 24000), out / "profiles" / f"{spk}.wav")
        # pitch level and range over all the speaker's lines, not just the profile ones (the longest lines are often
        # the calm ones: Johnny 166 Hz there vs 141 Hz over all 35 lines)
        allst = [s for s in (stats(load(a.vocals, u["start"], u["end"] - u["start"])) for u in units
                             if u["spk"] == spk) if s["voiced"] > 10] or st
        st = allst
        med = float(np.median([s["med"] for s in st]))
        prof[spk] = {"med_st": med, "hz": round(2 ** (med / 12), 1),
                     "range": float(np.median([s["range"] for s in st])),
                     "db": float(np.median([s["db"] for s in st])), "lines": len(parts), "s": round(total, 1)}
    print(json.dumps(prof, indent=1))
    for u in units:  # no diarization turn (shouts, overlaps): the speaker whose profile pitch is nearest
        if u["spk"] == "?":
            s = stats(load(a.vocals, u["start"], u["end"] - u["start"]))
            if s["voiced"] > 5:
                u["spk"] = min(prof, key=lambda k: abs(prof[k]["med_st"] - s["med"]))
    plan = []
    for u in units:
        i, spk = u["id"], u["spk"]
        if spk not in prof:
            continue
        p = prof[spk]
        g = "f" if p["hz"] > FEMALE_HZ else "m"
        mp3 = out / "src" / f"{i:04d}-edge.mp3"
        if not mp3.exists():
            asyncio.run(edge(u["say"], VOICE[g], mp3))
        tts = load(mp3)
        orig = load(a.vocals, u["start"], u["end"] - u["start"])
        so, stt = stats(orig), stats(tts)
        dev = float(np.clip(so["med"] - p["med_st"], -4, 6)) if so["voiced"] > 5 else 0.0
        target = p["med_st"] + dev
        shift = float(np.clip(target - stt["med"], -MAX_SHIFT, MAX_SHIFT))
        k_range = float(np.clip((so["range"] or p["range"]) / max(stt["range"], 1.0), 0.6, 2.0))
        gain = float(np.clip(so["db"] - p["db"], -10, 8))

        def f0(t, hz, m=stt["med"], k=k_range, sh=shift):
            s = 12 * np.log2(hz)
            return 2 ** ((m + (s - m) * k + sh) / 12)
        save(resynth(tts, f0), out / "src" / f"{i:04d}.wav", gain)
        plan.append({"id": i, "spk": spk, "purity": u["purity"], "voice": VOICE[g], "text": u["text"], "say": u["say"],
                     "start": u["start"], "end": u["end"], "placed": u.get("placed", u["start"]),
                     "shift_st": round(shift, 1), "dev_st": round(dev, 1), "range_x": round(k_range, 2),
                     "gain_db": round(gain, 1)})
    (out / "plan.json").write_text(json.dumps({"profiles": prof, "lines": plan}, ensure_ascii=False, indent=1))
    print(len(plan), "lines")


def vc(a):
    import perth
    if perth.PerthImplicitWatermarker is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
    import torch
    import torchaudio
    from chatterbox.vc import ChatterboxVC
    out = Path(a.out)
    (out / "vc").mkdir(exist_ok=True)
    plan = json.load(open(out / "plan.json"))
    m = ChatterboxVC.from_pretrained("cuda" if torch.cuda.is_available() else "cpu")
    cur, t0 = None, time.perf_counter()
    for ln in sorted(plan["lines"], key=lambda x: x["spk"]):
        if ln["spk"] != cur:
            m.set_target_voice(str(out / "profiles" / f"{ln['spk']}.wav"))
            cur = ln["spk"]
        dst = out / "vc" / f"{ln['id']:04d}.wav"
        if dst.exists():
            continue
        with torch.inference_mode():
            wav = m.generate(str(out / "src" / f"{ln['id']:04d}.wav"))
        torchaudio.save(str(dst), wav.cpu(), m.sr)
    print(json.dumps({"lines": len(plan["lines"]), "s": round(time.perf_counter() - t0, 1)}))


def dur(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(path)], capture_output=True, text=True, check=True).stdout)


def mix(a):
    out = Path(a.out)
    plan = json.load(open(out / "plan.json"))
    lines = sorted(plan["lines"], key=lambda x: x["placed"])
    fit = out / "fit"
    fit.mkdir(exist_ok=True)
    inputs, chains, n = [], [], 0
    for k, ln in enumerate(lines):
        src = out / a.layer / f"{ln['id']:04d}.wav"
        if not src.exists():
            continue
        d = dur(src)
        nxt = lines[k + 1]["placed"] if k + 1 < len(lines) else ln["placed"] + 10
        room = max(nxt - ln["placed"] - 0.1, 0.5)
        tempo = min(max(d / room, 1.0), 1.3)
        ln["tempo"] = round(tempo, 2)
        inputs += ["-i", str(src)]
        chains.append(f"[{n + 1}:a]aresample=48000,atempo={tempo:.3f},adelay={int(ln['placed'] * 1000)}:all=1[l{n}]")
        n += 1
    graph = ";".join(chains) + ";" + "".join(f"[l{j}]" for j in range(n)) + \
        f"amix=inputs={n}:normalize=0,volume=1.6,pan=stereo|c0=c0|c1=c0[v];" \
        "[0:a]aresample=48000,pan=stereo|c0=c0|c1=c1[bg];[bg][v]amix=inputs=2:normalize=0[o]"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", a.background] + inputs +
                   ["-filter_complex", graph, "-map", "[o]", "-c:a", "aac", "-b:a", "160k", a.dest], check=True)
    (out / f"mix-{a.layer}.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1))
    print(a.dest, n, "lines, sped", sum(1 for x in lines if x.get("tempo", 1) > 1.0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("vocals"), p.add_argument("script"), p.add_argument("turns"), p.add_argument("out")
    p.add_argument("--turn-offset", type=float, default=0.0)
    p = sub.add_parser("vc")
    p.add_argument("out")
    p = sub.add_parser("mix")
    p.add_argument("out"), p.add_argument("background"), p.add_argument("dest")
    p.add_argument("--layer", default="vc", help="vc (after timbre transfer) or src (Polish TTS before VC)")
    a = ap.parse_args()
    {"prep": prep, "vc": vc, "mix": mix}[a.cmd](a)


if __name__ == "__main__":
    main()
