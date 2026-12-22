"""Idea 3 (owner, 2026-12-22: "we must carry the acting over"): several references per character instead of one, all
from that character's own lines, binned by arousal (pitch above their normal + loudness): calm / raised / shouting.
Each line is converted with the bin nearest its own arousal, so the timbre stays the character's while the
reference carries the tension (the tremor in "Dobra?" the single profile lost).

Usage: profile_bank.py VOCALS PLAN.json SRC_DIR VARIANT OUT_DIR
Writes OUT_DIR/lines.json, OUT_DIR/bank/<spk>-<bin>.wav, and per line OUT_DIR/NNNN-pool.wav (the chosen bin) and
OUT_DIR/NNNN-VARIANT.wav (copied from SRC_DIR), the layout vc_sources.py reads.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

vocals, plan_p, src, variant, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
SR, TARGET_S = 24000, 10.0
plan = json.load(open(plan_p))["lines"]
ids = [r["id"] for r in json.load(open(src / "lines.json"))]
(out / "bank").mkdir(parents=True, exist_ok=True)


def load(s, d):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(s), "-t", str(d), "-i", vocals, "-ac", "1", "-ar",
                          str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def arousal(ln):
    return ln["dev_st"] + ln["gain_db"] / 3


bins, report = {}, {}
for spk in sorted({ln["spk"] for ln in plan}):
    mine = sorted((ln for ln in plan if ln["spk"] == spk and ln["purity"] >= 0.7 and ln["end"] - ln["start"] > 0.8),
                  key=arousal)
    if len(mine) < 3:
        continue
    thirds = np.array_split(np.arange(len(mine)), 3)
    for b, idx in zip(("calm", "raised", "shout"), thirds):
        group = [mine[k] for k in idx]
        centre = float(np.median([arousal(ln) for ln in group]))
        # longest lines of the bin first, up to 10 s
        parts, total = [], 0.0
        for ln in sorted(group, key=lambda ln: ln["start"] - ln["end"]):
            parts += [load(ln["start"], ln["end"] - ln["start"]), np.zeros(int(0.15 * SR), np.float32)]
            total += ln["end"] - ln["start"]
            if total >= TARGET_S:
                break
        p = out / "bank" / f"{spk}-{b}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", str(p)],
                       input=np.concatenate(parts).tobytes(), check=True)
        bins.setdefault(spk, []).append((centre, p))
        report[f"{spk}-{b}"] = {"arousal": round(centre, 1), "lines": len(group), "s": round(total, 1)}

by_id = {ln["id"]: ln for ln in plan}
chosen = {}
for i in ids:
    ln = by_id[i]
    centre, p = min(bins[ln["spk"]], key=lambda cb: abs(cb[0] - arousal(ln)))
    # OWN_REF=59,...:OWN_DIR (owner, 21:09: "Idzie. Uciekam stąd." is a half-whisper in the original, ours has no
    # breath): these lines take their own cleaned actor clip as the reference, twice (the breath is in the timbre
    # the voice swap copies; the bins average it away)
    own_ids, _, own_dir = os.environ.get("OWN_REF", "").partition(":")
    if str(i) in own_ids.split(",") and (Path(own_dir) / f"{i:04d}-0-oryginal.wav").exists():
        x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(Path(own_dir) / f"{i:04d}-0-oryginal.wav"), "-ac", "1",
                            "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(x, np.float32)
        p = out / "bank" / f"own-{i:04d}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", str(p)],
                       input=np.concatenate([x, np.zeros(int(0.15 * SR), np.float32), x]).tobytes(), check=True)
    shutil.copy(p, out / f"{i:04d}-pool.wav")
    # 0.3 s of silence after the line: at the very end of its input the voice swap kept the last vowel loud (6, 20,
    # 38 ended above -25 dB of their loudest; owner 21:57: "the final o is cut a little")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src / f"{i:04d}-{variant}.wav"), "-af", "apad=pad_dur=0.3",
                    str(out / f"{i:04d}-{variant}.wav")], check=True)
    chosen[i] = p.stem
json.dump([{"id": i} for i in ids], open(out / "lines.json", "w"))
print(json.dumps({"bins": report, "chosen": chosen}, indent=1))
