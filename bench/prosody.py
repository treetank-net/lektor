"""Prosody features and an "does it follow the actor" score.

  python prosody.py cues VOCALS.wav EN_PL_DIR OUTDIR [--max-s 300] [--n 24] [--offset S]
      VOCALS.wav = separated vocals (Demucs) of the clip from 0 s; EN_PL_DIR has en.srt + pl.srt (same cues).
      Cuts each usable cue (1.5-12 s, inside --max-s) to OUTDIR/refs/cue-NNNN.wav, measures it, picks the
      longest clean cue as the fixed film reference, writes OUTDIR/cues.json for bench_perline.py.
  python prosody.py score CUES.json DIR [DIR...]
      For each DIR (one variant: <id>.wav per cue), Pearson correlation across cues between the original line's
      features and the Polish line's: loudness (RMS dB), median pitch (semitones), pitch range (semitones).
      1 = the Polish line rises and falls with the actor; 0 = unrelated (a monotone narrator); higher is better.

Features: RMS dB over voiced-ish frames; pitch by normalised autocorrelation on 40 ms frames (70-400 Hz),
frames with periodicity > 0.6 count as voiced. Crude, but the same measure is applied to both sides.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 16000


def load(path, start=None, dur=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def features(x):
    n, hop = int(0.04 * SR), int(0.01 * SR)
    if len(x) < n * 3:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    loud = rms > rms.max() * 0.1
    f0 = []
    lo, hi = SR // 400, SR // 70
    for fr, ok in zip(frames, loud):
        if not ok:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.6:
            f0.append(SR / k)
    st = 12 * np.log2(np.array(f0) / 100.0) if len(f0) >= 5 else None
    return {"loud_db": float(20 * np.log10(rms[loud].mean())),
            "f0_med_st": None if st is None else float(np.median(st)),
            "f0_range_st": None if st is None else float(np.percentile(st, 90) - np.percentile(st, 10))}


def parse_srt(path):
    out = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8").strip()):
        lines = block.split("\n")
        if len(lines) < 3:
            continue
        a, b = lines[1].split(" --> ")
        ts = lambda s: sum(float(p) * m for p, m in zip(s.replace(",", ".").split(":"), (3600, 60, 1)))
        out.append({"start": ts(a), "end": ts(b), "text": " ".join(lines[2:])})
    return out


def cues_cmd(vocals, subdir, outdir, max_s=300.0, n=24, offset=0.0):
    """offset = film time at which VOCALS.wav starts; cues outside [offset, max_s] are skipped."""
    en, pl = parse_srt(Path(subdir) / "en.srt"), parse_srt(Path(subdir) / "pl.srt")
    refs = Path(outdir) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (e, p) in enumerate(zip(en, pl)):
        d = e["end"] - e["start"]
        if not (1.5 <= d <= 12 and offset <= e["start"] - 0.1 and e["end"] <= max_s):
            continue
        x = load(vocals, e["start"] - offset - 0.1, d + 0.2)
        f = features(x)
        if not f or f["f0_med_st"] is None:
            continue
        ref = refs / f"cue-{i:04d}.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{e['start'] - offset - 0.1:.3f}",
                        "-t", f"{d + 0.2:.3f}", "-i", str(vocals), "-ac", "1", "-ar", "24000", str(ref)], check=True)
        rows.append({"id": i, "en": e["text"], "pl": p["text"], "start": e["start"], "dur": round(d, 2),
                     "ref": str(ref), **f})
    if not rows:
        raise SystemExit("no usable cues")
    loud = np.array([r["loud_db"] for r in rows])
    pitch = np.array([r["f0_med_st"] for r in rows])
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
    for r, a in zip(rows, np.tanh((z(loud) + z(pitch)) / 2)):
        r["arousal"] = round(float(a), 3)
    film_ref = max(rows, key=lambda r: r["dur"])["ref"]
    rows = sorted(rows, key=lambda r: abs(r["arousal"]), reverse=True)[:n]  # keep the most varied lines
    rows.sort(key=lambda r: r["id"])
    for r in rows:
        r["actor_ref"] = film_ref
    json.dump(rows, open(Path(outdir) / "cues.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"cues": len(rows), "film_ref": film_ref}))


def score_cmd(cues_json, dirs):
    cues = json.load(open(cues_json))
    out = {}
    for d in dirs:
        pairs = {"loud_db": [], "f0_med_st": [], "f0_range_st": []}
        for c in cues:
            w = Path(d) / f"{c['id']:04d}.wav"
            if not w.exists():
                continue
            f = features(load(w))
            for k in pairs:
                if f and f[k] is not None and c.get(k) is not None:
                    pairs[k].append((c[k], f[k]))
        out[Path(d).name] = {k: (round(float(np.corrcoef(np.array(v).T)[0, 1]), 3) if len(v) >= 5 else None)
                             for k, v in pairs.items()} | {"n": len(pairs["loud_db"])}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "cues":
        a = sys.argv
        opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
        cues_cmd(a[2], a[3], a[4], opt("--max-s", 300.0), int(opt("--n", 24)), opt("--offset", 0.0))
    else:
        score_cmd(sys.argv[2], sys.argv[3:])
