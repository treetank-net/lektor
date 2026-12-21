#!/usr/bin/env python3
"""Speaker codec for lektor: who says each subtitle cue, plus a reference clip per speaker for voice cloning.

  python diarize.py VOCALS.wav SUBS.srt OUTDIR [--offset S] [--start S --end S] [--threshold 0.45] [--min-ref 10] [--min-seconds 8]
          [--max-speakers N]

VOCALS.wav: separated vocals (Demucs) starting at film time --offset. Cues are taken from SUBS (same parsing and
ids as lektor.py). Each cue of >= 0.8 s gets a speaker embedding (SpeechBrain ECAPA, VoxCeleb; cosine); cues are
clustered bottom-up (average linkage) until the closest clusters are less similar than --threshold; shorter or
unclear cues join the nearest cluster. Per speaker, the longest clean cues are joined (0.25 s gaps) into
OUTDIR/voices/<spk>.wav (>= --min-ref seconds when there is enough speech).

Writes OUTDIR/speakers.json: {"cues": {"<id>": "spk1"}, "speakers": {"spk1": {"cues", "seconds", "f0", "ref"}}}.
Needs torch + speechbrain + numpy (run with the venv that has them); lektor itself stays stdlib.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lektor import parse_subs  # noqa: E402

SR = 16000


def load(path, start, dur, sr=SR):
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0, start):.3f}", "-t", f"{dur:.3f}",
                          "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32).copy()


def median_f0(x):
    n, hop = int(0.04 * SR), int(0.01 * SR)
    if len(x) < 3 * n:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    f0, lo, hi = [], SR // 400, SR // 70
    for fr in frames[rms > rms.max() * 0.15]:
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.6:
            f0.append(SR / k)
    return float(np.median(f0)) if len(f0) >= 8 else None


def cluster(emb, threshold):
    """Average-linkage agglomerative clustering on cosine similarity. Returns a label per row."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = e @ e.T
    groups = [[i] for i in range(len(e))]
    while len(groups) > 1:
        best, pair = -2.0, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                s = sim[np.ix_(groups[a], groups[b])].mean()
                if s > best:
                    best, pair = s, (a, b)
        if best < threshold:
            break
        a, b = pair
        groups[a] += groups.pop(b)
    labels = np.zeros(len(e), int)
    for g, members in enumerate(sorted(groups, key=len, reverse=True)):
        labels[members] = g
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocals")
    ap.add_argument("subs")
    ap.add_argument("outdir")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--min-ref", type=float, default=10.0)
    ap.add_argument("--min-seconds", type=float, default=8.0,
                    help="clusters with less speech than this are dissolved into the nearest bigger one")
    ap.add_argument("--max-speakers", type=int, default=0, help="keep at most N biggest clusters (0 = no cap)")
    a = ap.parse_args()
    out = Path(a.outdir)
    (out / "voices").mkdir(parents=True, exist_ok=True)

    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(Path.home() / ".cache/lektor-bench/models/ecapa"))
    cues = [c for c in parse_subs(a.subs) if a.start <= c["start"] < a.end and c["start"] >= a.offset]
    rows = []
    for c in cues:
        x = load(a.vocals, c["start"] - a.offset, c["end"] - c["start"])
        if len(x) < 0.3 * SR:
            continue
        with torch.no_grad():
            e = enc.encode_batch(torch.from_numpy(x)[None]).squeeze().numpy()
        rows.append({"id": c["id"], "start": c["start"], "dur": c["end"] - c["start"], "emb": e, "f0": median_f0(x)})
    # SDH speaker labels ("RADIO:", "Ben:") are ground truth: those cues form their own speaker, not clustered
    for c in cues:
        if c.get("label"):
            for r in rows:
                if r["id"] == c["id"]:
                    r["label"] = "lbl-" + re.sub(r"[^a-z0-9]+", "-", c["label"].lower()).strip("-")
    long_rows = [r for r in rows if r["dur"] >= 0.8 and not r.get("label")]
    labels = cluster(np.stack([r["emb"] for r in long_rows]), a.threshold)
    # small clusters are mostly one shouted or noisy line: keep only clusters with enough speech, ranked by seconds
    secs = {k: sum(r["dur"] for r, l in zip(long_rows, labels) if l == k) for k in range(labels.max() + 1)}
    keep = [k for k in sorted(secs, key=secs.get, reverse=True) if secs[k] >= a.min_seconds] or [max(secs, key=secs.get)]
    if a.max_speakers:
        keep = keep[:a.max_speakers]
    cent = np.stack([np.mean([r["emb"] for r, l in zip(long_rows, labels) if l == k], 0) for k in keep])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    print(json.dumps({"clusters": len(secs), "kept": len(keep), "kept_seconds": [round(secs[k], 1) for k in keep]}))
    for r in rows:  # every cue (short ones too) goes to the nearest speaker centroid
        e = r["emb"] / np.linalg.norm(r["emb"])
        r["spk"] = r.get("label") or f"spk{int(np.argmax(cent @ e)) + 1}"
    speakers = {}
    for spk in sorted({r["spk"] for r in rows}):
        mine = sorted([r for r in rows if r["spk"] == spk], key=lambda r: r["dur"], reverse=True)
        pieces, total = [], 0.0
        for r in mine:
            if total >= a.min_ref:
                break
            pieces.append(load(a.vocals, r["start"] - a.offset, r["dur"], 24000))
            total += r["dur"]
        gap = np.zeros(int(0.25 * 24000), np.float32)
        ref = np.concatenate([p for x in pieces for p in (x, gap)]) if pieces else np.zeros(1, np.float32)
        ref = ref / max(1e-6, np.abs(ref).max()) * 0.9
        path = out / "voices" / f"{spk}.wav"
        import wave
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes((ref * 32767).astype("<i2").tobytes())
        f0s = [r["f0"] for r in mine if r["f0"]]
        speakers[spk] = {"cues": len(mine), "seconds": round(sum(r["dur"] for r in mine), 1),
                         "f0": round(float(np.median(f0s))) if f0s else None, "ref": str(path),
                         "ref_seconds": round(total, 1)}
    json.dump({"cues": {str(r["id"]): r["spk"] for r in rows}, "speakers": speakers,
               "threshold": a.threshold, "min_seconds": a.min_seconds}, open(out / "speakers.json", "w"), indent=1)
    print(json.dumps(speakers))


if __name__ == "__main__":
    main()
