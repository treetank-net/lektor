"""The melody of a clip told syllable by syllable, for a reader who cannot hear it (an LLM, the agent), and a fuzzy mark for choosing between takes (the owner, 2026-12-30 01:16: whoever gets the run of the melody must notice a last syllable that does not fall; it must be in the report that comes with the clips).
report(file, text, end) -> dict: lines (start > middle > end of every SOUNDING syllable, st against the clip's middle, loudness), marks 0..1 with the reason, total = the weakest mark (one bad place spoils a clip). end = "down" (statement, command) or "up" (a yes/no question).
Usage: (venv/od) x BENCH TEXT FILE... -> prints; the best total first
The called name is only shown, not counted: the same rise in "Hanka" was praised as announcing in one clip and heard as a question in another.
An average over a syllable hid a rise inside it once (listen/rozkaz): so the inside is always shown. Borders of the marks were set on twelve clips of ONE sentence until the order agreed with the owner (praised 1.0; no fall heard .13-.58; worst 0; the actress .59, she turns up a little at the very end): not yet a test. Other lines must come next."""
import sys
from pathlib import Path
A = sys.argv[3:]; sys.argv = [*sys.argv[:3], "none"]
import numpy as np, voice_tools, soundfile as sf, torch
from scipy.signal import resample_poly
from auto_stress import Sound, nucleus, words_of
from command import reach, track
from detect import describe
from repair_film import R, level
soft = lambda v, bad, good: float(np.clip((v - bad) / (good - bad), 0, 1))


def report(f, text, end="down"):
    x, sr = sf.read(f); x = level(resample_poly(x if x.ndim == 1 else x.mean(1), R, sr)); M = voice_tools.Sound(x, float(R)); describe(M, text); W = words_of(text); S = Sound(M, "X", W); t, h = track(x); mid = np.median(h[h > 0]); I = M.to_intensity(minimum_pitch=100, time_step=.005); top = I.values.max(); L, H = [], []
    lo = np.interp(t, I.xs(), I.values[0]); far = reach(S, t, h); starts = [a for a, _ in far]
    for q, (r, (a, b)) in enumerate(zip(S.syl, far)):
        stop = min(starts[q + 1] - .02 if q + 1 < len(far) else t[-1], b + .15); k = (t >= a) & (t <= stop) & (h > 0); k &= lo > (lo[k].max() if k.any() else 0) - 13; b = max(b, t[k][-1]) if k.any() else b  # to the very end of the voice, over short breaks, but only what is loud enough to be heard
        z = 12 * np.log2(h[k] / mid); i = (I.xs() >= a) & (I.xs() <= b); db = float(I.values[0][i].max() - top) if i.any() else -99.; n = max(len(z) // 4, 1); p = [float(np.median(q)) for q in (z[:n], z[len(z) // 2 - n // 2: len(z) // 2 + n // 2 + 1], z[-n:])] if len(z) > 3 else None
        H.append((r[0], r[2], r[3] == nucleus(W[r[0]])[0], p, db, float(z[-n:].max() - np.percentile(z, 10)) if p else 0.)); go = "no tone" if not p else f"down, then UP by {H[-1][5]:.0f}" if p[2] - p[0] <= 1 and H[-1][5] > 3 else "falls" if p[2] - p[0] < -1 else "RISES" if p[2] - p[0] > 1 else "level"; L.append(f"{W[r[0]]}:{r[2].upper() if H[-1][2] else r[2]} " + (" > ".join(f"{v:+.0f}" for v in p) if p else "?") + f" {go}, {db:.0f} dB")
    marks = {}; V = [q for q in H if q[3]]; z = H[-1]
    if z[3]:
        s = z[5]; marks["the last syllable " + ("falls" if end == "down" else "rises")] = (soft(-s, -5, -2) if end == "down" else soft(s, 0, 3), f"{z[1]} {z[3][0]:+.0f} > {z[3][2]:+.0f}, up again by {s:.0f}")
        if end == "down": low = min((min(q[3]) for q in V[:-1]), default=z[3][2]); marks["the end is the lowest place"] = (soft(low - z[3][2], -4, 0), f"end {z[3][2]:+.0f}, lowest before it {low:+.0f}")
    q = [v for v in V if v[0] == len(W) - 1 and v[2]]
    q = q and [v for v in V if v[0] == len(W) - 1 and v is not z]  # a last word of one syllable has nothing before its end
    if q and z[3] and end == "down":
        d = max(max(v[3]) for v in q) - z[3][2]; marks["the last word comes down from its stress"] = (soft(d, 0, 5), f"by {d:.0f} st"); k = "the last syllable falls"; v, s = marks[k]
        marks[k] = (max(v, soft(d, 8, 12)), s + f", {d:.0f} st under the stress")  # a small turn up far below the stress still sounds closed (take 0-52, praised)
    c = text.split(",")[0]; n = len(words_of(c)) - 1
    if "," in text and n < 2:  # a name called at the start: rising through its last syllable it asks
        v = [k for k in V if k[0] == n][-1:]
        if v: d = v[0][3][2] - v[0][3][0]; marks["the called name does not ask"] = (soft(-d, -9, -5), f"{v[0][1]} {v[0][3][0]:+.0f} > {v[0][3][2]:+.0f}")
    return dict(file=str(f), lines=L, marks={k: (round(v, 2), s) for k, (v, s) in marks.items()}, total=round(min([v for k, (v, _) in marks.items() if "name" not in k], default=0), 2))


if __name__ == "__main__":
    torch.set_num_threads(1); o = sorted((report(f, A[0]) for f in A[1:]), key=lambda d: -d["total"])
    for d in o: print("##", "/".join(Path(d["file"]).parts[-2:]), "total", d["total"], "|", "; ".join(f"{k}: {v} ({s})" for k, (v, s) in d["marks"].items())); print("  ", " | ".join(d["lines"]))
