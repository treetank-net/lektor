"""The owner's cues for anger (a word rushed, words run together, a consonant hit hard, the melody, a trembling pitch) measured on the same sentence said in anger and neutrally by the same person (nEMO, only to check the meter). Usage: x BENCH
Per word: speed = how much shorter than in the neutral version, beyond the change of the whole sentence, %; height = st from the clip's median, anger (neutral); burst = steepest rise of loudness in the word, dB per 10 ms; shake = pitch swing of 4 to 9 per second left after smoothing, st."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, parselmouth
N = Path(sys.argv[2]).expanduser() / "corpora/nEMO"; SIX = [json.loads(l)["file"] for l in open(N.parent.parent / "learn/heard-nemo.jsonl")]
M = {r["file_id"]: r for r in map(json.loads, open(N / "meta.jsonl"))}; R = {r["file_id"]: {**M[r["file_id"]], **r} for r in map(json.loads, open(N / "fa.jsonl")) if r["file_id"] in M}


def clip(f):
    r = R[f]; s = parselmouth.Sound(str(N / "wav" / (f + ".wav"))).convert_to_mono().resample(16000); x = s.values[0]; p = s.to_pitch_ac(.01, 65, pitch_ceiling=600); hz = p.selected_array["frequency"]; tp = p.xs(); v = hz > 0
    if v.sum() < 30 or not all(r["spans"]): return None
    p = s.to_pitch_ac(.01, max(60, np.percentile(hz[v], 5) * .75), pitch_ceiling=min(650, 2.2 * np.percentile(hz[v], 75))); hz = p.selected_array["frequency"]; tp = p.xs(); v = hz > 0; st = np.full(len(hz), np.nan); st[v] = 12 * np.log2(hz[v]); st -= np.nanmedian(st)
    e = 10 * np.log10(np.convolve(x ** 2, np.ones(80) / 80, "same")[::80] + 1e-9); e -= np.percentile(e, 95); on = [sp[0][0] * r["fr"] for sp in r["spans"]]; end = r["spans"][-1][-1][1] * r["fr"] + .04; W = []
    for i, (w, a) in enumerate(zip(r["words"], on)):
        b = on[i + 1] if i + 1 < len(on) else end; k = (tp >= a) & (tp < b); h = st[k]; g = e[int(a * 200):int(b * 200)]; sh = np.nan; q = np.flatnonzero(~np.isnan(h))
        if len(q) > 15:
            y = np.interp(np.arange(q[0], q[-1] + 1), q, h[q]); t = np.arange(len(y)); y = y - np.polyval(np.polyfit(t, y, 3), t); F = np.abs(np.fft.rfft(y * np.hanning(len(y)), 512)) / (len(y) / 4); fr = np.fft.rfftfreq(512, .01); sh = F[(fr >= 4) & (fr <= 9)].max()
        d = np.maximum(g[2:], -45) - np.maximum(g[:-2], -45) if len(g) > 4 else np.array([np.nan]); W.append((w, b - a, np.nanmedian(h) if len(q) > 3 else np.nan, np.max(d), sh, np.ptp(np.nanpercentile(h, [5, 95])) if len(q) > 5 else np.nan))
    q = np.linspace(on[0], end, 21); c = np.array([np.nanmedian(st[(tp >= a) & (tp < b)]) if (~np.isnan(st[(tp >= a) & (tp < b)])).sum() > 1 else np.nan for a, b in zip(q, q[1:])]); return dict(f=f, W=W, c=c, T=end - on[0])


def pair(f):
    try:
        r = R[f]; n = next(k for k, q in R.items() if q["speaker_id"] == r["speaker_id"] and q["emotion"] == "neutral" and q["normalized_text"] == r["normalized_text"]); a, b = clip(f), clip(n); return (a, b) if a and b and len(a["W"]) == len(b["W"]) else None
    except StopIteration: return None


if __name__ == "__main__":
    import warnings; warnings.simplefilter("ignore")
    for f in SIX:
        a, b = pair(f); print(f"\n{f}  length {a['T']:.2f} s (neutral {b['T']:.2f})")
        for x, y in zip(a["W"], b["W"]): print(f"   {x[0]:15s} speed {100 * (1 - x[1] / y[1] * b['T'] / a['T']):+4.0f} %  height {x[2]:+5.1f} ({y[2]:+5.1f})  range {x[5]:4.1f} ({y[5]:4.1f})  burst {x[3]:4.1f} ({y[3]:4.1f})  shake {x[4]:.2f} ({y[4]:.2f})")
    for emo in ("anger", "sadness", "happiness"):
        with Pool(8, initializer=warnings.simplefilter, initargs=("ignore",)) as p: Q = [q for q in p.map(pair, [k for k, r in R.items() if r["emotion"] == emo], 8) if q]
        S = {}
        for a, b in Q:
            s = a["f"][:3]; d = lambda i, g: g([x[i] for x in a["W"]]) - g([x[i] for x in b["W"]]); un = lambda c: np.nanstd(np.log([x[1] / y[1] for x, y in zip(a["W"], b["W"])]))
            S.setdefault(s, []).append([a["T"] / b["T"] - 1, d(3, np.nanmedian), d(4, np.nanmedian), d(5, np.nanmedian), d(2, lambda v: np.ptp(np.array(v)[~np.isnan(v)])), a["W"][0][1] / b["W"][0][1] * b["T"] / a["T"] - 1, a["W"][-1][1] / b["W"][-1][1] * b["T"] / a["T"] - 1, np.nanmean(a["c"][16:]) - np.nanmean(a["c"][:4]) - np.nanmean(b["c"][16:]) + np.nanmean(b["c"][:4])])
        m = np.array([np.nanmean(v, 0) for v in S.values()]); print(f"\n{emo}: {len(Q)} pairs, mean over speakers (speakers going the same way of {len(m)})")
        for i, n in enumerate(["whole length", "burst dB", "shake st", "range inside words st", "height spread between words st", "first word length vs rest", "last word length vs rest", "end minus start st"]): print(f"   {n:32s}{m[:, i].mean():+6.2f} ({(np.sign(m[:, i]) == np.sign(m[:, i].mean())).sum()})")
