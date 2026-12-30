"""HOW a voice speaks, beside its melody: whisper, breath, roughness, effort, loudness, tempo. The same measures for the actor and for our takes, so that they can be compared (the owner, 2026-12-30 13:43: a tone can change inside a monologue; it must reach the script and the choice of a clip).
Usage (venv/od, from bench/): voice_style.py actor BENCH -> learn/actor/style.json {line: {"parts": [{from, to, words, z..}], "turns": [..]}} | takes BENCH -> $DIRECT/style.json {take file: z}
Raw measures: voiced = share of loud frames with a voice (low = whisper), hnr = harmonics against noise, dB (low = breathy or hoarse), tilt = 1-5 kHz against under 1 kHz, dB (high = effort, shout; low = soft), jitter = unevenness of the periods, % (high = rough), loud dB, height st, open = first harmonic over the second, dB (high = open, breathing throat, but rises with height too), hiss = 2.5-7 kHz against the whole while voiced, dB (high = air), peak = cepstral peak (low = unclear tone); breath = mean z of open, hiss and -peak.
breath was added after the owner heard line 59, first scene ("I'm getting out of here!", said on the breath out), which hnr had missed: it has the highest open of 50 phrases of that speaker and the 2nd highest hiss. One example, so a hint and not a proof.
Given as z: against the same speaker's other pieces, in spreads (0 = usual, +1 = one spread more). Not checked by ear; a separated film track is noisy, so hnr and jitter of the actor are weak evidence where music plays."""
import json, os, sys
from pathlib import Path
import numpy as np
NAMES = ("voiced", "hnr", "tilt", "jitter", "loud", "height", "open", "hiss", "peak", "breath"); SR = 16000


def measure(x, r):  # one piece of speech -> the raw numbers, nan where nothing can be said
    import parselmouth; from parselmouth.praat import call; from scipy.signal import butter, sosfiltfilt; x = np.asarray(x, float)
    if len(x) < .15 * r or np.abs(x).max() < 1e-4: return [np.nan] * 9
    s = parselmouth.Sound(np.asarray(x, float), float(r)); p = s.to_pitch_ac(time_step=.01, pitch_floor=65., pitch_ceiling=500.); h = p.selected_array["frequency"]; t = p.xs(); w = int(.01 * r); e = np.array([10 * np.log10(np.mean(x[max(int(q * r) - w, 0):int(q * r) + w] ** 2) + 1e-12) for q in t]); on = e > e.max() - 25; v = on & (h > 0)
    H = s.to_harmonicity_ac(time_step=.01, minimum_pitch=65.); hv = np.interp(t, H.xs(), H.values[0]); f = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; q = np.fft.rfftfreq(len(x), 1 / r); hnr = float(np.median(hv[v])) if v.sum() > 4 else np.nan
    try: j = 100 * call(call(s, "To PointProcess (periodic, cc)", 65, 500), "Get jitter (local)", 0, 0, .0001, .02, 1.3)
    except Exception: j = np.nan
    y = sosfiltfilt(butter(4, [2500, min(7000, .49 * r)], "band", fs=r, output="sos"), x); air = np.array([10 * np.log10(np.mean(y[max(int(q * r) - w, 0):int(q * r) + w] ** 2) + 1e-12) for q in t]) - e; op, pk = [], []; g = np.fft.rfftfreq(4096, 1 / r); u = np.arange(int(.003 * r), int(.0154 * r))
    for q, f0 in zip(t[v][::2], h[v][::2]):
        z = x[max(int((q - .03) * r), 0):int((q + .03) * r)]
        if len(z) < .055 * r: continue
        F = 10 * np.log10(np.abs(np.fft.rfft(z * np.hanning(len(z)), 4096)) ** 2 + 1e-12); top = lambda c: F[np.abs(g - c) < f0 / 4].max(); op.append(top(f0) - top(2 * f0)); c = np.fft.irfft(F)[u]; pk.append(c.max() - np.median(np.abs(c)))
    med = lambda q: float(np.median(q)) if len(q) > 4 else np.nan
    return [float(v.sum() / max(on.sum(), 1)), hnr, float(10 * np.log10(f[(q > 1000) & (q < 5000)].sum() / (f[(q > 80) & (q <= 1000)].sum() + 1e-12) + 1e-12)), j, float(np.percentile(e, 90)), float(12 * np.log2(np.median(h[v]))) if v.sum() > 4 else np.nan, med(op), med(air[v]), med(pk)]


def spread(M):  # robust z of many pieces of one speaker
    M = np.array(M, float); m = np.nanmedian(M, 0); d = 1.48 * np.nanmedian(np.abs(M - m), 0); Z = (M - m) / np.maximum(d, (.05, 1., 1.5, .3, 1.5, .8, 1.5, 1.5, .15)); b = np.clip(Z[:, 6:9] * (1, 1, -1), -3, 3); return np.c_[Z, b.mean(1)]


def tell(z):  # in words, only what stands out; None = usual
    v, h, t, j, l, p, *_, br = np.nan_to_num(z); o = []
    if v < -2 and l < 0: o.append("whisper or half-whisper?")
    elif t < -1.2 and l < -1: o.append("soft, held in")
    if t > 1.2 and l > 1: o.append("strained, raised" + (", shouting?" if p > 1.5 and l > 1.5 else ""))
    if br > 1.2: o.append("on the breath")
    elif h < -1.3 and j <= 1.3: o.append("noisy voice (breath or music)")
    if j > 1.3 and h < 0: o.append("rough")
    return ", ".join(o)


def phrases(ws, a, b):  # pieces of a line: cut at pauses and sentence ends, at least .6 s each
    P = [[]]
    for i, w in enumerate(ws):
        P[-1].append(w)
        if i + 1 < len(ws) and (ws[i + 1][1] - w[2] > .18 or w[0][-1:] in ".?!,;:") and w[2] - P[-1][0][1] >= .6 and ws[-1][2] - ws[i + 1][1] >= .6: P.append([])
    return [(p[0][1], p[-1][2], " ".join(w[0] for w in p)) for p in P if p] or [(a, b, "")]


def actor(B):
    from actor_read import lines, V; import subprocess
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(V), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float); W = json.load(open(B / "learn/actor/words.json")); R = []
    for l in lines():
        for a, b, t in phrases([w for w in W[l[0]] if w[2] > l[2] - .15 and w[1] < l[3] + .15], l[2], l[3]): R.append((l[0], l[1], round(a, 2), round(b, 2), t, measure(x[int(a * SR):int(b * SR)], SR)))
    out = {}
    for who in {r[1] for r in R}:
        I = [r for r in R if r[1] == who]; Z = spread([r[5] for r in I])
        for r, z in zip(I, Z): out.setdefault(r[0], []).append(dict(at=r[2], to=r[3], words=r[4], z={n: None if np.isnan(q) else round(float(np.clip(q, -9, 9)), 1) for n, q in zip(NAMES, z)}, says=tell(z)))
    o = {}
    for l in lines():
        P = sorted(out.get(l[0], []), key=lambda p: p["at"]); T = []
        for p, q in zip(P, P[1:]):
            d = {n: round(q["z"][n] - p["z"][n], 1) for n in NAMES if None not in (p["z"][n], q["z"][n])}; big = {n: v for n, v in d.items() if abs(v) > 2}
            if big: T.append(dict(before=q["words"], change=big))
        o[l[0]] = dict(parts=P, turns=T)
    json.dump(o, open(B / "learn/actor/style.json", "w"), ensure_ascii=False, indent=1); return o


def takes(B):  # every raw take whole, against the other takes of the same speaker
    import soundfile as sf, scene_full, direction; D = B / os.environ.get("DIRECT", "learn/run"); who = {int(t[0]): t[1] for t in scene_full.T}; R = []
    for f in sorted((B / f"out/{os.environ.get('NIGHT', 'run')}_out").glob("*.wav")):
        if (k := int(f.name[:4])) in who and k in direction.GROUPS: x, r = sf.read(f); R.append((f.stem, who[k], measure(x, r)))
    o = {}
    for w in {r[1] for r in R}:
        I = [r for r in R if r[1] == w]
        for r, z in zip(I, spread([r[2] for r in I])): o[r[0]] = dict(z={n: None if np.isnan(q) else round(float(np.clip(q, -9, 9)), 1) for n, q in zip(NAMES, z)}, says=tell(z))
    json.dump(o, open(D / "style.json", "w"), ensure_ascii=False); return o


if __name__ == "__main__":
    B = Path(sys.argv[2]).expanduser(); o = globals()[sys.argv[1]](B); print(len(o), "measured")
    if sys.argv[1] == "actor":
        for k, v in o.items():
            for p in v["parts"]: p["says"] and print(k, f"{p['at']:.1f}", p["words"][:60], "|", p["says"], p["z"])
        print("turns inside a line:", {k: v["turns"] for k, v in o.items() if v["turns"]})
