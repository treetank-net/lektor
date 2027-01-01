"""Make clean generated clips sit in the film: measure the original voice, carry it over; repair the background; mix.

One command (venv/od, from bench/):   fit_scene.py run BENCH [--clips learn/direct/pick-llm] [--out learn/fit] [--strength 1] [--over FILE]
Then:  check BENCH (numbers against the film and the present mix)   page BENCH (listen/dopasowanie)   test BENCH (tests with a known answer)
hear BENCH is called by run itself, in venv/fw: where the separated voice contains speech (Silero VAD + whisper words).

In: scene_full.T (lines and their film times), Demucs stems, clean clips NNNN.wav + times.json (`at`). The clean clips are only read.
Out (--out): voice/NNNN.wav (fitted clips), voice.wav, back.wav, mix.wav, report.json (every measurement and decision).

Voice, per line. Everything is measured on the original voice of the same speaker, near lines counting more (kernel TAU s):
  spectrum -> matching EQ; voice peaks against their mean -> soft limiting; speed at which sound dies away -> room; harmonicity -> roughness;
  K-weighted loudness of that very line -> level, raised at most 3 dB if the background covers the Polish line more than it covered the English.
Background: outside speech the original sound itself; under speech the separated background, lifted by up to 6 dB
  and filled with noise up to the level of the pauses near by, in every band.

--over: JSON {"21": {"strength": 1.5, "gain": -3, "noise": -18, "room": [0.4, 9], "low": 300, "high": 3500, "why": "..."}, "*": {"back": -1}}
  strength 0..2 (0 = clean clip, level only; over 1 = more than measured) | gain dB | noise: hiss under the line, dB against its voice |
  room [decay s, direct against room dB] | low/high Hz: band limits | dirt 0..2.5: how much squeezing is allowed (1 = gentle, the default; 2.5 = as much as the film has, with roughness; 0 = none) | rough 0..0.25: noise going along with the voice, for a radio or a telephone (.1); none unless ordered | "*" = all lines, back = background level dB, hiss = the film's noise put under speech, dB against the pauses near by (default -3). Everything is optional."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
F, TAU, HERE = 44100, 15., Path(__file__).resolve().parent
BANDS = 1000 * 2. ** (np.arange(-13, 14) / 3)  # third octaves, 50 Hz to 20 kHz
ROOMS = [(0, 99)] + [(t, d) for t in (.15, .3, .5) for d in (15, 12, 9)]  # decay time s, direct against room dB. The owner, 2026-12-30 20:18, on the cellar: echo in the voices. 41 of 43 lines had come out at the then strongest 3 dB: noise in the old sound dies away slowly too and passes for a room
NEAREST, LONGEST = 6, .6  # an order may go further than the measure, but not into an echo (the LLM had asked for 1 s at 0 dB)
db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))


# ---------- in and out
def scene(bench):
    a, sys.argv = sys.argv, ["x", "x", bench]; sys.path.insert(0, str(HERE)); import scene_full; sys.argv = a
    return scene_full.B, scene_full.T


def read(p):
    import soundfile as sf; from scipy.signal import resample_poly; from math import gcd
    x, r = sf.read(p); g = gcd(F, r); return x if r == F else resample_poly(x, F // g, r // g, axis=0)


def stems(B):
    D = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m"; return read(D / "vocals.wav"), read(D / "no_vocals.wav")


def hear(B):  # venv/fw
    from faster_whisper import WhisperModel; from faster_whisper.vad import VadOptions, get_speech_timestamps
    m = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=2); x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    h = 512; n = len(x) // h; e = np.sqrt((x[:n * h].reshape(-1, h) ** 2).mean(1)); near = np.array([e[max(i - 31, 0):i + 32].max() for i in range(n)]); even = (x[:n * h].reshape(-1, h) * np.clip(.12 / np.maximum(near, 1e-6), 1, 12)[:, None]).ravel().astype(np.float32)  # the VAD misses quiet speech: heard again with the level evened out
    o = VadOptions(threshold=.35, neg_threshold=.2, min_silence_duration_ms=150, speech_pad_ms=0, min_speech_duration_ms=60); v = [(s["start"] / 16000, s["end"] / 16000) for y in (x, even) for s in get_speech_timestamps(y, o)]
    w = [(w.start, w.end, w.word.strip(), w.probability) for s in m.transcribe(x, language="en", word_timestamps=True, condition_on_previous_text=False, vad_filter=True)[0] for w in s.words]
    (B / "learn/fit").mkdir(exist_ok=True); json.dump(dict(vad=v, words=w), open(B / "learn/fit/hear.json", "w"))


# ---------- measuring
def frames(x, s=.01): h = int(s * F); return (x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1)


def kweight(x):  # ITU-R BS.1770, 44.1 kHz by bilinear transform of the analogue prototypes
    from scipy.signal import lfilter
    k = np.tan(np.pi * 1681.97 / F); q, v = .70718, 10 ** (3.99984 / 20); w = v ** .49967; a = 1 + k / q + k * k; x = lfilter([(v + w * k / q + k * k) / a, 2 * (k * k - v) / a, (v - w * k / q + k * k) / a], [1, 2 * (k * k - 1) / a, (1 - k / q + k * k) / a], x)
    k = np.tan(np.pi * 38.1355 / F); q = .50033; a = 1 + k / q + k * k; return lfilter([1, -2, 1], [1, 2 * (k * k - 1) / a, (1 - k / q + k * k) / a], x)


def loud(x):  # K-weighted level of the moments with speech (within 20 dB of the loudest 10 ms)
    e = frames(kweight(x)); return -120. if e.max() < 1e-9 else float(db(e[e > e.max() * .01].mean()))


def spec(x, n=2048):  # third-octave spectrum of the speaking moments, dB, 0 = all of 200-4000 Hz
    from scipy.signal import stft
    P = lambda z: np.abs(stft(z, F, nperseg=n, noverlap=n // 2)[2]) ** 2
    p = P(x); f = np.fft.rfftfreq(n, 1 / F); on = p[(f > 200) & (f < 4000)].sum(0); p = p[:, on > on.max() * .003]
    e = np.interp(np.log(np.maximum(f, 1)), np.log(BANDS), np.arange(len(BANDS))).round().astype(int); s = np.array([p[e == b].mean() if (e == b).any() else np.nan for b in range(len(BANDS))]); s = np.interp(BANDS, BANDS[~np.isnan(s)], s[~np.isnan(s)]); return db(s) - db(np.mean(p[(f > 200) & (f < 4000)]))


def band(x):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [200, 3800], "band", fs=F, output="sos"), x)


def hnr(x):  # median harmonicity of voiced moments, dB, 200-3800 Hz; higher = cleaner tone
    import voice_tools; from scipy.signal import resample_poly
    h = voice_tools.Sound(resample_poly(x, 1, 4), F / 4).to_harmonicity_cc(.01, 75, .1, 3.).values[0]; h = h[h > -50]; return float(np.median(h)) if len(h) > 5 else np.nan


def crest(x):  # peak against mean level in 30 ms, median, dB; lower = more squeezed
    h = int(.03 * F); y = x[:len(x) // h * h].reshape(-1, h); r = np.sqrt((y ** 2).mean(1)); k = r > r.max() * .2; return float(20 * np.log10(np.median(abs(y[k]).max(1) / r[k])))


def decay(x):  # how fast sound dies away, dB/s: middle, upper quarter, upper tenth of the falls; a room takes away the fastest
    h = int(.005 * F); l = db(np.convolve(x ** 2, np.ones(2 * h) / (2 * h), "same")[::h]); t = np.percentile(l, 95); d = l[:-8] - l[8:]; d = d[(l[:-8] > t - 15) & (l[8:] > t - 35) & (d > 3)] / .04; return np.percentile(d, [50, 75, 90]) if len(d) > 5 else np.full(3, np.nan)


def measure(x):
    if abs(x).max() < 1e-4: return dict(spec=np.full(len(BANDS), np.nan), hnr=np.nan, crest=np.nan, decay=np.full(3, np.nan), sec=0.)  # silence: the neighbours decide
    y = band(x); return dict(spec=spec(x), hnr=hnr(y), crest=crest(y), decay=decay(y), sec=len(x) / F)


def smooth(M, T, j, key, other=0.):  # mean over lines: same speaker (others weigh `other`), near in time, long lines count more
    w = np.array([m["sec"] * np.exp(-(T[i][2] - T[j][2]) ** 2 / 2 / TAU ** 2) * (1 if T[i][1] == T[j][1] else other) for i, m in enumerate(M)]); v = np.array([m[key] for m in M]); ok = ~np.isnan(v.reshape(len(v), -1)).any(1) & (w > 1e-6)
    return np.tensordot(w[ok], v[ok], 1) / w[ok].sum() if ok.any() else None


# ---------- changing the voice
def eq(x, g):  # g: dB per third octave; minimum phase, so nothing sounds before the voice
    n = 8192; f = np.fft.rfftfreq(n, 1 / F); m = np.interp(np.log(np.maximum(f, 20)), np.log(BANDS), g) / 8.6859; c = np.fft.irfft(m); c[1:n // 2] *= 2; c[n // 2 + 1:] = 0; h = np.fft.irfft(np.exp(np.fft.rfft(c)))[:4096]
    from scipy.signal import fftconvolve
    return fftconvolve(x, h)[:len(x) + 2048]


def squeeze(x, d):  # soft limiting; d = drive against the level of speech, 0 = none
    if not d: return x
    r = np.sqrt(np.percentile(frames(x, .03), 90)); y = np.tanh(d * x / r / 3) * 3 * r / d; return y * np.sqrt((x ** 2).mean() / (y ** 2).mean())


def room(x, t, d, seed=7):
    if not t: return x
    from scipy.signal import fftconvolve
    n = int(t * F); h = np.random.default_rng(seed).normal(size=n) * 10 ** (-3 * np.arange(n) / F / t); h[:int(.003 * F)] = 0; h *= 10 ** (-d / 20) / np.sqrt((h ** 2).sum()); return np.r_[x, np.zeros(n)] + fftconvolve(np.r_[x, np.zeros(n)], h)[:len(x) + n]


def rough(x, a, seed=3):  # noise which follows the voice, as in an old optical track or a poor transmission
    if not a: return x
    from scipy.signal import butter, sosfilt
    n = sosfilt(butter(2, 2500, fs=F, output="sos"), np.random.default_rng(seed).normal(size=len(x))); return x * (1 + a * n / n.std())


def search(fn, goal, grid, falls=True):  # the least of the grid at which the measured value reaches the goal
    for g in grid:
        if (fn(g) <= goal) if falls else (fn(g) >= goal): return g
    return grid[-1]


def fit_line(c, m, src, s, o):  # c clean clip; m goals of this line (smoothed); src smoothed spectrum of the clean voice; s strength
    own = spec(c); w = min(len(c) / F, 6) / (min(len(c) / F, 6) + 1.5); dirt = float(o.get("dirt", 1)); g = np.clip(m["spec"] - (w * own + (1 - w) * src), -30, 8 if dirt > 1 else 5) * s
    if o.get("low"): g = g - 24 * np.maximum(np.log2(o["low"] / BANDS), 0)
    if o.get("high"): g = g - 36 * np.maximum(np.log2(BANDS / o["high"]), 0)
    g = np.convolve(np.r_[g[0], g, g[-1]], [.2, .6, .2], "valid"); x = y0 = eq(c, g); did = dict(eq=g.round(1).tolist())
    lim = min(m["hnr"], hnr(band(x))) - 1; grid = [d for d in (0, .25, .5, .75, 1, 1.5, 2) if d <= dirt and (not d or dirt > 1 or hnr(band(squeeze(x, d))) >= lim)]  # the owner, 2026-12-30 14:10: distortion sometimes too strong. Squeezing up to 2 took the voice far below the film's own purity (line 51: 12.8 -> 5.7 dB, film 6.6)
    did["drive"] = d = search(lambda d: crest(band(squeeze(x, d))), crest(band(x)) + s * min(m["crest"] - crest(band(x)), 0), grid); x = squeeze(x, d)
    t, d = o.get("room") or m["room"]; t, d = min(t, LONGEST), max(d, NEAREST); d = d - 20 * np.log10(max(s, .01)) if t else 99; did["room"] = (t, round(float(d), 1)) if s else (0, 99); x = room(x, *did["room"])
    a = hnr(band(x)); goal = a + s * min(m["hnr"] - a, 0); need = 0 if a - goal < .7 else search(lambda r: hnr(band(rough(x, r))), goal, (0, .03, .06, .1, .15, .2, .25)); did["rough"] = r = float(o["rough"]) if "rough" in o else min(need, .1 * dirt) if dirt > 1 else 0; did["rough_wanted"] = need; x = rough(x, r)  # the owner, 2026-12-30 14:33: static going along with the voice in 16, 21 and 33, exactly the lines with roughness; right only for a radio. So never without an order
    g2 = np.clip(spec(y0) - spec(x), -15, 3); x = eq(x, g2)  # limiting and roughness make new highs: back to the wanted spectrum
    if "noise" in o:
        n = eq(np.random.default_rng(5).normal(size=len(x)), np.clip(m["spec"], -40, 0) * .5 + np.where((BANDS > 200) & (BANDS < 5000), 0, -20)); k = int(.12 * F); n[:k] *= np.linspace(0, 1, k); n[-k:] *= np.linspace(1, 0, k); x = x + n[:len(x)] * 10 ** ((o["noise"] + loud(x) - loud(n)) / 20)
    e = frames(x, .005); last = np.where(e > e.max() * 1e-6)[0][-1]; x = x[:(last + 1) * int(.005 * F)]; k = min(int(.03 * F), len(x)); x[-k:] *= np.linspace(1, 0, k); return x, did


def fit_room(orig, clean, T, j):  # which room makes the clean voice die away as the original does near this line
    want = smooth(orig, T, j, "decay", .3)
    cost = [np.abs(np.log(smooth(clean[r], T, j, "decay", .3) / want)).mean() + .01 * (0 if not r[0] else 1 + (12 - r[1]) / 3) for r in ROOMS]; r = ROOMS[int(np.argmin(cost))]; return (.3, 12) if r == ROOMS[-1] else r  # the end of the scale means the measure was fooled by noise, not that the room is that big: a light one


# ---------- background
def spans(T, H, n):  # every moment with English speech, 10 ms: the lines, what the VAD marks, words whisper is sure of; and scraps outside the lines
    line, more = np.zeros(n, bool), np.zeros(n, bool); z = lambda m, a, b: m.__setitem__(slice(max(int((a - .1) * 100), 0), int((b + .2) * 100) + 1), True)
    for t in T: z(line, t[2], t[3])
    for a, b in H["vad"]: z(more, a, b)
    for a, b, w, p in H["words"]: p > .5 and b - a < 1.5 and z(more, a, b)
    m = line | more; e = np.flatnonzero(np.diff(np.r_[1, m, 1]))
    for a, b in e.reshape(-1, 2): m[a:b] = b - a < 25  # holes under .25 s are not worth opening
    return m, more & ~line


def edges(m): return np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])).reshape(-1, 2)


def ground(v, b, m, lift=6, fill=2, hiss=0.):  # background: the original outside m (speech, 10 ms steps); under it the stem, repaired: lifted at most `lift` dB, then filled with noise. -> sound, what was done
    from scipy.ndimage import uniform_filter1d, percentile_filter; from scipy.signal import istft, stft
    n, h = 2048, 512; S = lambda x: stft(x, F, nperseg=n, noverlap=n - h)[2]; o = v + b; f = np.fft.rfftfreq(n, 1 / F); Zb, Zo = S(b.T), S(o.T); k = Zb.shape[-1]; at = np.arange(k) * h / F
    g = np.interp(at, np.arange(len(m)) / 100 + .005, np.convolve(m, np.hanning(9) / np.hanning(9).sum(), "same")); on = g > .5  # soft edges, about 80 ms
    E = 1000 * 2. ** (np.arange(-26, 27) / 6); lo, hi = np.searchsorted(f, E / 2 ** (1 / 12)), np.maximum(np.searchsorted(f, E * 2 ** (1 / 12)), np.searchsorted(f, E / 2 ** (1 / 12)) + 1); B_ = lambda P: np.array([P[a:c].mean(0) for a, c in zip(lo, hi)])
    Po, Pb = (uniform_filter1d(B_((abs(Z) ** 2).mean(0)), 9, axis=1) for Z in (Zo, Zb)); q = int(4 * F / h) * 2 + 1  # 1/6 octave, .1 s
    low = np.concatenate(spread(lambda i: percentile_filter(Po[i:i + 1], 10, size=(1, q)), len(Po))) * 10 ** .15; low = uniform_filter1d(low, q // 4, axis=1)  # the floor: the quietest tenth of 8 s around; +1.5 dB: tenth of a steady noise -> its mean
    if fill == 2:  # the pauses near by say more than the quietest moments: their middle level, no more than 8 dB over the floor (steps and breaths are not room tone)
        off = np.flatnonzero(~on); mid = []
        for i in range(0, k, 40): z = off[abs(off - i) < q // 2]; mid.append(np.median(Po[:, z], 1) if len(z) > 25 else np.zeros(len(Po)))
        mid = np.array([np.interp(np.arange(k), np.arange(0, k, 40), r) for r in np.array(mid).T]); low = np.maximum(low, np.minimum(mid, low * 10 ** .8))
    low = low * 10 ** (hiss / 10); G = np.ones_like(Pb)
    G = np.clip(low / Pb, 1, 10 ** (lift / 10)) if fill else G  # first the stem itself is lifted, the rest is noise
    up = lambda X: np.array([np.interp(np.log(np.maximum(f, 1)), np.log(E), X[:, i]) for i in range(k)]).T
    gap = np.maximum(low - Pb * G, 0) if fill else np.zeros_like(Pb); N = np.random.default_rng(11).normal(size=(2, len(f), k)); N = (N[0] + 1j * N[1]) / 2 ** .5 * np.sqrt(up(gap))
    Y = Zb * np.sqrt(up(G)) + N[None]; y = istft(Zo * (1 - g) + Y * g, F, nperseg=n, noverlap=n - h)[1].T; y = np.r_[y, np.zeros((max(len(o) - len(y), 0), 2))][:len(o)]
    return y, dict(hole=db(low[:, on].sum(0)) - db(Pb[:, on].sum(0)), lift=db(G[:, on]).max(0), on=on, at=at)


# ---------- the whole scene
JOB = None


def _job(i): return JOB(i)


def spread(fn, n):  # fn(0..n-1) on the cores this process may use; forked, so nothing is copied over
    global JOB
    import multiprocessing as mp, os; JOB = fn; k = min(len(os.sched_getaffinity(0)), n)
    if k < 2: return [fn(i) for i in range(n)]
    with mp.get_context("fork").Pool(k) as p: return p.map(_job, range(n), 1)


def run(B, T, a):
    O, C = B / a.out, B / a.clips; (O / "voice").mkdir(parents=True, exist_ok=True); import soundfile as sf; X = json.load(open(a.over)) if a.over else {}; when = json.load(open(C / "times.json"))
    if not (B / "learn/fit/hear.json").exists(): subprocess.run([str(B / "venv/fw/bin/python"), __file__, "hear", str(B)], check=True)
    H = json.load(open(B / "learn/fit/hear.json")); v, b = stems(B); vm = v.mean(1); cut = lambda x, p, q: x[int(p * F):int(q * F)]
    m, scraps = spans(T, H, len(v) * 100 // F); back, info = ground(v, b, m, hiss=float(X.get("*", {}).get("hiss", -3))); back *= 10 ** (X.get("*", {}).get("back", 0) / 20)
    clean = [read(C / f"{int(t[0]):04d}.wav") for t in T]; orig = [measure(cut(vm, t[2], t[3])) for t in T]; bk, bm = kweight(back.mean(1)), kweight(b.mean(1))
    for q, t in zip(orig, T): q["sec"] *= float(np.clip((loud(cut(vm, t[2], t[3])) - db(np.mean(cut(bm, t[2], t[3]) ** 2))) / 20, .1, 1))  # over loud music the separated voice is damaged: trusted less
    src = spread(lambda i: measure(clean[i]), len(T)); w_ = spread(lambda i: [dict(decay=decay(band(room(clean[i], *r))), sec=len(clean[i]) / F) for r in ROOMS], len(T)); wet = {r: [w[i] for w in w_] for i, r in enumerate(ROOMS)}; voice, rep = np.zeros(len(v)), {}
    def one(j):
        if loud(clean[j]) < -60: return None
        o = {**X.get("*", {}), **X.get(T[j][0], {})}; n = float(o.get("strength", a.strength)); goal = {k: smooth(orig, T, j, k) for k in ("spec", "hnr", "crest")} | dict(room=fit_room(orig, wet, T, j)); return o, n, goal, *fit_line(clean[j], goal, smooth(src, T, j, "spec"), n, o)
    ready = spread(one, len(T))
    for j, t in enumerate(T):
        if loud(clean[j]) < -60: print("SILENT CLIP, left out:", t[0]); rep[t[0]] = dict(silent=True); continue
        o, s, goal, x, did = ready[j]
        p = when[t[0]]["at"]; act = loud(cut(vm, t[2], t[3])); same = [(loud(cut(vm, u[2], u[3])), u[3] - u[2]) for u in T if u[1] == t[1] and abs(u[2] - t[2]) < 20]; same = [q for q in same if q[0] > -60] or [(-24., 1.)]; near = np.average([l for l, _ in same], weights=[d for _, d in same]); w = min((t[3] - t[2]) / .8, 1) * (act > -60); want = w * act + (1 - w) * near  # under .8 s of speech the level is unsure: partly the speaker's own nearby
        cover = lambda k, p, q: db(np.mean(cut(k, p, q) ** 2)); before, now = want - cover(bm, t[2], t[3]), want - cover(bk, p, p + len(clean[j]) / F); help_ = float(np.clip(min(before, 12) - now, 0, 3)); x *= 10 ** ((want + help_ + o.get("gain", 0) - loud(x)) / 20)
        k = min(len(x), len(voice) - int(p * F)); voice[int(p * F):int(p * F) + k] += x[:k]; sf.write(O / f"voice/{int(t[0]):04d}.wav", x, F, "FLOAT")
        rep[t[0]] = did | dict(who=t[1], at=p, len=len(clean[j]) / F, film=round(act, 1), level=round(want + help_ + o.get("gain", 0), 1), help=round(help_, 1), over_back=round(now + help_, 1), was_over_back=round(before, 1), hnr=[round(float(z), 1) for z in (goal["hnr"], src[j]["hnr"], hnr(band(x)))], crest=[round(float(z), 1) for z in (goal["crest"], src[j]["crest"], crest(band(x)))], strength=s, over={k: q for k, q in o.items()})
    y = back + voice[:, None]; peak = abs(y).max(); z = min(1, .97 / peak); [sf.write(O / f"{n}.wav", q * z, F, "PCM_24") for n, q in (("mix", y), ("back", back), ("voice", voice))]
    json.dump(dict(lines=rep, scale=z, peak=float(peak), speech=(edges(m) / 100).tolist(), scraps=[(p / 100, q / 100) for p, q in edges(scraps) if q - p > 5], hole=[round(float(np.percentile(info["hole"], q)), 1) for q in (10, 50, 90)], lift=[round(float(np.percentile(info["lift"], q)), 1) for q in (50, 90, 100)]), open(O / "report.json", "w"), ensure_ascii=False, indent=1)
    print("peak %.2f, scaled by %.2f | rooms" % (peak, z), {k: r["room"] for k, r in rep.items() if "room" in r}, "| noise floor above the separated background under speech, dB (10/50/90 %)", [round(float(np.percentile(info["hole"], q)), 1) for q in (10, 50, 90)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ("do", "bench")]; p.add_argument("--clips", default="learn/direct/pick-llm"); p.add_argument("--out", default="learn/fit"); p.add_argument("--strength", type=float, default=1.); p.add_argument("--over"); a = p.parse_args()
    if a.do == "hear": hear(Path(a.bench).expanduser()); sys.exit()
    B, T = scene(a.bench)
    if a.do == "run": run(B, T, a)
    else: import fit_check; getattr(fit_check, a.do)(B, T, a)
