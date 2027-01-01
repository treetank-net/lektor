"""Voice measurements and melody changes with numpy and scipy only: pitch, loudness, harmonicity, formants, glottal pulses, jitter, shimmer, and TD-PSOLA.

Written 2027-01-01 so that the program does not need praat-parselmouth (GPL-3). The names and the calling conventions follow the part of parselmouth
which our scripts used (`Sound`, `to_pitch_ac`, `call(...)`), so a module only changes its import. Written from the published descriptions below; no source code of Praat or
parselmouth was read. The installed parselmouth was run from outside, as a black box, to compare results (voice_tools_check.py, which the program never imports).

Sources:
  P. Boersma (1993), "Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound", IFA Proceedings 17: pitch and harmonicity
      (autocorrelation divided by that of the window, sinc interpolation of the peaks, strengths, costs of the best path, HNR = 10 log10 r/(1-r))
  J. P. Burg (1975) and N. Andersen (1974), "On the calculation of filter coefficients for maximum entropy spectral analysis": linear prediction for the formants
  E. Moulines, F. Charpentier (1990), "Pitch-synchronous waveform processing techniques for text-to-speech synthesis using diphones", Speech Communication 9: TD-PSOLA
  W. Verhelst, M. Roelands (1993), "An overlap-add technique based on waveform similarity (WSOLA)", ICASSP: stretching of the parts without voice
  Praat's public manual (fon.hum.uva.nl/praat/manual), pages on settings and definitions: default values, pulse marks by cross-correlation, overlap-add, jitter and shimmer (local), change gender
Not replaced on purpose: everything our program does not use (`call` raises on an unknown command)."""
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import fft as sfft
from scipy.special import i0

MAXT = .02  # two pulses further apart than this have a voiceless stretch between them


class VoiceError(Exception): pass


PraatError = VoiceError  # the name the modules catch


def _frames(dur, win, dt):  # how many frames fit, and the time of the first one: the row of frames stands in the middle of the sound
    if dur < win - 1e-9: raise VoiceError(f"sound shorter ({dur:.3f} s) than the analysis window ({win:.3f} s)")
    n = int(np.floor((dur - win) / dt)) + 1; n = max(n, 1); return n, dur / 2 - (n - 1) * dt / 2


def _cut(x, first, size):  # rows of `size` samples from the sample numbers `first`; zeros outside the sound
    a = max(0, -int(first.min())); b = max(0, int(first.max()) + size - len(x)); x = np.pad(x, (a, b)); return np.lib.stride_tricks.sliding_window_view(x, size)[first + a]


class _Sampled:  # values on an even grid of times
    def __init__(s, values, x1, dx, xmax): s.values, s.x1, s.dx, s.xmin, s.xmax = np.atleast_2d(values), float(x1), float(dx), 0., float(xmax); s.nx = s.n_frames = s.values.shape[1]; s.time_step = s.dx
    def xs(s): return s.x1 + np.arange(s.nx) * s.dx
    def get_value(s, t):  # cubic between the frames, NaN more than half a frame outside them
        v = s.values[0]; u = (t - s.x1) / s.dx
        if not -.5 <= u <= s.nx - .5: return np.nan
        k = int(np.floor(u)); f = u - k
        if k < 0 or k >= s.nx - 1: return float(v[min(max(k, 0), s.nx - 1)])
        if k < 1 or k >= s.nx - 2 or f == 0: return float(v[k] + f * (v[k + 1] - v[k]))
        a, b, c, d = v[k - 1:k + 3]; return float(b + f * (c - a) / 2 + f * f * (a - 2.5 * b + 2 * c - .5 * d) + f ** 3 * (1.5 * (b - c) + .5 * (d - a)))


class Pitch(_Sampled):
    def __init__(s, hz, strength, x1, dx, xmax):
        super().__init__(hz, x1, dx, xmax); s.selected_array = np.zeros(len(hz), dtype=[("frequency", "f8"), ("strength", "f8")]); s.selected_array["frequency"], s.selected_array["strength"] = hz, strength
    def get_value_at_time(s, t):  # a straight line between two voiced frames, else the nearer frame, NaN when that one has no voice
        h = s.selected_array["frequency"]; u = (t - s.x1) / s.dx
        if not -.5 <= u <= s.nx - .5: return np.nan
        k = min(max(int(np.floor(u)), 0), s.nx - 1); q = min(k + 1, s.nx - 1); f = min(max(u - k, 0), 1)
        if h[k] > 0 and h[q] > 0: return float(h[k] + f * (h[q] - h[k]))
        v = h[q] if f >= .5 else h[k]; return float(v) if v > 0 else np.nan


class Formant(_Sampled):
    def get_value_at_time(s, k, t):
        v = s.values[k - 1]; u = (t - s.x1) / s.dx
        if not -.5 <= u <= s.nx - .5: return np.nan
        i = min(max(int(np.floor(u)), 0), s.nx - 1); q = min(i + 1, s.nx - 1); f = min(max(u - i, 0), 1); a, b = v[i], v[q]
        return float(a + f * (b - a)) if a == a and b == b else float(b if f >= .5 else a)


# ---------- the shared heart of pitch and harmonicity: peaks of a correlation curve and the best path through them

def _sinc(r, f, tau, depth):  # the curve r[f] at the fractional lags tau, interpolated with a windowed sin(x)/x
    k = np.floor(tau).astype(int); q = np.arange(-depth + 1, depth + 1); u = tau - k; u = np.where(u < 1e-9, 1e-9, u)[:, None]; d = u - q; s = np.sin(np.pi * u) * np.where(q % 2, -1., 1.)  # a correlation is the same at -lag
    i = np.minimum(abs(k[:, None] + q), r.shape[1] - 1) + f[:, None] * r.shape[1]; return (r.ravel()[i] * s / (np.pi * d) * (.5 + .5 * (np.cos(np.pi / depth * u) * np.cos(np.pi / depth * q) + np.sin(np.pi / depth * u) * np.sin(np.pi / depth * q)))).sum(1)


def _peaks(r, lo, hi, least, depth=30):  # local maxima of every row between the lags lo and hi -> row, lag, height
    k0, k1 = max(int(np.ceil(lo)) - 1, 1), min(int(np.floor(hi)) + 1, r.shape[1] - 2); q = r[:, k0 - 1:k1 + 2]; f, k = np.nonzero((q[:, 1:-1] > q[:, :-2]) & (q[:, 1:-1] >= q[:, 2:]) & (q[:, 1:-1] > least)); k = k + k0
    if not len(f): return f, k.astype(float), k.astype(float)
    a, b, c = r[f, k - 1], r[f, k], r[f, k + 1]; tau = k + .5 * (a - c) / np.minimum(a - 2 * b + c, -1e-15)
    for h in (.25, .05):  # climb to the top of the interpolated curve
        a, b, c = (_sinc(r, f, tau + d, depth) for d in (-h, 0., h)); e = a - 2 * b + c; tau = np.clip(tau + np.where(e < -1e-15, np.clip(.5 * h * (a - c) / np.minimum(e, -1e-15), -h, h), 0), k - 1, k + 1)
    v = _sinc(r, f, tau, depth); ok = (tau >= lo) & (tau <= hi); v = np.where(v > 1, 1 / np.maximum(v, 1e-9), v); return f[ok], tau[ok], v[ok]


def _candidates(n, f, hz, v, rank, many):  # the `many` best peaks of each frame in a table (0 Hz = none)
    H, V = np.zeros((n, many)), np.full((n, many), -np.inf)
    if len(f):
        o = np.lexsort((-rank, f)); f, hz, v = f[o], hz[o], v[o]; start = np.searchsorted(f, np.arange(n)); place = np.arange(len(f)) - start[f]; ok = place < many; H[f[ok], place[ok]], V[f[ok], place[ok]] = hz[ok], v[ok]
    return H, V


def _path(H, D, jump, change):  # the cheapest way through the frames; column 0 = no voice
    n, m = H.shape; L = np.log2(np.where(H > 0, H, 1)); voiced = H > 0; best, back = D[0], np.zeros((n, m), int); rows = np.arange(m)
    for i in range(1, n):
        c = np.where(voiced[i - 1][:, None] & voiced[i], jump * abs(L[i - 1][:, None] - L[i]), change * (voiced[i - 1][:, None] != voiced[i])); q = best[:, None] - c; back[i] = q.argmax(0); best = q[back[i], rows] + D[i]
    k = np.zeros(n, int); k[-1] = best.argmax()
    for i in range(n - 1, 0, -1): k[i - 1] = back[i, k[i]]
    return k


def _tops(x, sr, t, half): h = max(int(half * sr), 1); F = _cut(x, np.round(t * sr).astype(int) - 2 * h, 4 * h); return abs(F - F.mean(1, keepdims=True))[:, h:3 * h].max(1)  # the loudest sample near the middle of each frame


def _bell(n): u = (np.arange(n) + .5) / n - .5; return (np.exp(-48 * u ** 2) - np.exp(-12.)) / (1 - np.exp(-12.))  # Gaussian which reaches zero at its edges


def _ac_curves(x, sr, t, win, lags, longest, bell=False):  # autocorrelation of each windowed frame divided by the window's own -> curves, loudest sample of each frame within half a longest period from its middle
    size = max(int(win * sr), 4); first = np.round(t * sr - size / 2).astype(int); w = _bell(size) if bell else np.hanning(size + 2)[1:-1]; n = sfft.next_fast_len(size + lags + 40, True); W = sfft.irfft(abs(sfft.rfft(w, n)) ** 2, n)[:lags]; out, top = [], []
    for a in range(0, len(t), 128):
        F = _cut(x, first[a:a + 128], size); F = (F - _cut(x, first[a:a + 128] + size // 2 - longest, 2 * longest).mean(1, keepdims=True)) * w; c, h = size // 2, longest // 2; top.append(abs(F[:, max(c - h, 0):c + h]).max(1))
        q = sfft.irfft(abs(sfft.rfft(F, n)) ** 2, n)[:, :lags]; out.append(q / np.maximum(q[:, :1], 1e-30) / np.maximum(W / W[0], 1e-9))
    return np.concatenate(out), np.concatenate(top)


def _cc_curves(x, sr, t, win, lags, longest):  # the start of each frame compared with what follows it
    size = max(int(win * sr), 4); full = size + lags; first = np.round(t * sr - (size + longest) / 2).astype(int); n = sfft.next_fast_len(full + size, True); out = []
    for a in range(0, len(t), 128):
        F = _cut(x, first[a:a + 128], full); use = F[:, :size + longest]; F = F - use.mean(1, keepdims=True); A = np.conj(sfft.rfft(F[:, :size], n)); q = sfft.irfft(A * sfft.rfft(F, n), n)[:, :lags]
        e = np.cumsum(np.pad(F ** 2, ((0, 0), (1, 0))), 1); e = e[:, size:size + lags] - e[:, :lags]; out.append(q / np.sqrt(np.maximum(e[:, :1] * e, 1e-30)))
    return np.concatenate(out)


class Sound(_Sampled):
    def __init__(s, values, sampling_frequency=44100., start_time=0.):
        if isinstance(values, (str, Path)): values, sampling_frequency = _read(values)
        v = np.array(values, float); v = v[None] if v.ndim == 1 else v; sr = float(sampling_frequency); super().__init__(v, .5 / sr, 1 / sr, v.shape[1] * (1 / sr))
        s.sampling_frequency = sr; s.n_samples = s.nx; s.n_channels = len(v); s.duration = s.total_duration = s.xmax
    def get_total_duration(s): return s.xmax
    def convert_to_mono(s): return Sound(s.values.mean(0), s.sampling_frequency)
    def extract_part(s, a=0., b=None):  # silence where the part reaches outside
        b = s.xmax if b is None else b; r = s.sampling_frequency; i, n = int(round(a * r)), int(round((b - a) * r)); return Sound(np.stack([_cut(v, np.array([i]), n)[0] for v in s.values]), r)
    def resample(s, new_frequency, precision=50): o = Sound(np.stack([_resample(v, s.sampling_frequency, float(new_frequency)) for v in s.values]), new_frequency); o.xmax = o.duration = o.total_duration = s.xmax; o.x1 = (s.xmax - (o.nx - 1) * o.dx) / 2; return o
    def save(s, path, format="WAV"):  # 16 bits, like before
        from scipy.io import wavfile
        if format not in ("WAV", None): raise VoiceError(f"format not known: {format}")
        wavfile.write(str(path), int(round(s.sampling_frequency)), np.clip(np.round(s.values.T * 32768), -32768, 32767).astype(np.int16).squeeze())

    def to_pitch(s, time_step=None, pitch_floor=75., pitch_ceiling=600.): return s.to_pitch_ac(time_step, pitch_floor, pitch_ceiling=pitch_ceiling)
    def to_pitch_ac(s, time_step=None, pitch_floor=75., max_number_of_candidates=15, very_accurate=False, silence_threshold=.03, voicing_threshold=.45, octave_cost=.01, octave_jump_cost=.35, voiced_unvoiced_cost=.14, pitch_ceiling=600.):
        if very_accurate: raise VoiceError("very_accurate is not made")
        x, sr = s.values.mean(0), s.sampling_frequency; dt = time_step or .75 / pitch_floor; win = 3 / pitch_floor; n, t1 = _frames(s.xmax, win, dt); ceiling = min(pitch_ceiling, sr / 2); x = x - x.mean(); loud = abs(x).max()
        if loud < 1e-12: return Pitch(np.zeros(n), np.zeros(n), t1, dt, s.xmax)
        hi = sr / pitch_floor; t = t1 + np.arange(n) * dt; r, top = _ac_curves(x, sr, t, win, int(hi) + 34, int(hi)); f, tau, v = _peaks(r, 2., hi, .5 * voicing_threshold)
        H, V = _candidates(n, f, sr / tau, v, v - octave_cost * np.log2(ceiling * tau / sr), max_number_of_candidates - 1); H[H > ceiling] = 0; none = voicing_threshold + np.maximum(0, 2 - top / loud / (silence_threshold / (1 + voicing_threshold)))  # peaks above the ceiling take places among the candidates, but no path goes through them
        D = np.c_[none, V - octave_cost * np.log2(ceiling / np.maximum(H, 1e-9))]; D[:, 1:][H == 0] = -1e9; H, V = np.c_[np.zeros(n), H], np.c_[np.zeros(n), V]; q = .01 / dt; k = _path(H, D, octave_jump_cost * q, voiced_unvoiced_cost * q); i = np.arange(n)
        return Pitch(H[i, k], np.where(H[i, k] > 0, V[i, k], 0), t1, dt, s.xmax)

    def _harmonicity(s, dt, floor, silence, periods, cross):
        x, sr = s.values.mean(0), s.sampling_frequency; x = x - x.mean(); loud = abs(x).max(); win = periods / floor * (1 if cross else 2); n, t1 = _frames(s.xmax, win + cross / floor, dt); t = t1 + np.arange(n) * dt
        if loud < 1e-12: return _Sampled(np.full(n, -200.), t1, dt, s.xmax)
        hi = sr / floor; r, top = (_cc_curves(x, sr, t, win, int(hi) + 34, int(hi)), _tops(x, sr, t, .5 / floor)) if cross else _ac_curves(x, sr, t, win, min(int(hi) + 34, int(win * sr)), int(hi), True)
        f, tau, v = _peaks(r, 2., hi if cross else min(hi, win * sr / 4), 0.); b = np.zeros(n); np.maximum.at(b, f, v); none = np.maximum(0, 2 - top / loud / silence); b = np.clip(b, 0, 1 - 1e-15)
        return _Sampled(np.where(b > none, 10 * np.log10(np.maximum(b, 1e-20) / (1 - b)), -200.), t1, dt, s.xmax)
    def to_harmonicity_cc(s, time_step=.01, minimum_pitch=75., silence_threshold=.1, periods_per_window=1.): return s._harmonicity(time_step, minimum_pitch, silence_threshold, periods_per_window, True)
    def to_harmonicity_ac(s, time_step=.01, minimum_pitch=75., silence_threshold=.1, periods_per_window=1.): return s._harmonicity(time_step, minimum_pitch, silence_threshold, periods_per_window, False)

    def to_intensity(s, minimum_pitch=100., time_step=None, subtract_mean=True):  # dB over 2e-5, energy under a bell window (Kaiser, beta about 20) of 6.4 periods
        x, sr = s.values.mean(0), s.sampling_frequency; dt = time_step or .8 / minimum_pitch; win = 6.4 / minimum_pitch; n, t1 = _frames(s.xmax, win, dt); t = t1 + np.arange(n) * dt; size = int(win * sr) + 2; first = np.round(t * sr - size / 2).astype(int)
        u = ((first[:, None] + np.arange(size) + .5) / sr - t[:, None]) / (win / 2); g = np.linspace(0, 1, 4097); w = np.interp(abs(u), g, i0(20.24 * np.sqrt(1 - g ** 2)), right=0.); F = _cut(x, first, size)
        if subtract_mean: F = F - (F * (w > 0)).sum(1, keepdims=True) / (w > 0).sum(1, keepdims=True)
        e = (F ** 2 * w).sum(1) / w.sum(1); return _Sampled(np.where(e > 0, 10 * np.log10(np.maximum(e, 1e-300) / 4e-10), -300.), t1, dt, s.xmax)

    def to_formant_burg(s, time_step=None, max_number_of_formants=5, maximum_formant=5500., window_length=.025, pre_emphasis_from=50.):
        sr = 2 * maximum_formant; x = _resample(s.values.mean(0), s.sampling_frequency, sr); x = np.r_[x[:1], x[1:] - np.exp(-2 * np.pi * pre_emphasis_from / sr) * x[:-1]]; dt = time_step or window_length / 4; win = 2 * window_length; n, t1 = _frames(len(x) * (1 / sr), win, dt); late = (s.xmax - len(x) / sr) / 2  # its row of samples stands in the middle of the sound
        size = int(win * sr); first = np.round((t1 + np.arange(n) * dt) * sr - size / 2).astype(int); A = _burg(_cut(x, first, size) * _bell(size), int(2 * max_number_of_formants))
        C = np.zeros((n, A.shape[1], A.shape[1])); C[:, 0] = -A; C[:, np.arange(1, A.shape[1]), np.arange(A.shape[1] - 1)] = 1; z = np.linalg.eigvals(C); z = np.where(abs(z) > 1, 1 / np.conj(z), z); q = np.angle(z) * sr / (2 * np.pi)
        q = np.sort(np.where((q > 50) & (q < sr / 2 - 50), q, np.nan), 1)[:, :int(max_number_of_formants)]; return Formant(q.T, t1 + late, dt, s.xmax)

    def to_spectrogram(s, window_length=.005, maximum_frequency=5000., time_step=.002, frequency_step=20.):  # for pictures: power under a bell window
        x, sr = s.values.mean(0), s.sampling_frequency; win = 2 * window_length; n, t1 = _frames(s.xmax, win, time_step); size = int(win * sr); first = np.round((t1 + np.arange(n) * time_step) * sr - size / 2).astype(int); w = _bell(size)
        N = 2 ** int(np.ceil(np.log2(max(size, sr / frequency_step)))); P = abs(sfft.rfft(_cut(x, first, size) * w, N)) ** 2 / (sr * (w ** 2).sum()); return _Sampled(P[:, :int(np.ceil(min(maximum_frequency, sr / 2) * N / sr))].T, t1, time_step, s.xmax)


def _read(f):
    if str(f).lower().endswith(".wav"):
        from scipy.io import wavfile
        try: sr, v = wavfile.read(str(f)); v = v.T; return (v.astype(float) if v.dtype.kind == "f" else (v.astype(float) - 128) / 128 if v.dtype == np.uint8 else v / float(-np.iinfo(v.dtype).min)), sr
        except ValueError: pass  # a wav of a rarer kind
    import soundfile as sf; v, sr = sf.read(str(f), always_2d=True); return v.T, sr


def _resample(x, a, b):  # exact band-limited change of the sampling rate; the new row of samples stands in the middle of the same stretch of time
    if a == b: return x.copy()
    q = Fraction(b / a).limit_denominator(2000); up, down = q.numerator, q.denominator; n = len(x); k = (n + 400 + down) // down
    while sfft.next_fast_len(k, True) != k: k = sfft.next_fast_len(k, True)
    L = k * down; M = k * up; X = sfft.rfft(x, L); f = np.arange(len(X)) / L; m = int(round(n * b / a)); X = X * np.exp(2j * np.pi * f * ((n - 1) - (m - 1) * a / b) / 2); full, m = m, M // 2 + 1; X = X[:m] if m <= len(X) else np.pad(X, (0, m - len(X))); return sfft.irfft(X, M)[:full] * (M / L)


def _burg(F, order):  # prediction coefficients of every row: 1 + A1 z^-1 + ...
    f, b = F[:, 1:].copy(), F[:, :-1].copy(); A = np.zeros((len(F), 0))
    for _ in range(order):
        k = -2 * (f * b).sum(1) / np.maximum((f ** 2 + b ** 2).sum(1), 1e-30); A = np.c_[A + k[:, None] * A[:, ::-1], k]; f, b = f + k[:, None] * b, b + k[:, None] * f; f, b = f[:, 1:], b[:, :-1]
    return A


# ---------- pulses of the voice

class Pulses:
    def __init__(s, t): s.t = np.asarray(t, float)


def _pulses(snd, p):  # one mark for every vibration: from the strongest swing in the middle of each voiced stretch outwards, to the place most alike one period away
    x, sr = snd.values.mean(0), snd.sampling_frequency; x = x - x.mean(); h = p.selected_array["frequency"]; T = p.xs(); v = np.flatnonzero(np.diff(np.r_[0, h > 0, 0])); out = []; n = len(x); pad = int(.05 * sr) + 8; y = np.pad(x, pad)
    for a, b in zip(v[::2], v[1::2]):
        L, Z = max(T[a] - p.dx / 2, 0), min(T[b - 1] + p.dx / 2, snd.xmax); f = lambda t: float(np.interp(t, T[a:b], h[a:b])); m = (L + Z) / 2; q = .5 / f(m); i, j = max(int((m - q) * sr), 0), min(int((m + q) * sr) + 1, n)
        if j - i < 3: continue
        k = i + int(abs(x[i:j]).argmax()); d = 0.
        if 0 < k < n - 1: e = np.sign(x[k]) * x[k - 1:k + 2]; c = e[0] - 2 * e[1] + e[2]; d = .5 * (e[0] - e[2]) / c if c < 0 else 0.
        start = (k + .5 + d) / sr; marks = [start]
        for way in (-1, 1):
            t = start
            while True:
                per = 1 / f(t); w = max(int(per * sr / 2), 2); c = int(t * sr) + pad; lo, hi = int(.8 * per * sr), int(np.ceil(1.2 * per * sr)) + 1
                if not L <= t + way * per * .8 <= Z + .4 * per and not L - .4 * per <= t + way * per * .8 <= Z: break
                A = y[c - w:c + w + 1]; s0 = c - w + (lo if way > 0 else -hi); S = y[max(s0, 0):max(s0, 0) + 2 * w + 1 + hi - lo]
                if s0 < 0 or len(S) < 2 * w + 1 + hi - lo: break
                S = np.lib.stride_tricks.sliding_window_view(S, 2 * w + 1); g = S @ A / np.sqrt(np.maximum((S ** 2).sum(1) * (A @ A), 1e-30)); k = int(g.argmax()); d = 0.
                if 0 < k < len(g) - 1: e = g[k - 1] - 2 * g[k] + g[k + 1]; d = .5 * (g[k - 1] - g[k + 1]) / e if e < 0 else 0.
                t = t + ((lo if way > 0 else -hi) + k + d) / sr; inside = L <= t <= Z
                if not 0 < t < snd.xmax: break
                if g[k] > (.3 if inside else .7): marks.append(t)
                if not inside: break
        out += sorted(marks)
    t = np.unique(out); keep = []
    for q in t:
        if not keep or q - keep[-1] > .0008: keep.append(q)
    return Pulses(keep)


def _periods(t, least, most, factor): d = np.diff(t); ok = (d >= least) & (d <= most); return d, ok, ok[1:] & ok[:-1] & (np.maximum(d[1:], d[:-1]) <= factor * np.minimum(d[1:], d[:-1]))


def _jitter(t, least, most, factor):
    d, ok, pair = _periods(t, least, most, factor)
    if pair.sum() < 1: return np.nan
    used = np.r_[pair, False] | np.r_[False, pair]; return float(abs(np.diff(d))[pair].mean() / d[used].mean())


def _shimmer(snd, t, least, most, factor, largest):  # size of a vibration = effective value around its mark under a bell window a fifth of a period each way
    x, sr = snd.values.mean(0), snd.sampling_frequency; d, ok, _ = _periods(t, least, most, factor); A = np.full(len(t), np.nan)
    for i in range(1, len(t) - 1):
        l, r = d[i - 1], d[i]
        if not (ok[i - 1] and ok[i] and max(l, r) <= factor * min(l, r)): continue
        l, r = .2 * l, .2 * r; a, b = max(int((t[i] - l) * sr), 0), min(int((t[i] + r) * sr) + 1, len(x)); u = (np.arange(a, b) + .5) / sr - t[i]; w = (.5 + .5 * np.cos(np.pi * np.clip(np.where(u < 0, u / l, u / r), -1, 1))) ** 2; A[i] = np.sqrt((x[a:b] ** 2 * w).sum() / w.sum())
    a, b = A[:-1], A[1:]; k = (a == a) & (b == b) & (np.fmax(a, b) <= largest * np.fmin(a, b)) & (a > 0) & (b > 0); return float(abs(a - b)[k].mean() / np.nanmean(A)) if k.sum() else np.nan


# ---------- melody and tempo changed: TD-PSOLA

class Tier:  # points (time, value): straight lines between them, level outside
    def __init__(s, t=(), v=()): s.t, s.v = list(t), list(v)
    def add(s, t, v):
        if s.t and t <= s.t[-1]:
            i = int(np.searchsorted(s.t, t))
            if i < len(s.t) and s.t[i] == t: return  # one point at one time: the first one stays
            s.t.insert(i, t); s.v.insert(i, v)
        else: s.t.append(t); s.v.append(v)
    def at(s, t): return np.interp(t, s.t, s.v)


class PitchTier(Tier): pass
class DurationTier(Tier): pass


class Manipulation:
    def __init__(s, snd, dt, floor, ceiling): s.sound = snd; p = snd.to_pitch_ac(time_step=dt, pitch_floor=floor, pitch_ceiling=ceiling); h = p.selected_array["frequency"]; s.pulses = _pulses(snd, p); s.pitch = PitchTier(p.xs()[h > 0], h[h > 0]); s.duration = DurationTier()
    def resynthesis(s): return Sound(np.stack([psola(v, s.sound.sampling_frequency, s.pulses.t, s.pitch, s.duration) for v in s.sound.values]), s.sound.sampling_frequency)


def _between(x, sr, a, b, n, tempo):  # the stretch a..b (samples) made n samples long; its first and last moments stay as they are
    m = b - a; g = lambda i, k: _cut(x, np.array([i]), k)[0]; first = g(a, n)
    if n < 3: return first
    if abs(n - m) < .012 * sr or n < .03 * sr: y = first
    else:  # WSOLA: pieces of 20 ms, each from the place near the wanted one which goes on best from the piece before it
        h = int(.01 * sr); near = int(.005 * sr); w = np.hanning(2 * h + 1)[:-1]; y, e = np.zeros(n + 3 * h), np.zeros(n + 3 * h); y[:h] = g(a, h); e[:h] = 1 - w[:h]; y[:h] *= e[:h]; p = a; k = 0  # `first` fades into the first piece
        while k < n:
            y[k:k + 2 * h] += g(p, 2 * h) * w; e[k:k + 2 * h] += w; k += h; to = a + int(tempo(min(k, n) / n) * m); go = g(p + h, h); lo = min(max(to - near, a), max(b - h, a)); S = np.lib.stride_tricks.sliding_window_view(g(lo, h + 2 * near), h); c = S @ go / np.sqrt(np.maximum((S ** 2).sum(1), 1e-12)); p = lo + int(c.argmax())
        y = y[:n] / np.maximum(e[:n], .1)
    last = g(b - n, n); f = min(int(.005 * sr), n // 2)
    if n == m and y is first: return first
    lo, hi = (0, n - 2 * f) if y is first else (max(n - int(.02 * sr), 0), n - 2 * f)  # go over to the copy counted from the end where it is quietest
    if hi <= lo: k = max((n - 2 * f) // 2, 0)
    else: q = np.cumsum(np.r_[0, y ** 2 + last ** 2 + 4 * (y - last) ** 2]); q = q[2 * f:] - q[:-2 * f]; k = lo + int(q[lo:hi + 1].argmin())
    r = np.clip((np.arange(n) - k) / max(2 * f, 1), 0, 1); return y * (1 - r) + last * r


def psola(x, sr, marks, pitch, duration=None):
    """x said again with the melody of `pitch` and the lengths of `duration` (both in the time of x). Around every new pulse stands a piece of x cut around the nearest old pulse, under a bell as wide as the
    shorter of the old and the new period on each side; where nothing changes the pieces add up to x itself. Stretches without voice are copied, and stretched by WSOLA where the tempo changes."""
    x = np.asarray(x, float); dur = len(x) / sr; N = len(x)
    if duration and len(duration.t): u = np.unique(np.clip(np.r_[np.arange(0, dur, .0005), dur, duration.t], 0, dur)); v = np.maximum(duration.at(u), 1e-3); U = np.r_[0, np.cumsum(np.diff(u) * (v[1:] + v[:-1]) / 2)]; to, fro = lambda t: np.interp(t, u, U), lambda t: np.interp(t, U, u); N = int(round(U[-1] * sr)); same = np.ptp(v) < 1e-9 and abs(v[0] - 1) < 1e-9
    else: to = fro = lambda t: t; same = True
    if not len(pitch.t) and same: return x.copy()
    marks = np.asarray(marks, float); runs = [m for m in np.split(marks, np.flatnonzero(np.diff(marks) > MAXT) + 1) if len(m) > 2] if len(pitch.t) else []; out = np.zeros(N + 2); edge = []  # edge: what the stretches between have to join
    half = lambda d, w: np.where(d < w, .5 + .5 * np.cos(np.pi * np.minimum(d / max(w, 1e-9), 1)), 0.)
    def put(src, dst, l, r):  # one piece: the old moment src comes to the new moment dst; the left and right widths in samples
        c, o = src * sr - .5, int(round(dst * sr - .5)); i = np.arange(-int(l) - 1, int(r) + 2); s0 = int(round(c)); w = np.where(i < 0, half(-i, l), half(i, r)); k = (o + i >= 0) & (o + i < N) & (s0 + i >= 0) & (s0 + i < len(x)); out[o + i[k]] += x[s0 + i[k]] * w[k]; return s0, o
    for m in runs:
        A, Z = float(to(m[0])), float(to(m[-1])); t = [A]; ins, end = to, Z
        while True:
            p = 1 / pitch.at(fro(t[-1])); p = 1 / pitch.at(fro(t[-1] + p / 2)); q = t[-1] + p
            if q > Z + p / 2: break
            t.append(q)
        t = np.array(t); src = fro(t); i = np.searchsorted(m, src).clip(1, len(m) - 1); i = i - (src - m[i - 1] < m[i] - src); i[0] = 0
        if len(t) > 1: i[-1] = len(m) - 1
        o = np.round(t * sr - .5); s = np.round(m * sr - .5); dt_, ds = np.diff(o), np.diff(s); first = last = None
        for k, j in enumerate(i):
            l = min(dt_[k - 1] if k else 1e9, ds[j - 1] if j else ds[0]); r = min(dt_[k] if k < len(t) - 1 else 1e9, ds[j] if j < len(m) - 1 else ds[-1])
            a = put(m[j], t[k], l, r); first = first or (*a, l); last = (*a, r)
        edge.append((first, last))
    joins = [((0, 0, 0.), edge[0][0] if edge else (len(x), N, 0.)), *((a[1], b[0]) for a, b in zip(edge, edge[1:])), *([(edge[-1][1], (len(x), N, 0.))] if edge else [])]
    for (sa, oa, r), (sb, ob, l) in joins:
        n = ob - oa
        if n < 1: continue
        A, Z = to(sa / sr), to(sb / sr); z = _between(x, sr, sa, sb, n, lambda q: (fro(A + q * (Z - A)) * sr - sa) / max(sb - sa, 1)); i = np.arange(n); out[oa:ob] += z * np.clip((1 - half(i, r)) * 1. - (half(n - i, l) if l else 0), 0, 1)
    return out[:N]


def change_gender(snd, floor, ceiling, formants=1., median=0., spread=1., tempo=1.):
    """Timbre moved by resampling, melody and length put back by PSOLA. median 0 = as it was."""
    r, sr = float(formants), snd.sampling_frequency; p = snd.to_pitch_ac(pitch_floor=floor, pitch_ceiling=ceiling); h = p.selected_array["frequency"]; k = h > 0
    if not k.any(): return Sound(snd.values.copy(), sr)
    med = float(np.median(h[k])); new = median or med; hz = h[k] * new / med; hz = new + (hz - new) * spread; marks = _pulses(snd, p).t; y = [_resample(v, sr, sr / r) for v in snd.values] if r != 1 else snd.values; q = len(y[0]) / len(snd.values[0])
    d = DurationTier([0.], [tempo / q]) if abs(tempo / q - 1) > 1e-9 else None; return Sound(np.stack([psola(v, sr, marks * q, PitchTier(p.xs()[k] * q, hz), d) for v in y]), sr)


def call(what, command=None, *a):
    """The few commands of the old interface which our scripts use, by their old names."""
    if isinstance(what, str): command, what = what, []
    o = [Sound(q.values, q.sampling_frequency) if hasattr(q, "sampling_frequency") and not isinstance(q, Sound) else q for q in (what if isinstance(what, (list, tuple)) else [what])]; kind = lambda c: next((q for q in o if isinstance(q, c)), None); s, p, m, pp, pt, dt = (kind(c) for c in (Sound, Pitch, Manipulation, Pulses, PitchTier, DurationTier)); tier = pt or dt
    if command == "Create PitchTier": return PitchTier()
    if command == "Create DurationTier": return DurationTier()
    if command == "Add point": return tier.add(float(a[0]), float(a[1]))
    if command == "Get number of points": return len((pp or tier).t)
    if command == "Get time from index": t = (pp or tier).t; return float(t[a[0] - 1]) if 0 < a[0] <= len(t) else np.nan
    if command == "Get value at index": return float(tier.v[a[0] - 1]) if 0 < a[0] <= len(tier.v) else np.nan
    if command == "Get value at time" and tier: return float(tier.at(a[0])) if len(tier.t) else np.nan
    if command == "To Manipulation": return Manipulation(s, *a)
    if command == "Extract pitch tier": return PitchTier(m.pitch.t, m.pitch.v)
    if command == "Replace pitch tier": m.pitch = PitchTier(pt.t, pt.v); return
    if command == "Replace duration tier": m.duration = DurationTier(dt.t, dt.v); return
    if command == "Get resynthesis (overlap-add)": return m.resynthesis()
    if command == "To PointProcess (cc)": return _pulses(s, p)
    if command == "To PointProcess (periodic, cc)": return _pulses(s, s.to_pitch_ac(pitch_floor=a[0], pitch_ceiling=a[1]))
    if command == "Get jitter (local)": t = pp.t if a[1] <= a[0] else pp.t[(pp.t >= a[0]) & (pp.t <= a[1])]; return _jitter(t, *a[2:5])
    if command == "Get shimmer (local)": t = pp.t if a[1] <= a[0] else pp.t[(pp.t >= a[0]) & (pp.t <= a[1])]; return _shimmer(s, t, *a[2:6])
    if command == "Change gender": return change_gender(s, *a)
    raise VoiceError(f"not made here: {command}")
