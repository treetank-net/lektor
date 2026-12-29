"""Our own repair of the generated voice (the owner's idea, 2026-12-29 18:58: sinusoids shaped by the sample). Usage: (venv/od) x BENCH -> out/repair/{her,her8,raw,mid,own,own_her8}/N.wav, 48 kHz
Learned ONLY from the actress's own lines (Dulska, about 15 min, the five test lines and the sample left out): from what a moment sounds like under 5.5 kHz -> how loud each band from 5.5 to 16 kHz is, and how much of it is tone rather than hiss.
Made: sinusoids at the multiples of the pitch, in step with the voice's own pulses, plus hiss that breathes with them; their loudness from the model. 5.5-7.5 kHz is only lifted, above 7.5 kHz is new.
Checks: loudness error on lines never seen (dB, lower is better) against always giving the average; the same repair on HER line cut at 8 kHz, where the truth is known."""
import json, subprocess, sys, time
import numpy as np, parselmouth as P, soundfile as sf, torch
from parselmouth.praat import call
from scipy.signal import fftconvolve
from scipy.fft import next_fast_len
from robot_actress import B, C, F, LINES, SAMPLE
t0 = time.time(); O = B / "out/repair"; R = 48000; H = 480; N = 2048; WIN = np.hanning(1440); FQ = np.fft.rfftfreq(N, 1 / R); LO = np.geomspace(100, 5500, 25); HI = np.array([5500, 6250, 7000, 8000, 9000, 10000, 11000, 12000, 13500, 16000.]); MID = np.sqrt(HI[1:] * HI[:-1])
db = lambda p: 10 * np.log10(np.maximum(p, 1e-10)); src = {}


def play(a):
    if a not in src: src[a] = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(C.parent / f"dulska/{F['dulska'][a]}.mp3"), "-ac", "1", "-ar", str(R), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    return src[a]
def smooth(v, n): return np.maximum(fftconvolve(v, np.ones(n) / n, "same"), 0)
def level(x): x = np.asarray(x, float); e = np.sqrt(smooth(x ** 2, 2400)); return x * 10 ** (-24 / 20) / np.sqrt((x[e > e.max() * .1] ** 2).mean())
def frames(x): x = np.pad(x, 720); n = (len(x) - 1440) // H + 1; return np.lib.stride_tricks.sliding_window_view(x, 1440)[::H][:n]
def power(x): return abs(np.fft.rfft(frames(x) * WIN, N)) ** 2 / (WIN ** 2).sum()
def bands(S, E): return np.stack([db(S[:, (FQ >= a) & (FQ < max(b, a + 24))].mean(1)) for a, b in zip(E, E[1:])], 1)
def around(X, k=3): X = np.pad(X, ((k, k), (0, 0)), "edge"); return np.concatenate([X[i:len(X) - 2 * k + i] for i in range(2 * k + 1)], 1)
def pulses(x):
    s = P.Sound(x, float(R)); p = s.to_pitch(.01, 100, 600); q = call([s, p], "To PointProcess (cc)"); n = call(q, "Get number of points"); f = np.nan_to_num(p.selected_array["frequency"]); return np.array([call(q, "Get time from index", i + 1) for i in range(n)]), np.interp(np.arange(len(x) // H + 1) * .01, p.xs(), f, 0, 0)
def band(x, a, b): n = next_fast_len(len(x)); X = np.fft.rfft(x, n); q = np.fft.rfftfreq(n, 1 / R); return np.fft.irfft(X * ((q >= a) & (q < b)), n)[:len(x)]
def tone(x, f0):
    """Share of tone in 5.5-12 kHz per 10 ms: how well the band's loudness ripple repeats after one pitch period (0-1)."""
    e = band(x, 5500, 12000) ** 2; e = np.convolve(e, np.hanning(25) / 12, "same"); out = np.zeros(len(f0))
    for i, f in enumerate(f0):
        if f > 0:
            L = int(R / f); c = i * H; a = e[max(c - L, 0):c + L]; b = e[max(c - L, 0) + L:c + 2 * L]; n = min(len(a), len(b))
            if n > L: a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean(); out[i] = np.clip((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-20), 0, 1)
    return out


def collect():
    U = [u for u in json.load(open(C / "unclear.json")) if u["who"] == "DULSKA" and not any(u["act"] == a and abs(u["t0"] - t) < .2 for a, t, *_ in LINES + SAMPLE) and u["t1"] - u["t0"] > .8]; X, Y, G = [], [], []
    for i, u in enumerate(U):
        x = level(play(u["act"])[int((u["t0"] - .03) * R):int((u["t1"] + .03) * R)]); S = power(x); f = pulses(x)[1]; r = tone(x, f); n = min(len(S), len(r)); L = bands(S, LO)[:n]; k = L.max(1) > L.max() - 45; X.append(around(L)[k]); Y.append(np.c_[bands(S, HI)[:n], 20 * r[:n]][k]); G += [i % 8 == 0] * int(k.sum())
    O.mkdir(parents=True, exist_ok=True); np.savez(O / "her.npz", X=np.concatenate(X).astype("f4"), Y=np.concatenate(Y).astype("f4"), G=np.array(G))


def learn():
    if not (O / "her.npz").exists(): collect()
    Z = np.load(O / "her.npz"); X, Y, G = Z["X"], Z["Y"], Z["G"]; print("features ready %.0f s" % (time.time() - t0), flush=True); m, s, my = X[~G].mean(0), X[~G].std(0), Y[~G].mean(0); T = lambda a: torch.tensor(a, dtype=torch.float32); a, b, c, d = T((X[~G] - m) / s), T(Y[~G] - my), T((X[G] - m) / s), T(Y[G] - my)
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(.3), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Dropout(.3), torch.nn.Linear(256, b.shape[1])); o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); best = (9e9, None)
    for ep in range(15):
        net.train()
        for j in torch.randperm(len(a)).split(1024): l = (net(a[j]) - b[j]).abs().mean(); o.zero_grad(); l.backward(); o.step()
        net.eval(); e = (net(c) - d).abs().mean().item()
        if e < best[0]: best = (e, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); q = lambda e: e.abs().mean(0).detach().numpy().round(1).tolist(); print(len(X), "moments | error on unseen lines, dB per band from 5.5 kHz (last: tone share x20): model", q(net(c) - d), "| always the average", q(d)); return net, m, s, my


def repair(x, M, shift=0.):
    """shift: what to add to the low bands so that the generator's average equals hers."""
    net, m, s, my = M; S = power(x); L = bands(S, LO); t, f0 = pulses(x)
    with torch.no_grad(): y = net(torch.tensor((around(L + shift) - m) / s, dtype=torch.float32)).numpy() + my
    want, r = y[:, :-1], np.clip(y[:, -1] / 20, 0, 1); quiet = np.maximum(L.max() - 45 - L.max(1), 0)[:, None]; want = want - 2 * quiet; r = np.where(np.interp(np.arange(len(r)), np.arange(len(f0)), f0) > 0, np.sqrt(r), 0)
    n = len(x); imp = np.zeros(n); p = t[np.r_[True, np.diff(t) > .001]] if len(t) else t; rng = np.random.default_rng(0); noise = rng.standard_normal(n); swell = np.ones(n)
    for a, b in zip(p, p[1:]):
        if b - a < .012:
            i, j = int(a * R), min(int(b * R), n); k = np.arange(j - i) / max(j - i, 1); swell[i:j] = 1 + .8 * np.cos(2 * np.pi * k); K = np.arange(np.ceil(5500 * (b - a)), 16000 * (b - a)); u = (np.arange(i, j) / R - a) / (b - a); imp[i:j] = np.cos(2 * np.pi * np.outer(K, u)).sum(0)
    noise *= swell; unit = lambda v: v / np.sqrt(smooth(band(v, 5500, 16000) ** 2, 1440) + 1e-6)
    at = np.arange(n) / H; mix = np.interp(at, np.arange(len(r)), r); v = unit(imp) * np.sqrt(mix) + unit(noise) * np.sqrt(1 - mix); V = np.fft.rfft(frames(v) * WIN, N); X = np.fft.rfft(frames(x) * WIN, N); e = bands(abs(V) ** 2 / (WIN ** 2).sum(), HI); h = bands(S, HI); out = np.zeros(n + 1440 + N); w2 = np.zeros(len(out)); cross = np.clip((FQ - 7000) / 1000, 0, 1); lift = np.clip((FQ - 5000) / 700, 0, 1)
    for i in range(len(V)):
        g = np.interp(FQ, MID, want[i] - e[i]) - np.maximum(FQ - 16000, 0) / 50 ; u = np.interp(FQ, MID, np.clip(want[i] - h[i], 0, 12)) * lift; Z = X[i] * 10 ** (u / 20) * np.sqrt(1 - cross) + V[i] * 10 ** (g / 20) * np.sqrt(cross); z = np.fft.irfft(Z, N)[:1440]; out[i * H:i * H + 1440] += z * WIN; w2[i * H:i * H + 1440] += WIN ** 2
    return (out / np.maximum(w2, .1))[720:720 + n]


if __name__ == "__main__":
    import scipy.signal as ss
    torch.set_num_threads(4); cp = B / "out/repair"; up = lambda n: ss.resample_poly(sf.read(B / ("out/robot_actress/out3/0-1.wav" if n == 0 else f"out/robot_actress/out2/{n}.wav"))[0], 2, 1); her = {n: level(play(a)[int((t - .03) * R):int((next(u["t1"] for u in json.load(open(C / "unclear.json")) if u["act"] == a and u["who"] == "DULSKA" and abs(u["t0"] - t) < .2) + .03) * R)]) for n, (a, t, _) in enumerate(LINES)}; raw = {n: level(up(n)) for n in range(5)}
    M = learn(); print("learned after %.0f s" % (time.time() - t0)); loud = lambda x: (lambda L: L[L.max(1) > L.max() - 30])(bands(power(x), LO)); mean = lambda D, s=None: np.mean([loud(v).mean(0) for n, v in D.items() if n != s], 0); out = {k: {} for k in ("her", "her8", "raw", "own", "own_her8")}; hi = lambda x: bands(power(x), HI)[(lambda L: L.max(1) > L.max() - 30)(bands(power(x), LO))].mean(0)
    allher = mean(her); cut8 = lambda x: ss.sosfiltfilt(ss.butter(10, 7800, fs=R, output="sos"), x)
    for n in range(5):
        h8 = cut8(her[n]); out["her"][n], out["her8"][n], out["raw"][n], out["own"][n], out["own_her8"][n] = her[n], h8, raw[n], repair(raw[n], M, np.clip(allher - mean(raw, n), -8, 8)), repair(h8, M); print(n + 1, "levels in dB, 5.5-16 kHz:", " | ".join(f"{k} {hi(out[k][n]).round().astype(int).tolist()}" for k in out))
    for k, D in out.items():
        (O / k).mkdir(parents=True, exist_ok=True)
        for n, v in D.items(): sf.write(O / k / f"{n}.wav", v, R, subtype="FLOAT")
    print("all in %.0f s" % (time.time() - t0))
