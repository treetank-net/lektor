"""Clone against actress where the owner found it fair (lines 1 re-timed, 2, 3, 5), with spectrograms. Usage: (venv/od) x BENCH -> listen/robot_aktorka2
Line 1 was made again as "Hanka! Idź ...", because the clone had run the first two words together (of three takes the one whose pause is closest to hers).
Versions: her / the clone with her melody and timing / HER with the clone's melody and timing (same tool, another melody: if this sounds bad, the tool is to blame) / the clone with the missing highs given back.
Timing letter by letter, by forced alignment of both voices (printed: how far the letters are from hers afterwards, ms, middle and 90 %). Highs: gain per third of an octave above 3 kHz = mean difference actress minus clone on the OTHER lines, at most 20 dB, so the line itself is never used.
Pictures: 0-12 kHz, same scale; the third = clone minus actress after matching in time (blue = the clone has less, red = more)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robot_melody import *
D = B / "listen/robot_aktorka2"; USE = [0, 1, 2, 4]; PICK = 1; TH = [(a, a * 2 ** (1 / 3)) for a in 3000 * 2 ** (np.arange(6) / 3)]
feat = lambda v: (lambda Z: (Z - Z.mean(0)) / (Z.std(0) + 1e-6))(np.maximum(bands(spec(v), E40), -60))


ROM = str.maketrans("ąćęłńóśźż", "acelnoszz")
def letters(x, text, _m={}):
    """Start of every letter and end of every word, s, by forced alignment (MMS_FA): the same text gives the same number of points in both voices."""
    import torch, torchaudio
    if not _m: b = torchaudio.pipelines.MMS_FA; _m.update(m=b.get_model(with_star=False).eval(), t=b.get_tokenizer(), a=b.get_aligner())
    w = ["".join(c for c in q.lower().translate(ROM) if c.isalpha()) for q in text.split()]; v = torchaudio.functional.resample(torch.tensor(x, dtype=torch.float32)[None], SR, 16000)
    with torch.inference_mode(): e, _ = _m["m"](v); S = _m["a"](e[0], _m["t"](w))
    k = len(x) / SR / e.shape[1]; db = 10 * np.log10(spec(x).sum(1) + 1e-9); th = db.max() - 32; out = []
    for i, q in enumerate(S):
        t = [s.start * k for s in q]; lo = S[i - 1][-1].end * k if i else 0; hi = S[i + 1][0].start * k if i + 1 < len(S) else len(x) / SR; j = int(t[0] * 100); n = int(q[-1].end * k * 100)
        while j > lo * 100 + 1 and j > 0 and db[j - 1] > th: j -= 1
        while n < min(hi * 100 - 1, len(db) - 1) and db[n] > th: n += 1
        out.append([min(t[0], j * .01), *t[1:], max(n * .01, t[-1] + .02)])
    return out


def onto(x, y, text):
    """x with the timing, letter by letter, and the melody of y. Pauses are cut or filled with silence to hers before anything is stretched."""
    A, Z = letters(x, text), letters(y, text); f = lambda v: v * np.r_[np.linspace(0, 1, 96), np.ones(max(len(v) - 192, 0)), np.linspace(1, 0, 96)][:len(v)] if len(v) > 192 else v; c = lambda a, b: x[max(int(a * SR), 0):int(b * SR)]
    def fit(v, n): n = int(n); return np.r_[v[:n // 2], v[len(v) - (n - n // 2):]] if len(v) >= n else np.r_[v[:len(v) // 2], np.zeros(n - len(v)), v[len(v) // 2:]]
    joints = []; parts, a, b, pos = [f(fit(c(0, A[0][0]), Z[0][0] * SR))], [0.], [0.], 0.; pos = len(parts[0]) / SR
    for i, (p, q) in enumerate(zip(A, Z)):
        last = i + 1 == len(A); a += [pos + u - p[0] for u in p]; b += list(q); parts.append(c(p[0], p[-1])); pos += len(parts[-1]) / SR; g = (len(y) / SR if last else Z[i + 1][0]) - q[-1]; own = c(p[-1], len(x) / SR if last else A[i + 1][0]); glue = g > .09 or last; joints += [pos, pos + g] if glue else []; parts.append(fit(own, g * SR) if glue else own); pos += len(parts[-1]) / SR
    v = np.concatenate(parts)
    for t in joints:  # no hard edge where a pause was cut or filled
        i = int(t * SR); e = 1 - .5 * (1 + np.cos(np.linspace(-np.pi, np.pi, 384))); r = slice(max(i - 192, 0), min(i + 192, len(v))); v[r] = v[r] * e[r.start - (i - 192):][:r.stop - r.start]
    a, b = np.r_[a, pos], np.r_[b, len(y) / SR]; k = np.r_[True, np.diff(a) > .012]; a, b = a[k], np.maximum.accumulate(b[k])
    m = call(P.Sound(v, float(SR)), "To Manipulation", .01, 75, 600); T, F = pitch(y); d = call("Create DurationTier", "d", 0, len(v) / SR); tier = call("Create PitchTier", "p", 0, len(v) / SR)
    for u, w, r, s in zip(a, a[1:], b, b[1:]): r = float(np.clip((s - r) / (w - u), .25, 4)); call(d, "Add point", float(u + .001), r); call(d, "Add point", float(w - .001), r)
    for t in np.arange(0, a[-1], .01): call(tier, "Add point", float(t), float(np.interp(np.interp(t, a, b), T, F)))
    call([tier, m], "Replace pitch tier"); call([d, m], "Replace duration tier"); z = level(call(m, "Get resynthesis (overlap-add)").values[0]); z = z[:len(y)] if len(z) >= len(y) else np.r_[z, np.zeros(len(y) - len(z))]
    e = abs(np.concatenate(letters(z, text)) - np.concatenate(Z)); return z, (int(np.median(e) * 1000), int(np.percentile(e, 90) * 1000))
def gain(X, Y): p = dtw(feat(X), feat(Y)); a, b = spec(X)[p[:, 0]], spec(Y)[p[:, 1]]; k = b.sum(1) > np.percentile(b.sum(1), 30); return (bands(b[k].mean(0)[None], TH) - bands(a[k].mean(0)[None], TH))[0]
def bright(x, g):
    F = np.fft.rfft(x); q = np.fft.rfftfreq(len(x), 1 / SR); c = [np.sqrt(a * b) for a, b in TH]; return level(np.fft.irfft(F * 10 ** (np.interp(np.log(np.maximum(q, 1)), np.log([2500, *c]), [0, *np.clip(g, 0, 20)]) / 20), len(x)))


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True); Y = {n: level(cut(*LINES[n][:2])[1]) for n in range(5)}; X = {n: level(sf.read(W / ("out3/0-%d.wav" % PICK if n == 0 else f"out2/{n}.wav"))[0]) for n in range(5)}; G = {n: gain(X[n], Y[n]) for n in range(5)}; h = ""
    print("gain wanted per line, dB at", [round(np.sqrt(a * b) / 1000, 1) for a, b in TH], "kHz", {n + 1: g.round().astype(int).tolist() for n, g in G.items()})
    for n in USE:
        y, x = Y[n], X[n]; z, off = onto(x, y, LINES[n][2]); w, off2 = onto(y, x, LINES[n][2]); g = np.mean([G[m] for m in G if m != n], 0); b = bright(z, g); V = (("aktorka", "aktorka", y), ("robot", "robot z jej melodią i tempem", z), ("odwrotnie", "aktorka z melodią i tempem robota", w), ("gora", "robot z jej melodią i oddanymi wysokimi tonami", b))
        for k, _, v in V: sf.write(D / f"{n + 1}-{k}.wav", v, SR)
        p = np.c_[np.arange(min(len(z), len(y)) // 240)] * [1, 1]; lg = lambda v: 10 * np.log10(spec(v) + 1e-6); A, C, Q = lg(y), lg(z), lg(b); fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True); ext = lambda m: [0, m * .01, 0, 12]
        for a, S, t in ((ax[0], A, "aktorka"), (ax[1], C, "robot z jej melodią")): a.imshow(S.T, origin="lower", aspect="auto", extent=ext(len(S)), cmap="magma", vmin=A.max() - 75, vmax=A.max()); a.set_title(t, loc="left")
        d = np.full(A.shape, np.nan); d[p[:, 1]] = np.maximum(C[p[:, 0]], A.max() - 70) - np.maximum(A[p[:, 1]], A.max() - 70); ker = np.ones(9) / 9; d = np.array([np.convolve(r, ker, "same") for r in d]); m = ax[2].imshow(d.T, origin="lower", aspect="auto", extent=ext(len(A)), cmap="RdBu_r", vmin=-25, vmax=25); ax[2].set_title("różnica: niebieskie = robotowi brakuje, czerwone = ma za dużo", loc="left"); ax[2].set_xlabel("sekundy"); [a.set_ylabel("kHz") for a in ax]; fig.tight_layout(); fig.savefig(D / f"{n + 1}.png", dpi=90); plt.close(fig)
        dev = [np.nanmean(d[:, int(a / SR * 720):int(c / SR * 720)]) for a, c in BANDS]; print(n + 1, "timing left, ms: clone", off, "her", off2, "| clone minus actress", np.round(dev, 0).astype(int).tolist(), "| after giving back 6-8, 8-11:", (bands(spec(b)[dtw(feat(b), feat(y))[:, 0]].mean(0)[None], BANDS) - bands(spec(y).mean(0)[None], BANDS))[0][-2:].round(0).tolist())
        h += f"<h2>{n + 1}. {LINES[n][2]}</h2>" + "".join(f"<p>{t}</p><audio controls preload='none' src='{n + 1}-{k}.wav'></audio>" for k, t, _ in V) + f"<img src='{n + 1}.png' alt='Spektrogramy kwestii {n + 1}: aktorka, robot i różnica'>"
    (D / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot i aktorka 2</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:48px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio,img{{width:100%}}img{{margin-top:16px}}</style><h1>Robot i aktorka, z obrazem dźwięku</h1><p>Jeśli „aktorka z melodią robota” brzmi źle, winne jest nakładanie melodii. Jeśli dobrze, wada jest w głosie robota.</p>{h}""")
