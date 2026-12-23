"""Dub build v2 (2026-12-23), from the owner's ratings: Edge's own melody, Edge's pauses cut to the actor's, a line end that
dies away like a human's, source slowed before VC, several takes, Whisper drops takes that lose words, then the take
closest to the source's melody wins.
(venv/od) build_v2.py prep BENCH_DIR | (jmpc) vc_variants.py + stt_score.py | (venv/od) build_v2.py pick BENCH_DIR"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import resynth_full  # noqa: E402
from pitch_track import track  # noqa: E402
B = Path(sys.argv[2]).expanduser()
L, K, SR = B / "learn/v2", B / "out/film/word-prosody-corpus", 24000
LINES = [5, 6, 7, 10, 20, 27, 32, 38, 42, 48, 52, 54, 57, 59]
SLOW, TAKES, PAD = 1.35, 6, 0.3
QTEXT = {}  # line: punctuation variant that makes Edge ask


def rd(p):
    s = parselmouth.Sound(str(p))
    return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)


def snd(x):
    return parselmouth.Sound(np.clip(x, -0.99, 0.99), SR)


def env(x, w=0.02, h=0.005):
    w, h = int(w * SR), int(h * SR)
    e = np.array([10 * np.log10(np.mean(x[i:i + w] ** 2) + 1e-12) for i in range(0, max(len(x) - w, 1), h)])
    return e - e.max()


def pauses(x, words, en, tempo=1.0):
    """Shorten Edge's silences at word boundaries to the actor's pause at the same place in the line (0.05 s if none).
    tempo: the factor applied afterwards, so that the pause ends up right after it."""
    gaps = [((en[k][2] - en[0][1]) / (en[-1][2] - en[0][1]), en[k + 1][1] - en[k][2]) for k in range(len(en) - 1)
            if en[k + 1][1] - en[k][2] > 0.06]
    e, cuts, log = env(x), [], []
    t0, t1 = words[0][1], words[-1][2]
    for a, b in zip(words, words[1:]):
        lo, hi = int((a[2] - 0.12) / 0.005), int((b[1] + 0.08) / 0.005)
        q = np.where(e[max(lo, 0):hi] < -38)[0] + max(lo, 0)
        if len(q) < 10:
            continue
        run = max(np.split(q, np.where(np.diff(q) > 1)[0] + 1), key=len)
        s0, s1 = run[0] * 0.005 + 0.01, run[-1] * 0.005 + 0.01
        near = [g for p, g in gaps if abs(p - (a[2] - t0) / (t1 - t0)) < 0.25]
        new = b[0][:1].isupper() and b[0].strip(",.!?") not in ("Barbaro", "Barbara", "Dżoni")  # a new sentence
        want = max(max(near, default=0.05), 0.15 if new else 0.05) / tempo
        if s1 - s0 > want + 0.03:
            m = (s0 + s1) / 2
            c = s1 - s0 - want
            cuts.append((m - c / 2, m + c / 2))
            log.append((a[0], round(s1 - s0, 2), round(want, 2)))
    for a, b in reversed(cuts):
        i, j, f = int(a * SR), int(b * SR), int(0.005 * SR)
        r = np.linspace(0, 1, f)
        x = np.r_[x[:i - f], x[i - f:i] * (1 - r) + x[j - f:j] * r, x[j:]]
    return x, log


def text_is_question(i, E):
    return E != K and i != 7  # 7 is rhetorical


def question(x):
    """A question Edge does not raise at the end ("..., dobra?") gets +8 st over its last 0.2 s."""
    from prosody_transfer import f0_track
    from word_prosody import final_move
    s = snd(x)
    m = final_move(s, f0_track)
    if m is not None and m > 1:
        return x, None
    end = np.where(env(x) > -30)[0][-1] * 0.005 + 0.01
    print("   question raised at the end, was", m)
    return resynth_full(s, lambda t, o: o * 2 ** (8 / 12 * np.clip((t - end + 0.2) / 0.17, 0, 1)), [(0, 1.0), (s.duration, 1.0)]).values[0].copy(), m


def ending(x):
    """A voiced line end that stops dead gets its last 90 ms stretched and a -25 dB fall over ~0.24 s (human median
    0.285 s from -10 to -35 dB, ours 0.035)."""
    e = env(x)
    a, b = np.where(e > -10)[0][-1], np.where(e > -35)[0][-1]
    if (b - a) * 0.005 > 0.15:
        return x, None
    end = min(b * 0.005 + 0.01, len(x) / SR)
    s = snd(x[:int(end * SR)])
    t, hz, _ = track(s)
    if (hz[t > end - 0.08] > 0).mean() < 0.5:  # voiceless end (ś, sz): leave it
        return x, None
    y = resynth_full(s, lambda q, o: o, [(0, 1.0), (end - 0.09, 1.0), (end - 0.086, 2.6), (end, 2.6)]).values[0].copy()
    n = min(int(0.24 * SR), len(y) // 2)
    y[-n:] *= 10 ** (np.linspace(0, -30, n) / 20) * np.r_[np.ones(n - 240), np.linspace(1, 0, 240)]
    return y, (round((b - a) * 0.005, 3), round(float(len(y) / SR - end), 2))


def edge():
    """(venv/edge) The questions, spoken by Edge without the trailing word."""
    import asyncio
    from word_prosody import edge_words
    (L / "edge").mkdir(parents=True, exist_ok=True)
    say = json.load(open(K / "length.json"))
    voice = {str(l["id"]): l["voice"] for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
    for i in LINES:
        t = QTEXT.get(i, say[str(i)]["say"])
        if t.endswith("?"):
            w = asyncio.run(edge_words(t, voice[str(i)], L / f"edge/{i:04d}-edge.mp3"))
            (L / f"edge/{i:04d}-edge.json").write_text(json.dumps(w, ensure_ascii=False))
            print(i, t)


def prep():
    from word_prosody import load_edge
    for d in ("src", "ref"):
        (L / "vc-in" / d).mkdir(parents=True, exist_ok=True)
    en = json.load(open(B / "out/film/word-prosody/en_words.json"))
    items, text = [], {}
    for i in LINES:
        # questions come from a plain synthesis: the trailing "tak" (keeps a falling end voiced) kills Edge's rise
        E = L / "edge" if (L / f"edge/{i:04d}-edge.mp3").exists() else K
        words = json.load(open(E / f"{i:04d}-edge.json"))
        x = load_edge(E, i)
        x = (x.convert_to_mono() if x.n_channels > 1 else x).resample(SR).values[0]
        want = rd(K / f"{i:04d}-dirg.wav").values[0]
        sp = lambda z: np.ptp(np.where(np.abs(z) > 1e-2 * np.abs(z).max())[0]) / SR
        q, x0 = 1.0, x
        for _ in range(3):  # pauses depend on the tempo and the tempo on what is left after the pauses
            x, lp = pauses(x0, words, en[str(i)], q)
            q = float(np.clip(sp(want) / sp(x), 0.87, 1.25))
        if text_is_question(i, E):
            x, _ = question(x)
        x, le = ending(x)
        s = snd(x)
        snd(np.r_[resynth_full(s, lambda t, o: o, [(0, q), (s.duration, q)]).values[0], np.zeros(int(PAD * SR))]).save(str(L / f"vc-in/src/{i:04d}.wav"), "WAV")
        y = resynth_full(s, lambda t, o: o, [(0, q * SLOW), (s.duration, q * SLOW)]).values[0]
        snd(np.r_[y, np.zeros(int(PAD * SLOW * SR))]).save(str(L / f"vc-in/src/{i:04d}-slow.wav"), "WAV")
        rd(K / f"bank-dirg/{i:04d}-pool.wav").save(str(L / f"vc-in/ref/{i:04d}.wav"), "WAV")
        text[i] = " ".join(w[0] for w in words)
        for k in range(TAKES):
            items.append({"src": f"src/{i:04d}-slow.wav", "ref": f"ref/{i:04d}.wav", "seed": k, "out": f"{i:04d}-{k}.wav", "text": text[i]})
        print(i, text[i][:44], "| tempo", round(q, 2), "| pauses", lp, "| end", le)
    (L / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))


def st_of(s):
    t, hz, _ = track(s)
    v = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1)), np.nan)
    return t, v - np.nanmedian(v)


def pick():
    S = json.load(open(L / "vc-out/stt.json"))
    out = L / "pick"
    out.mkdir(exist_ok=True)
    rep = {}
    for i in LINES:
        ts, a = st_of(rd(L / f"vc-in/src/{i:04d}.wav"))
        c = []
        for k in range(TAKES):
            s = rd(L / f"vc-out/{i:04d}-{k}.wav")
            y = resynth_full(s, lambda t, o: o, [(0, 1 / SLOW), (s.duration, 1 / SLOW)]).values[0].copy()
            n, f = len(y) - int((PAD - 0.1) * SR), int(0.03 * SR)  # VC's click sits in the padding
            y[n - f:n] *= np.linspace(1, 0, f)
            y = snd(y[:n])
            t, b = st_of(y)
            d = 99.0  # mean pitch difference, best over a +-0.06 s shift; frames voiced in both
            for sh in (-0.06, -0.04, -0.02, 0.0, 0.02):
                z = b[np.clip(np.searchsorted(t, ts + sh), 0, len(t) - 1)]
                m = np.isfinite(a) & np.isfinite(z)
                lost = 1 - m.sum() / max(np.isfinite(a).sum(), 1)
                if m.any():
                    d = min(d, float(np.mean(np.abs(a[m] - z[m])) + 10 * max(lost - 0.25, 0)))
            c.append((S[f"{i:04d}-{k}.wav"], d, k, y))
        best = max(x[0]["min"] for x in c)
        ok = [x for x in c if x[0]["min"] >= best - 1.0]
        w = min(ok, key=lambda x: x[1])
        w[3].save(str(out / f"{i:04d}.wav"), "WAV")
        rep[i] = {"take": w[2], "kept": len(ok), "worst_word": [round(x[0]["min"], 1) for x in c], "melody": [round(x[1], 1) for x in c]}
        print(i, rep[i])
    (L / "pick.json").write_text(json.dumps(rep))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
