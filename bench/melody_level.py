"""How melodic is speech, where in the line, and with what does it go together (height, loudness)? Measured ONLY in the middles of syllables, so that voiced consonants cannot bend the curve (the owner's warning, 2027-01-02; `notes/learning/naturalness.md` 22:25: vowels alone lose nothing).
A syllable = a hump of energy between 250 and 3500 Hz (hissing sounds and low hum left out) which stands at least 1.5 dB over the dips beside it; its height = the middle of the pitch readings within .05 s and 3 dB of the top. No text or aligner needed, the same for every language, so actors, people and engines can be compared. Against the vowels of the text it finds 1.02 of them in Piper, .81 in X-Voice (short, sharp syllables: with four readings asked for instead of three only .6 were found).
Usage (venv/od): melody_level.py SET... -> ~/.cache/lektor-bench/learn/level/SET.json. Sets: see SETS and plays, nemo, crema. Numbers of a line: melody_level.line()."""
import json, os, re, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H)]
B = Path(os.environ.get("LEKTOR_BASE", "~/.cache/lektor-bench")).expanduser(); O = B / "learn/level"; J = B / "projects"
SETS = dict(cellar_actor=J / "cellar-match/out/match/clean_film", cellar_own=J / "cellar-match/out/run_raw", cellar_general=J / "cellar/out/run_raw", cellar_cbx=J / "cellar-cbx/out/cbx_raw", cellar_piper=O / "piper/cellar",
            payoff_actor=J / "payoff-love/out/match/clean_film", payoff_own=J / "payoff-love/out/run_raw", payoff_cbx=J / "dumb-dub/out/cbx_raw", payoff_piper=O / "piper/payoff")
st = lambda hz: 12 * np.log2(hz)


def tops(t, hz, e):  # times of 10 ms, pitch (0 = none), loudness dB -> [(time, height st, loudness dB, movement inside st)]
    k = np.hanning(5); e = np.convolve(np.pad(e, 2, mode="edge"), k / k.sum(), "valid"); m = np.flatnonzero((e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:])) + 1; m = [i for i in m if e[i] > e.max() - 30]; keep = []
    for i in m:
        if keep:
            j = keep[-1]; dip = e[j:i + 1].min()
            if min(e[i], e[j]) - dip < 1.5 or i - j < 8:
                if e[i] > e[j]: keep[-1] = i
                continue
        keep.append(i)
    out = []
    for i in keep:
        a, b = max(i - 5, 0), i + 6; f = hz[a:b]; f = f[(f > 0) & (e[a:b] > e[i] - 3)]
        if len(f) >= 3: s = st(f); out.append((float(t[i]), float(np.median(s)), float(e[i]), float(np.ptp(s))))
    return out


def line(N, home=0., loud=0.):  # numbers of one line, None under five syllables
    if len(N) < 5: return None
    N = np.array(N); t, s, d = N[:, 0], N[:, 1], N[:, 2]; m = np.median(s); k = abs(s - m) < 10; t, s, d = t[k], s[k], d[k]  # a syllable over 10 st away: an octave slip more often than a cry
    if len(s) < 5: return None
    i, j = np.triu_indices(len(t), 1); q = (s[j] - s[i]) / (t[j] - t[i]); fall = float(np.median(q)); r = s - fall * (t - t.mean()); near = np.diff(t) < .45; W = [float(np.ptp(s[a:a + 4])) for a in range(len(s) - 3) if t[a + 3] - t[a] < 1.3]; h = len(s) // 2
    return dict(n=len(s), sec=float(t[-1] - t[0]), height=float(m - home), loud=float(np.median(d) - loud), slope=fall, span=float(np.percentile(s, 90) - np.percentile(s, 10)), move=float(np.std(r)), step=float(np.median(abs(np.diff(s))[near])) if near.any() else np.nan,
                chunks=W, lively=float(np.mean(np.array(W) > 4)) if W else np.nan, first=float(np.ptp(s[:h])), last=float(np.ptp(s[-h:])), end=float(s[-1] - m), rate=float((len(s) - 1) / (t[-1] - t[0])))


def wav(f):
    import soundfile as sf, voice_tools as vt; from pitch_track import track
    try:
        x, r = sf.read(f, dtype="float64", always_2d=True); x = x.mean(1)
        if r > 24000: import scipy.signal as ss; x = ss.resample_poly(x, 16000, r); r = 16000
        t, hz, _ = track(vt.Sound(x, float(r)), jumps=True); n = int(.032 * r); w = np.hanning(n); F = np.fft.rfftfreq(n, 1 / r); k = (F > 250) & (F < 3500); p = np.pad(x, n); a = (np.array(t) * r).astype(int) + n - n // 2; e = 10 * np.log10(np.array([(abs(np.fft.rfft(p[i:i + n] * w))[k] ** 2).sum() for i in a]) / n ** 2 + 1e-12); return Path(f).stem, tops(t, hz, e)
    except Exception as q: return Path(f).stem, repr(q)[:80]


def plays():
    R = {}; C = B / "corpora/play"
    for name, parts in (("dulska", sorted(C.glob("moral*.melody.npz"))), ("rozmowy", sorted(C.glob("benedict*.melody.npz")))):
        P = [(np.load(f)["hz"], np.load(str(f).replace(".melody.", ".pitch."))["db"]) for f in parts]
        for i, l in enumerate(open(C / f"{name}.jsonl")):
            l = json.loads(l)
            if l["kind"] == "name" or l["score"] < .9 or not l["words"]: continue
            S = [[]]  # sentences, by the gaps and marks we have: a pause over .25 s
            for w in l["words"]:
                if S[-1] and w[1] - S[-1][-1][2] > .25: S.append([])
                S[-1].append(w)
            for k, s in enumerate(S):
                hz, db = P[l["act"]]; a, b = int((s[0][1] - .03) * 100), int((s[-1][2] + .15) * 100); N = tops(np.arange(a, b) / 100, hz[a:b], db[a:b].astype(float)) if b - a > 30 else []
                R[f"{name}|{l['act']}|{l['who'] if l['kind'] == 'cue' else 'NARRATION'}|{i:04d}|{k}"] = N
    return R


def main(names):
    O.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n == "plays": R = plays()
        else:
            F = sorted((B / "corpora/crema/data/AudioWAV").glob("*_IEO_*.wav")) if n == "crema" else [f for f in sorted((B / "corpora/nEMO").rglob("*.wav")) if int(re.findall(r"_(\d+)", f.stem)[-1]) % 6 == 1] if n == "nemo" else sorted(SETS[n].glob("*.wav"))
            with get_context("fork").Pool(len(os.sched_getaffinity(0))) as p: R = dict(p.imap_unordered(wav, map(str, F), 4))
        bad = {k: v for k, v in R.items() if isinstance(v, str)}; R = {k: v for k, v in R.items() if k not in bad}; json.dump(R, open(O / f"{n}.json", "w")); print(n, len(R), "clips,", sum(map(len, R.values())), "syllables; failed", len(bad), list(bad.items())[:2])


if __name__ == "__main__": main(sys.argv[1:])
