"""X-Voice says the sounds right, Edge has the better melody: put Edge's melody (and timing) on the X-Voice clip, syllable by
syllable. (venv/od) xv_melody.py BENCH_DIR ID,ID -> learn/xv/mel/NNNN-{raw,mel,both}.wav, mel.json
raw = the take (of all with the actor's sample) whose own melody is already closest to Edge's, nothing changed;
mel = Edge's pitch on it; both = Edge's pitch and syllable lengths."""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import analyse, words_of, resynth_full  # noqa: E402
SR = 24000
B = Path(sys.argv[1] if __name__ == "__main__" else sys.argv[2]).expanduser()
OUT = B / "learn/xv/mel"
OUT.mkdir(parents=True, exist_ok=True)
say = {int(k): v["say"] for k, v in json.load(open(B / "out/film/word-prosody-corpus/length.json")).items()}


def rd(p):
    s = parselmouth.Sound(str(p))
    return (s.convert_to_mono() if s.n_channels > 1 else s).resample(SR)


def anchors(a, dur):
    e = [0.0, a["syl"][0]["t0"]]
    for p, q in zip(a["syl"], a["syl"][1:]):
        e += [p["t1"], q["t0"]] if q["t0"] - p["t1"] > 0.03 else [(p["t1"] + q["t0"]) / 2] * 2
    return np.array(e + [a["syl"][-1]["t1"], dur])


def curve(a):
    t, hz = np.asarray(a["t"]), np.asarray(a["hz"])
    v = hz > 0
    st = 12 * np.log2(hz[v])
    med = np.median(st)
    y = np.interp(t, t[v], st - med)
    k = np.ones(3) / 3
    return t, np.convolve(np.pad(y, 1, "edge"), k, "valid"), med, v


def main():
    rep = {}
    for i in map(int, sys.argv[2].split(",")):
        text = " ".join(words_of(say[i]))
        es = rd(B / f"learn/v2/vc-in/src/{i:04d}.wav")
        E = analyse(es, text)
        ea = anchors(E, es.duration)
        et, ey, _, _ = curve(E)
        best = None
        for f in sorted((B / "learn/xv/vc-out").glob(f"{i:04d}-*.wav")):
            if "-edge-" in f.name:
                continue
            s = rd(f)
            X = analyse(s, text)
            if len(X["syl"]) != len(E["syl"]):
                print(f.name, "syllables differ, skipped")
                continue
            xa = anchors(X, s.duration)
            xt, xy, xm, xv = curve(X)
            want = np.interp(np.interp(xt, xa, ea), et, ey)
            d = float(np.mean(np.abs(xy - want)[xv]))
            r = np.diff(ea) / np.maximum(np.diff(xa), 0.02)
            syl = r[1:-1:2]
            c = dict(f=f.name, d=d, tempo=float(np.mean(np.abs(np.log2(np.clip(syl, 0.25, 4))))), s=s, xa=xa, ea=ea, xt=xt, xy=xy, xm=xm, want=want)
            print(f.name, "pitch difference from Edge", round(d, 2), "st, syllable length factor off by", round(2 ** c["tempo"], 2))
            if best is None or d + 2 * c["tempo"] < best["d"] + 2 * best["tempo"]:
                best = c
        c = best
        raw = c["s"]
        peak = np.abs(raw.values).max()
        pitch = lambda t, o: 2 ** ((c["xm"] + np.interp(t, c["xt"], c["want"])) / 12) if o > 0 else o
        pts = []
        for a, b, k in zip(c["xa"], c["xa"][1:], np.diff(c["ea"])):
            if b - a > 0.02:
                q = float(np.clip(k / (b - a), 0.6, 1.7)) if 0 < a and b < raw.duration else 1.0
                pts += [(a + 0.002, q), (b - 0.002, q)]
        for n, o in (("raw", raw), ("mel", resynth_full(raw, pitch, None)), ("both", resynth_full(raw, pitch, pts))):
            x = o.values[0]
            parselmouth.Sound(0.9 * x / np.abs(x).max(), SR).save(str(OUT / f"{i:04d}-{n}.wav"), "WAV")
        rep[i] = {"take": c["f"], "st": round(c["d"], 2), "tempo": round(2 ** c["tempo"], 2)}
        # check: is the melody really on the clip?
        for n in ("raw", "mel", "both"):
            s = rd(OUT / f"{i:04d}-{n}.wav")
            X = analyse(s, text)
            xt, xy, _, xv = curve(X)
            w = np.interp(np.interp(xt, anchors(X, s.duration), ea), et, ey)
            print("  ", i, n, round(s.duration, 2), "s, difference from Edge", round(float(np.mean(np.abs(xy - w)[xv])), 2), "st")
    (OUT / "mel.json").write_text(json.dumps(rep))
    print(rep)


if __name__ == "__main__":
    main()
