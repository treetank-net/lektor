"""Same-words test (notes/dub-measure.md, section 8): the human translation against a neutral synthetic reading of the same words,
both passed through the same voice changer with the same voice sample and seed.
(venv/od) measure_same.py lines            speakers and candidate lines -> same/lines.json
(venv/fw) measure_same.py text             Whisper medium transcripts of the human clips -> same/text.json
(venv/od) measure_same.py synth            Edge readings at the human's length -> same/vc-in (manifest for bench/vc_variants.py)
(venv/fw) measure_same.py check            Whisper medium on every resynthesised clip -> same/check.json
(venv/od) measure_same.py score            embeddings, win rates, intervals -> same/result.json
(venv/od) measure_same.py blur             exploratory, after score: the same lines with the detail blurred away -> same/blur.json"""
import json, re, subprocess, sys, unicodedata
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from measure_feats import M, load
S = M.parent / "learn/same"
VOICE = {("en-es", "f"): "es-MX-DaliaNeural", ("en-es", "m"): "es-MX-JorgeNeural",
         ("en-ja", "f"): "ja-JP-NanamiNeural", ("en-ja", "m"): "ja-JP-KeitaNeural"}
LANG = {"en-es": "es", "en-ja": "ja"}


def wav(p, x):
    import parselmouth
    parselmouth.Sound(np.asarray(x, float), 16000).save(str(p), "WAV")


def lines():
    from measure_pairs import TH, cos, pairs
    import parselmouth
    S.mkdir(parents=True, exist_ok=True)
    X, G = dict(np.load(M / "pairs-extra.npz")), {}
    for p in pairs():
        if p["set"] in LANG and min(X["d|" + p["a"]], X["d|" + p["b"]]) > 0.5:
            G.setdefault((p["set"], p["group"]), []).append(p)
    spk = []
    for k, left in sorted(G.items()):
        n = 0
        while left:
            c = [q for q in left if cos(X["s|" + left[0]["a"]], X["s|" + q["a"]]) >= TH]
            left = [q for q in left if q not in c]
            c = [q for q in c if 1.0 <= X["d|" + q["b"]] <= 9]
            if len(c) >= 7:
                spk.append((k[0], f"{k[1]}-{n}", c))
                n += 1
    r, out = np.random.default_rng(1), []
    es = [s for s in spk if s[0] == "en-es"]
    use = [es[i] for i in sorted(r.permutation(len(es))[:7])] + [s for s in spk if s[0] == "en-ja"]
    for st, name, c in use:
        c = [c[i] for i in sorted(r.permutation(len(c))[:8 if st == "en-es" else 99])]
        f = [parselmouth.Sound(load(q["b"]).astype(float), 16000).to_pitch(pitch_floor=70, pitch_ceiling=500).selected_array["frequency"] for q in c]
        f0 = float(np.median(np.concatenate([z[z > 0] for z in f])))
        for j, q in enumerate(c):
            out.append({"id": f"{st[3:]}-{name}-{j}", "set": st, "spk": name, "half": j % 2, "sex": "f" if f0 > 165 else "m", "a": q["a"], "b": q["b"],
                        "dur": float(X["d|" + q["b"]])})
        print(st, name, len(c), "lines, median pitch", round(f0))
    json.dump(out, open(S / "lines.json", "w"), indent=1)


def whisper(jobs, f):
    from faster_whisper import WhisperModel
    m, R = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=6), json.load(open(f)) if f.exists() else {}
    for k, p, lang in jobs:
        if k in R:
            continue
        g = list(m.transcribe(load(p), language=lang, beam_size=2, condition_on_previous_text=False, temperature=0)[0])
        R[k] = {"text": " ".join(s.text.strip() for s in g), "logp": round(float(np.mean([s.avg_logprob for s in g])), 2) if g else -9}
        json.dump(R, open(f, "w"), ensure_ascii=False, indent=0)
        print(k, R[k], flush=True)


def text():
    L = json.load(open(S / "lines.json"))
    whisper([(q["id"], q["b"], LANG[q["set"]]) for q in sorted(L, key=lambda q: q["set"] == "en-es")], S / "text.json")


def usable(q, W):
    w = W.get(q["id"], {"text": "", "logp": -9})
    n = len(re.sub(r"[\W_]", "", w["text"]))
    return w["logp"] > -1 and n >= (5 if q["set"] == "en-ja" else 8)


def synth():
    from concurrent.futures import ThreadPoolExecutor
    L, W = json.load(open(S / "lines.json")), json.load(open(S / "text.json"))
    (S / "edge").mkdir(exist_ok=True)
    (S / "vc-in").mkdir(exist_ok=True)
    keep = [q for q in L if usable(q, W)]
    print("usable", len(keep), "of", len(L), "left out", [(q["id"], W[q["id"]]) for q in L if q not in keep])

    def edge(q, rate, tag):
        p = S / f"edge/{q['id']}{tag}.mp3"
        for _ in range(4):
            if p.exists() and p.stat().st_size > 1000:
                break
            subprocess.run([str(M.parent / "venv/edge/bin/python"), "-m", "edge_tts", "--voice", VOICE[q["set"], q["sex"]], f"--rate={rate:+d}%", "--text", W[q["id"]]["text"],
                            "--write-media", str(p)], capture_output=True)
        return load(p)

    def one(q):
        x = edge(q, 0, "-0")
        r = int(np.clip(round(100 * (len(x) / 16000 / q["dur"] - 1)), -40, 60))
        wav(S / f"vc-in/{q['id']}-poor.wav", edge(q, r, "-r"))
        wav(S / f"vc-in/{q['id']}-good.wav", load(q["b"]))
    with ThreadPoolExecutor(4) as X:
        list(X.map(one, keep))
    items = []
    for s in sorted({q["spk"] for q in L}):
        for h in (0, 1):  # the sample for one half of a speaker's lines comes from the other half
            y = np.concatenate([np.r_[load(q["b"]), np.zeros(1600)] for q in L if q["spk"] == s and q["half"] != h])[:16000 * 10]
            wav(S / f"vc-in/ref-{s}-{h}.wav", y)
    for q in keep:
        items += [{"src": f"{q['id']}-{v}.wav", "ref": f"ref-{q['spk']}-{q['half']}.wav", "out": f"{q['id']}-{v}.wav", "seed": 1, "text": "-"} for v in ("good", "poor")]
    json.dump({"items": items}, open(S / "vc-in/manifest.json", "w"))
    print(len(items), "clips to pass through the voice changer")


def check():
    L = {q["id"]: q for q in json.load(open(S / "lines.json"))}
    whisper([(f.stem, f, LANG[L[f.stem.rsplit("-", 1)[0]]["set"]]) for f in sorted((S / "vc-out").glob("*.wav"))], S / "check.json")


def cer(a, b):
    """Character errors of b against a, over the length of a (letters only)."""
    a, b = (re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", v).lower()) for v in (a, b))
    d = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, e in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (c != e))
    return d[-1] / max(len(a), 1)


def wilson(k, n, z=1.96):
    p = k / n
    c, h = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return [round(float((c - h) / (1 + z * z / n)), 3), round(float((c + h) / (1 + z * z / n)), 3)]


LIMIT = {"en-es": 0.4, "en-ja": 0.5}  # Japanese spelling varies between kanji and kana


def score():
    import parselmouth
    from measure_feats import Embedder, shapes
    shape, warp = shapes()
    L, W, C = (json.load(open(S / f)) for f in ("lines.json", "text.json", "check.json"))
    f, D = S / "feats.npz", {}
    D = dict(np.load(f)) if f.exists() else {}
    todo = [(q["id"] + "-" + v, q["a"] if v == "orig" else S / f"vc-out/{q['id']}-{v}.wav") for q in L if usable(q, W) for v in ("orig", "good", "poor")]
    todo = [t for t in todo if "x|" + t[0] not in D and Path(t[1]).exists()]
    E = Embedder() if todo else None
    for k, p in todo:
        x = load(p)
        a, D["h|" + k] = E(x)
        D["x|" + k], D["d|" + k] = a[9], np.array(len(x) / 16000)
        try:
            D["p|" + k] = shape(parselmouth.Sound(x.astype(float), 16000).resample(24000))
        except Exception:
            pass
        g = parselmouth.Sound(x.astype(float), 16000).to_pitch(pitch_floor=70, pitch_ceiling=500).selected_array["frequency"]
        g = g[g > 0]
        D["r|" + k] = np.array(12 * np.log2(np.percentile(g, 95) / np.percentile(g, 5)) if len(g) > 10 else np.nan)
        np.savez(f, **D)
    Q, out = [], []
    for q in L:
        if not usable(q, W):
            out.append((q["id"], "transcript"))
            continue
        e = [cer(W[q["id"]]["text"], C[f"{q['id']}-{v}"]["text"]) for v in ("good", "poor")]
        q["cer"] = [round(v, 2) for v in e]
        (out.append((q["id"], "words lost", q["cer"])) if max(e) > LIMIT[q["set"]] else Q.append(q))
    # a speaker left with fewer than 4 lines has no usable average
    n = {s: sum(q["spk"] == s and q["set"] == t for q in Q) for t, s in {(q["set"], q["spk"]) for q in Q}}
    out += [(q["id"], "speaker has fewer than 4 lines") for q in Q if n[q["spk"]] < 4]
    Q = [q for q in Q if n[q["spk"]] >= 4]
    print("left out", len(out), *out, sep="\n  ")
    un = lambda v: v / np.linalg.norm(v)
    cos = lambda a, b: float(un(a) @ un(b))
    of = lambda e, q, v: D[f"{e}|{q['id']}-{v}"]
    mean = lambda e, q, vs: np.mean([of(e, p, v) for p in Q if p["spk"] == q["spk"] for v in vs], 0)
    centred = lambda e, q, v, src=None: cos(of(e, src or q, "orig") - mean(e, q, ["orig"]), of(e, q, v) - mean(e, q, [v]))
    pooled = lambda e, q, v: cos(of(e, q, "orig") - mean(e, q, ["orig"]), of(e, q, v) - mean(e, q, ["good", "poor"]))

    def other(q, v):  # the same measure against every OTHER original line of the speaker: must not prefer the human version
        return np.mean([centred(e, q, v, p) for p in Q if p["spk"] == q["spk"] and p is not q for e in "xh"])
    F = {"PRIMARY both models, voice removed": lambda q, v: centred("x", q, v) + centred("h", q, v),
         "XLSR layer 9, voice removed": lambda q, v: centred("x", q, v), "HuBERT layer 24, voice removed": lambda q, v: centred("h", q, v),
         "both, one average for both versions": lambda q, v: pooled("x", q, v) + pooled("h", q, v),
         "both, voice kept": lambda q, v: cos(of("x", q, "orig"), of("x", q, v)) + cos(of("h", q, "orig"), of("h", q, v)),
         "CONTROL wrong original": other,
         "CONTROL length only": lambda q, v: -abs(np.log(of("d", q, "orig") / of("d", q, v))),
         "CONTROL pitch shape": lambda q, v: -float(warp(D[f"p|{q['id']}-orig"], D[f"p|{q['id']}-{v}"])) if all(f"p|{q['id']}-{w}" in D for w in ("orig", v)) else np.nan,
         "CONTROL wider melody": lambda q, v: float(of("r", q, v))}
    R, rows = {}, []
    rg = np.random.default_rng(0)
    for t in LANG:
        P = [q for q in Q if q["set"] == t]
        R[t] = {"lines": len(P), "speakers": len({q["spk"] for q in P})}
        for name, fn in F.items():
            d = np.array([fn(q, "good") - fn(q, "poor") for q in P])
            ok = np.isfinite(d)
            w = np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))
            sp = sorted({q["spk"] for q in P})
            by = {s: [w[i] for i, q in enumerate(P) if q["spk"] == s and ok[i]] for s in sp}
            by = {s: v for s, v in by.items() if v}
            bs = [np.mean(np.concatenate([by[s] for s in rg.choice(list(by), len(by))])) for _ in range(2000)]
            R[t][name] = {"wins": float(w[ok].sum()), "n": int(ok.sum()), "rate": round(float(w[ok].mean()), 3), "wilson95": wilson(float(w[ok].sum()), int(ok.sum())),
                          "speakers95": [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])], "by speaker": {s: f"{sum(v):g}/{len(v)}" for s, v in by.items()},
                          "mean difference": round(float(d[ok].mean()), 3)}
            rows += [{"id": q["id"], "measure": name, "d": float(v)} for q, v in zip(P, d)]
        dur = {v: np.array([float(of("d", q, v)) for q in P]) for v in ("orig", "good", "poor")}
        R[t]["length s, original/human/synthetic"] = [round(float(np.median(v)), 2) for v in dur.values()]
        R[t]["synthetic/human length, 5th-95th pct"] = [round(float(v), 2) for v in np.percentile(dur["poor"] / dur["good"], [5, 95])]
        R[t]["melody range st, original/human/synthetic"] = [round(float(np.nanmedian([of("r", q, v) for q in P])), 1) for v in ("orig", "good", "poor")]
        R[t]["character errors, human/synthetic"] = [round(float(np.mean([q["cer"][i] for q in P])), 2) for i in (0, 1)]
    json.dump({"result": R, "lines": rows, "left out": out}, open(S / "result.json", "w"), indent=1)
    for t, r in R.items():
        print("\n" + t)
        for k, v in r.items():
            print(" ", k, v if not isinstance(v, dict) else f"{v['wins']:g}/{v['n']} = {v['rate']} wilson {v['wilson95']} speakers {v['speakers95']} {v['by speaker']} d {v['mean difference']}")


def summary(P, fn, rg):
    d = np.array([fn(q, "good") - fn(q, "poor") for q in P])
    ok, w = np.isfinite(d), np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))
    by = {s: [w[i] for i, q in enumerate(P) if q["spk"] == s and ok[i]] for s in sorted({q["spk"] for q in P})}
    by = {s: v for s, v in by.items() if v}
    bs = [np.mean(np.concatenate([by[s] for s in rg.choice(list(by), len(by))])) for _ in range(2000)]
    return {"wins": float(w[ok].sum()), "n": int(ok.sum()), "rate": round(float(w[ok].mean()), 3), "wilson95": wilson(float(w[ok].sum()), int(ok.sum())),
            "speakers95": [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]}


def blur():
    """Settings: notes/dub-measure.md, section 8.2. Lines: exactly those kept by score()."""
    import parselmouth
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import butter, sosfiltfilt
    from measure_feats import Embedder
    kept = {r["id"] for r in json.load(open(S / "result.json"))["lines"]}
    Q, V = [q for q in json.load(open(S / "lines.json")) if q["id"] in kept], ("orig", "good", "poor")
    X = {(q["id"], v): load(q["a"] if v == "orig" else S / f"vc-out/{q['id']}-{v}.wav") for q in Q for v in V}
    F0 = {k: parselmouth.Sound(x.astype(float), 16000).to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=500).selected_array["frequency"] for k, x in X.items()}
    top = max(np.percentile(np.concatenate([F0[q["id"], v][F0[q["id"], v] > 0] for q in Q if q["spk"] == s for v in V]), 99) for s in {q["spk"] for q in Q})
    cut = 400 if top <= 360 else int(np.ceil(1.1 * top / 10) * 10)
    print("highest speaker's 99th percentile of pitch", round(float(top)), "Hz, cutoff", cut, "Hz")
    f = S / f"blur-{cut}.npz"
    D = dict(np.load(f)) if f.exists() else {}
    sos, E = butter(8, cut, fs=16000, output="sos"), None
    for (i, v), x in X.items():
        if f"x|{i}-{v}" not in D:
            E = E or Embedder()
            a, D[f"h|{i}-{v}"] = E(sosfiltfilt(sos, x).astype(np.float32))
            D[f"x|{i}-{v}"] = a[9]
            np.savez(f, **D)
    un = lambda v: v / np.linalg.norm(v)
    mean = {(e, q["spk"], v): np.mean([D[f"{e}|{p['id']}-{v}"] for p in Q if p["spk"] == q["spk"]], 0) for q in Q for e in "xh" for v in V}
    c = lambda e, q, v: un(D[f"{e}|{q['id']}-{v}"] - mean[e, q["spk"], v])

    def curve(q, v, kind, width):
        x, g = X[q["id"], v], F0[q["id"], v]
        smooth = lambda z: gaussian_filter1d(z, width / 0.01 / 2.355, mode="constant" if kind == "pitch" else "nearest")
        if kind == "pitch":  # each pitched frame weighs as much as its energy: a dip inside a consonant closure is not heard as melody
            if (g > 0).sum() < 5:
                return None
            mid = np.round((len(x) / 16000 - 0.01 * (len(g) - 1)) / 2 * 16000 + np.arange(len(g)) * 160).astype(int)  # Praat centres its frames
            e = np.array([np.mean(x[max(m - 160, 0):m + 160].astype(float) ** 2) for m in mid]) * (g > 0)
            w = smooth(e)
            on = np.where(w > 0)[0]  # the speaker's median is a constant and drops out of a correlation
            y = np.interp(np.arange(len(g)), on, smooth(e * 12 * np.log2(np.where(g > 0, g, 1)))[on] / w[on])
        else:
            y = 10 * np.log10((x[:len(x) // 160 * 160].reshape(-1, 160) ** 2).mean(1) + 1e-12)
            y = smooth(np.maximum(y, y.max() - 35))
        return np.interp(np.linspace(0, len(y) - 1, 100), np.arange(len(y)), y)

    def like(kind, width):
        def fn(q, v):
            a, b = curve(q, "orig", kind, width), curve(q, v, kind, width)
            return float(np.corrcoef(a, b)[0, 1]) if a is not None and b is not None else np.nan
        return fn
    F = {f"muffled at {cut} Hz, both models, voice removed": lambda q, v: sum(float(c(e, q, "orig") @ c(e, q, v)) for e in "xh")}
    F |= {f"{k} curve blurred over {w} s": like(k, w) for k in ("pitch", "loudness") for w in (0.2, 0.5, 1.5)}
    R, rg = {}, np.random.default_rng(0)
    for t in LANG:
        P = [q for q in Q if q["set"] == t]
        R[t] = {n: summary(P, fn, rg) for n, fn in F.items()}
        print(t, *[f"  {n}: {r['wins']:g}/{r['n']} = {r['rate']} wilson {r['wilson95']} speakers {r['speakers95']}" for n, r in R[t].items()], sep="\n")
    json.dump({"cutoff": cut, "result": R}, open(S / "blur.json", "w"), indent=1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
