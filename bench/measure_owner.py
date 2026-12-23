"""Do label-free measures agree with the owner's ear? His ratings are a TEST SET: nothing here is fitted to them.
Results and discussion: notes/dub-measure.md. (venv/od) measure_owner.py score | report

WRITTEN DOWN BEFORE ANY SCORE WAS SEEN (2026-12-23 14:40). Measures, all turned so that higher = better:
  acting, needs the original clip:
    autopcp   AutoPCP multilingual v2 (Meta, CC-BY-NC), symmetrised, original vs dub
    xlsr9     cosine of XLSR layer 9 means (AutoPCP's own baseline)
    hubert24  cosine of HuBERT-large layer 24 means (Ward et al. 2024 without their feature selection)
    xlsr9c, hubert24c  the same after subtracting, per version, that version's mean over all its lines, and from the
              originals the originals' mean: takes out voice and channel of the system
    shape     our existing measure: minus the pitch-shape distance (build_xv.shape/warp)
    dur       minus |log(length of dub / length of original)|: the trivial control
  naturalness, needs only real speech of the language (measure_natural.py):
    knn       minus the distance to the 5 nearest real Polish clips (XLSR layer 9)
    knn3, real3  the same two on XLSR layer 3 (best for Polish systems in arXiv 2509.04830)
    real      log-odds "real" of a real-vs-synthetic classifier trained with channel damage on both classes
  simple faults:
    wer       minus word errors, Whisper small, forced Polish, against the intended text (film lines only)
    cut       minus the level of the last 30 ms against the clip's peak frame, dB (loud end = cut)
    lid       log-odds of Polish in Whisper small's language guess
    utmos     UTMOS22 (already known: 7/13 on the nEMO pairs)
  combination, fixed in advance:
    combo     mean rank within the line of autopcp, real and wer
Questions: E1a best in Polish (14 lines x 3), E1b closest to the original (14 x 3), E2 goes into the film (8 decided lines),
E3 nEMO pairs (13 decided), E7 round 3 of "goes into the film" (7 lines; came at 14:50, before anything was scored; fresh
hold-out, reported apart; ties from his comments: 52 A = D = C, 7 B = C: any of the tied counts as right), E4 naturalness 1-5 (30 clips), E5 four melodies 1-5 (24), E6 pronunciation 0-2 (20).
Acting measures count for E1b (main), E2; naturalness ones for E1a, E3, E4, E5. All are reported everywhere possible."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path("~/.cache/lektor-bench").expanduser()
M, O = B / "measure", B / "learn/owner"
SC = M / "owner-scores.json"
orig = lambda i: B / f"listen/rezyser/{int(i):04d}-0-oryginal.wav"


def questions():
    """-> {name: list of (group, original or None, [clip paths], target)}; target = index of the choice, or ratings."""
    rows = lambda f: [l.split("|")[0].split() for l in open(O / f) if l.strip() and not l.startswith("#")]
    xvb = lambda i, v: B / (f"learn/v2/pick/{int(i):04d}.wav" if v == "v2" else f"learn/xvb/pick/{int(i):04d}-{v}.wav")
    Q = {k: [] for k in ("E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7")}
    vs, prev = ["v2", "own", "pool"], {}
    for i, a, b in rows("choices-20261223g-14.txt"):
        c = [xvb(i, v) for v in vs]
        prev[i] = a
        Q["E1a"].append((i, orig(i), c, vs.index(a)))
        Q["E1b"].append((i, orig(i), c, vs.index(b)))
    from importlib import util
    src = (Path(__file__).parent / "r2_page.py").read_text()
    P = eval(src.split("PREV = ")[1].split("}")[0] + "}") if "PREV = {" in src else {int(k): v for k, v in prev.items()}
    K = json.load(open(B / "learn/xvc/page-key.json"))
    for i, a in rows("choices-20261223h-r2.txt"):
        if a == "żadna":
            continue
        v = K[i]
        Q["E2"].append((i, orig(i), [xvb(i, P[int(i)]) if x == "old" else B / f"learn/xvc/pick/{int(i):04d}-{x}.wav" for x in v], v.index(a)))
    T = B / "learn/abs/transplant"
    for f, a, b, w in rows("pairs-20261223.txt"):
        if w != "=":
            Q["E3"].append((f, None, [T / a / f"{f}.wav", T / b / f"{f}.wav"], "ab".index(w)))
    for g, i, r in rows("ratings-20261223.txt"):
        a = g.split("__")
        Q["E4"].append((i, None, [B / f"learn/cross/vc-out/{a[0]}-{i}__{a[1]}.wav" if len(a) > 1 else T / g / f"{i}.wav"], float(r)))
    for i, v, r, *_ in rows("ratings-20261223b-four.txt"):
        Q["E5"].append((i, orig(i), [B / f"learn/four/vc-out/{int(i):04d}-{v}.wav"], float(r)))
    G = json.load(open(B / "learn/rfix/gop.json"))
    for i, v, _, r in rows("ratings-20261223c-r.txt"):
        k = 0 if v == "film" else max(range(3), key=lambda k: min(x[1] for x in G[f"{i}|{v}|{k}"]["r"]))
        Q["E6"].append((i, orig(i), [B / f"learn/rfix/vc-out/{i}-{v}-{k}.wav"], float(r)))
    src = (Path(__file__).parent / "r3_page.py").read_text()
    OLD = eval("{" + src.split("OLD = {")[1].split("}")[0] + "}")
    K, tie = json.load(open(B / "learn/xvd/page-key.json")), {"52": "ADC", "7": "BC"}
    for i, a in rows("choices-20261223i-r3.txt"):
        t = {"ABCD".index(x) for x in tie.get(i, "")} | {K[i].index(a)}
        Q["E7"].append((i, orig(i), [B / f"learn/{OLD[int(i)] if v == 'old' else f'xvd/vc-out/{int(i):04d}-{v}'}.wav" for v in K[i]], t))
    return Q


def pcp():
    """AutoPCP comparator without the stopes package: the published MLP over [a, b, a*b, |a-b|]."""
    import torch, zipfile
    d = M / "models/autopcp"
    if not list(d.rglob("*.config")):
        zipfile.ZipFile(d / "a.zip").extractall(d)
    c = next(d.rglob("*.config"))
    C, S = torch.load(c, weights_only=True), torch.load(c.with_suffix(".pt"), weights_only=True, map_location="cpu")
    L = []
    if C["dropout"] > 0:
        L.append(torch.nn.Dropout(C["dropout"]))
    n = 4 * C["idim"]
    for h in C["nhid"]:
        L += [torch.nn.Linear(n, h), {"TANH": torch.nn.Tanh, "RELU": torch.nn.ReLU}[C["activation"]]()]
        L += [torch.nn.Dropout(C["dropout"])] if C["dropout"] > 0 else []
        n = h
    L.append(torch.nn.Linear(n, C["odim"]))
    if C["output_act"]:
        L.append(torch.nn.Tanh())
    m = torch.nn.Sequential(*L).eval()
    m.load_state_dict({k[4:]: v for k, v in S.items() if k.startswith("mlp.")}, strict=True)
    assert C["input_form"] == "qe" and not C["trainable_pooler"], C

    def f(a, b):
        a, b = (torch.tensor(np.atleast_2d(v)) for v in (a, b))
        if C["norm_emb"]:
            a, b = (torch.nn.functional.normalize(v) for v in (a, b))
        with torch.inference_mode():
            g = lambda p, q: m(torch.cat([p, q, p * q, (q - p).abs()], -1))[:, 0]
            return ((g(a, b) + g(b, a)) / 2).numpy()
    return f


cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def texts():
    """Intended Polish text per film clip, from the build scripts' own tables."""
    say = {int(k): v["say"] for k, v in json.load(open(B / "out/film/word-prosody-corpus/length.json")).items()}
    man = {}
    for d in ("xvb", "xvc", "xvd"):
        for x in json.load(open(B / f"learn/{d}/vc-in/manifest.json"))["items"]:
            man[d, int(x["out"][:4])] = x["text"]
    return say, man


def score():
    import parselmouth
    from faster_whisper import WhisperModel
    from measure_feats import Embedder, load, shapes
    from measure_natural import judges
    J3 = judges(0)[1]
    shape, warp = shapes()
    Q = questions()
    clips = sorted({str(c) for q in Q.values() for g in q for c in g[2]})
    origs = sorted({str(g[1]) for q in Q.values() for g in q if g[1]})
    print(len(clips), "clips", len(origs), "originals", [c for c in clips + origs if not Path(c).exists()], flush=True)
    E, J, comp, W = Embedder(), judges()[1], pcp(), WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    say, man = texts()
    v2 = {int(x["out"][:4]): x["text"] for x in json.load(open(B / "learn/v2/vc-in/manifest.json"))["items"]}
    norm = lambda t: "".join(c if c.isalnum() else " " for c in t.lower()).split()

    def text_of(c):
        p = Path(c)
        i = int(p.stem[:4]) if p.stem[:4].isdigit() else None
        d = next((d for d in ("xvb", "xvc", "xvd") if f"learn/{d}/" in c), None)
        return man.get((d, i)) if d else v2.get(i) if "learn/v2/" in c else None

    N = M / "owner-feats.npz"
    C = dict(np.load(N)) if N.exists() else {}

    def feats(c):
        x, raw = load(c), load(c, trim=False)
        if "x|" + c not in C:
            C["x|" + c], C["h|" + c] = E(x)
            C["new"] = C.get("new", 0) + 1
            if C["new"] % 15 == 0:
                np.savez(N, **C)
        a, h = C["x|" + c], C["h|" + c]
        try:
            sh = shape(parselmouth.Sound(x.astype(float), 16000).resample(24000))
        except Exception:
            sh = None
        return {"a": a[9], "a3": a[3], "h": h, "sh": sh, "d": len(x) / 16000, "x": x, "raw": raw}
    F = {c: feats(c) for c in clips + origs}
    np.savez(N, **C)
    print("embedded", flush=True)
    group = lambda c: str(Path(c).parent) + ("-own" if "/xvd/" in c else Path(c).stem[4:])  # version = folder + suffix after the line number
    mean = {}
    for c in clips:
        mean.setdefault(group(c), []).append(c)
    mu = {g: {k: np.mean([F[c][k] for c in v], 0) for k in "ah"} for g, v in mean.items()}
    mo = {k: np.mean([F[c][k] for c in origs], 0) for k in "ah"}
    part = M / "owner-scores.part.json"
    S, U = json.loads(part.read_text()) if part.exists() else {}, None
    try:
        import torch
        U = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    except Exception as e:
        print("utmos not loaded:", e)
    for n_, c in enumerate(clips):
        if c in S:
            continue
        part.write_text(json.dumps(S, ensure_ascii=False)) if n_ % 10 == 0 else None
        f, r = F[c], {}
        r["knn"], r["real"] = float(J["clf-aug"].knn(f["a"])[0]), float(J["clf-aug"].clf(f["a"])[0])
        r["knn3"], r["real3"] = float(J3["clf-aug"].knn(f["a3"])[0]), float(J3["clf-aug"].clf(f["a3"])[0])
        n = len(f["raw"]) // 160
        e = 10 * np.log10((f["raw"][:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-12)
        r["cut"] = -float(e[-5:-2].max() - e.max())  # 50 to 20 ms before the end: the last 20 ms are faded by our own tools
        seg, _ = W.transcribe(f["raw"], language="pl", beam_size=5, temperature=0.0, condition_on_previous_text=False)
        hyp, t = norm(" ".join(s.text for s in seg)), text_of(c)
        if t:
            ref = norm(t)
            d = np.arange(len(hyp) + 1)
            for i, w in enumerate(ref):
                p, d[0] = d.copy(), i + 1
                for j, z in enumerate(hyp):
                    d[j + 1] = min(p[j + 1] + 1, d[j] + 1, p[j] + (w != z))
            r["wer"], r["hyp"], r["ref"] = -float(d[-1]) / len(ref), " ".join(hyp), " ".join(ref)
        pl = dict(W.detect_language(f["raw"])[2])["pl"]
        r["lid"] = float(np.log(pl / (1 - pl + 1e-9)))
        if U is not None:
            import torch
            with torch.inference_mode():
                r["utmos"] = float(U(torch.tensor(f["raw"])[None], 16000)[0])
        for o in {str(g[1]) for q in Q.values() for g in q if g[1] and str(c) in map(str, g[2])}:
            g = F[o]
            r["autopcp"], r["xlsr9"], r["hubert24"] = float(comp(g["a"], f["a"])[0]), cos(g["a"], f["a"]), cos(g["h"], f["h"])
            z = mu[group(c)]
            if len(mean[group(c)]) >= 5:
                r["xlsr9c"], r["hubert24c"] = cos(g["a"] - mo["a"], f["a"] - z["a"]), cos(g["h"] - mo["h"], f["h"] - z["h"])
            r["shape"] = -float(warp(g["sh"], f["sh"])) if g["sh"] is not None and f["sh"] is not None else None
            r["dur"] = -abs(float(np.log(f["d"] / g["d"])))
        S[c] = r
    SC.write_text(json.dumps(S, ensure_ascii=False, indent=1))


NAMES = ["autopcp", "xlsr9", "hubert24", "xlsr9c", "hubert24c", "shape", "dur", "knn", "real", "knn3", "real3", "wer", "cut", "lid", "utmos", "combo"]


def report():
    from math import comb
    from scipy.stats import rankdata, spearmanr
    S, Q, rng = json.loads(SC.read_text()), questions(), np.random.default_rng(0)
    R = {}
    for q in ("E1a", "E1b", "E2", "E3", "E7"):
        G = [(g[0], [S[str(c)] for c in g[2]], g[3] if isinstance(g[3], set) else {g[3]}) for g in Q[q]]
        chance = [len(w) / len(c) for _, c, w in G]
        # distribution of the number of right picks for a coin-flipping owner
        P = np.array([1.0])
        for p in chance:
            P = np.convolve(P, [1 - p, p])
        hit = {}
        for m in NAMES:
            v = []
            for _, c, w in G:
                if m == "combo":
                    k = [n for n in ("autopcp", "real", "wer") if all(x.get(n) is not None for x in c)]
                    s = np.mean([rankdata([x[n] for x in c]) for n in k], 0)
                else:
                    s = np.array([x.get(m) if x.get(m) is not None else np.nan for x in c], float)
                v.append(None if np.isnan(s).any() else s)
            if any(x is None for x in v):
                continue
            right = lambda s, w: sum(s[j] == s.max() for j in w) / (s == s.max()).sum()
            top = np.array([right(s, g[2]) for s, g in zip(v, G)])
            pr = [np.sign(s[w] - s[j]) / 2 + 0.5 for s, g in zip(v, G) for w in g[2] for j in range(len(s)) if j not in g[2]]
            R.setdefault(q, {})[m] = {"top1": round(float(top.sum()), 2), "of": len(G), "chance": round(sum(chance), 1),
                                      "p": round(float(P[int(np.ceil(top.sum() - 1e-9)):].sum()), 3), "pairs": f"{sum(pr):.1f}/{len(pr)}"}
            hit[m] = v
        # how good would the BEST of all these measures look if the owner had chosen at random?
        best = max(r["top1"] for r in R[q].values())
        sim = np.array([max(sum(right(s, w) for s, w in zip(v, ws)) for v in hit.values())
                        for ws in ([set(rng.permutation(len(g[1]))[:len(g[2])]) for g in G] for _ in range(3000))])
        R[q]["_best of all by luck"] = {"best": best, "p": round(float((sim >= best - 1e-9).mean()), 3), "median best by luck": float(np.median(sim))}
    for q in ("E4", "E5", "E6"):
        y = np.array([g[3] for g in Q[q]])
        for m in NAMES[:-1]:
            s = [S[str(g[2][0])].get(m) for g in Q[q]]
            if any(x is None for x in s):
                continue
            r, p = spearmanr(s, y)
            R.setdefault(q, {})[m] = {"rho": round(float(r), 2), "p": round(float(p), 3), "n": len(y)}
    # the existing 5 of 7: own against pool where the owner's "closest" was one of the two and the line is played
    seven = {}
    for m in NAMES[:-1]:
        k = [(S[str(g[2][1])].get(m), S[str(g[2][2])].get(m), g[3]) for g in Q["E1a"] if g[0] in "20 42 48 54 57 52 59".split()]
        ob = {g[0]: g[3] for g in Q["E1b"]}
        k = [(a, b, ob[g[0]]) for (a, b, _), g in zip(k, [g for g in Q["E1a"] if g[0] in "20 42 48 54 57 52 59".split()]) if a is not None]
        if k:
            seven[m] = f"{sum((a > b) == (w == 1) for a, b, w in k)}/{len(k)}"
    R["seven"] = seven
    (M / "owner-report.json").write_text(json.dumps(R, indent=1))
    for q, r in R.items():
        print("##", q)
        for m, v in r.items():
            print("  ", m.ljust(22), v)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
