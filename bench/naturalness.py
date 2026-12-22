"""Naturalness benchmark for speech clips ("VMAF for speech", owner 2026-12-22): signal MOS predictors plus a
language-agnostic, text-free PROSODY plausibility part measured against a reference corpus.

  (venv/mos) naturalness.py DIR_OR_FILES... --out scores.json [--metrics utmos,dnsmos,distill,squim,prosody]
                            [--ref prosody_ref.json] [--build-ref prosody_ref.json]

Signal MOS (all no-reference, 16 kHz mono, higher = better, scale ~1-5 unless noted):
  utmos    UTMOS22 strong (SSL wav2vec2 + listener head, VoiceMOS 2022 winner; English TTS MOS: "how natural").
  dnsmos   DNSMOS P.835 (ONNX): sig (speech distortion), bak (background noise), ovrl (overall), p808 (overall, P.808).
  distill  Distill-MOS (Microsoft 2025, distilled from an XLS-R = multilingual-SSL MOS teacher).
  squim    torchaudio SQUIM objective: no-reference estimates of STOI (0-1), PESQ (1-4.5), SI-SDR (dB).
Prosody (lower = more corpus-like): features from pitch_track.track + intensity peaks as syllable nuclei (no text, no
language model), each turned into a robust z-score against the reference corpus (median / 1.4826*MAD); the clip's
"pdist" is the RMS of the clipped z-scores. Build the reference once from corpus wavs with --build-ref.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SR = 16000
AUDIO = (".wav", ".mp3", ".flac", ".ogg")


def files_of(args):
    out = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            out += sorted(str(x) for x in p.iterdir() if x.suffix.lower() in AUDIO)
        elif any(c in a for c in "*?["):
            out += sorted(glob.glob(a))
        else:
            out.append(a)
    return out


def load(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


# ---------- signal MOS ----------

class Utmos:
    def __init__(self):
        import torch
        self.t = torch
        # the hub repo has its own top-level "speechmos" package, which clashes with pip speechmos (DNSMOS): load it
        # with the pip one moved aside, then put the pip one back
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "speechmos" or k.startswith("speechmos.")}
        self.m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
        for k in [k for k in sys.modules if k == "speechmos" or k.startswith("speechmos.")]:
            sys.modules.pop(k)
        sys.path[:] = [x for x in sys.path if "tarepan_SpeechMOS" not in x]
        sys.modules.update(saved)

    def __call__(self, y):
        with self.t.no_grad():
            return {"utmos": float(self.m(self.t.from_numpy(y)[None], SR)[0])}


class Dnsmos:
    def __init__(self):
        from speechmos import dnsmos
        self.d = dnsmos

    def __call__(self, y):
        y = y / max(1e-6, np.abs(y).max()) * 0.9 if np.abs(y).max() > 1 else y
        r = self.d.run(y, sr=SR)
        return {"dns_sig": r["sig_mos"], "dns_bak": r["bak_mos"], "dns_ovrl": r["ovrl_mos"], "dns_p808": r["p808_mos"]}


class Distill:
    def __init__(self):
        import torch
        import distillmos
        self.t = torch
        self.m = distillmos.ConvTransformerSQAModel().eval()

    def __call__(self, y):
        with self.t.no_grad():
            return {"distill": float(self.m(self.t.from_numpy(y)[None])[0])}


class Squim:
    def __init__(self):
        import torch
        import torchaudio
        self.t = torch
        self.m = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()

    def __call__(self, y):
        with self.t.no_grad():
            stoi, pesq, sisdr = self.m(self.t.from_numpy(y)[None])
        return {"sq_stoi": float(stoi[0]), "sq_pesq": float(pesq[0]), "sq_sisdr": float(sisdr[0])}


# ---------- prosody (text-free, language-agnostic) ----------

PFEATS = {  # name: what it is
    "rate": "syllable nuclei per second of phonation (pauses > 0.25 s removed)",
    "ioi_sd": "SD of log intervals between neighbouring nuclei inside a phrase (rhythm irregularity)",
    "ioi_max": "largest |log(interval / median interval)| (one oddly stretched or squeezed syllable)",
    "final_len": "log(last nucleus' voiced stretch / median stretch) (final lengthening)",
    "range": "pitch range p95-p5 of voiced frames, st",
    "jump_med": "median |st change| between neighbouring nuclei",
    "jump_max": "largest |st change| between neighbouring nuclei",
    "final_move": "pitch movement over the last 0.15 s of voicing, st (minus = fall)",
    "micro": "share of 10 ms voiced steps over 1.5 st (glitches, PSOLA/VC artefacts)",
    "vfrac": "voiced share of the speech span",
}


def prosody_features(y):
    import parselmouth
    from pitch_track import track
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    t, hz, db = track(snd)
    st = np.where(hz > 0, 12 * np.log2(np.where(hz > 0, hz, 1) / 100.0), np.nan)
    v = np.isfinite(st)
    if v.sum() < 10:
        return None
    med = np.nanmedian(st)
    st = st - med
    # speech span: first..last frame within 30 dB of the loudest
    loud = np.where(db > -30)[0]
    a, b = loud[0], loud[-1]
    # nuclei: local maxima of smoothed intensity in voiced frames, prominence >= 2 dB on both sides, >= 0.08 s apart
    sm = np.convolve(db, np.ones(5) / 5, mode="same")
    cand = [k for k in range(a + 1, b) if v[k] and sm[k] >= sm[k - 1] and sm[k] > sm[k + 1] and sm[k] > -25]
    nuc = []
    for k in cand:
        if nuc:
            dip = sm[nuc[-1]:k + 1].min()
            if t[k] - t[nuc[-1]] < 0.08 or min(sm[nuc[-1]], sm[k]) - dip < 2:
                if sm[k] > sm[nuc[-1]]:
                    nuc[-1] = k
                continue
        nuc.append(k)
    if len(nuc) < 3:
        return None
    # voiced stretches (pause = >= 0.25 s unvoiced)
    runs, k = [], a
    while k <= b:
        if v[k]:
            j = k
            while j + 1 <= b and v[j + 1]:
                j += 1
            runs.append((k, j))
            k = j + 1
        else:
            k += 1
    pause = 0.0
    for (_, e0), (s1, _) in zip(runs, runs[1:]):
        if t[s1] - t[e0] >= 0.25:
            pause += t[s1] - t[e0]
    phon = max(0.2, t[b] - t[a] - pause)
    tn = t[nuc]
    ioi = np.diff(tn)
    ioi = ioi[ioi < 0.6]  # within a phrase
    lio = np.log(ioi) if len(ioi) else np.array([0.0])
    # per-nucleus pitch: median over +-30 ms
    pn = np.array([np.nanmedian(st[max(k - 3, 0):k + 4]) if np.isfinite(st[max(k - 3, 0):k + 4]).any() else np.nan
                   for k in nuc])
    pn = pn[np.isfinite(pn)]
    jumps = np.abs(np.diff(pn)) if len(pn) > 1 else np.array([0.0])
    vs = st[v]
    runs = [r for r in runs if t[r[1]] - t[r[0]] >= 0.05] or runs  # drop voicing blips
    lens = np.array([t[e] - t[s] + 0.01 for s, e in runs])
    last_run = runs[-1]
    tail = st[max(last_run[0], last_run[1] - 15):last_run[1] + 1]
    tail = tail[np.isfinite(tail)]
    fm = float(np.median(tail[-4:]) - np.median(tail[:4])) if len(tail) >= 6 else 0.0
    dst = np.abs(np.diff(st))
    dst = dst[np.isfinite(dst)]
    return {
        "rate": len(nuc) / phon,
        "ioi_sd": float(np.std(lio)),
        "ioi_max": float(np.max(np.abs(lio - np.median(lio)))),
        "final_len": float(np.log(lens[-1] / np.median(lens))),
        "range": float(np.percentile(vs, 95) - np.percentile(vs, 5)),
        "jump_med": float(np.median(jumps)),
        "jump_max": float(np.max(jumps)),
        "final_move": fm,
        "micro": float((dst > 1.5).mean()) if len(dst) else 0.0,
        "vfrac": float(v[a:b + 1].mean()),
        "n_nuc": len(nuc),
    }


def pdist(f, ref, clip=4.0):
    z = {}
    for k in PFEATS:
        m, s = ref[k]["med"], ref[k]["scale"]
        z[k] = float(np.clip((f[k] - m) / s, -clip, clip))
    return float(np.sqrt(np.mean([x * x for x in z.values()]))), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default="utmos,dnsmos,distill,squim,prosody")
    ap.add_argument("--ref", default=os.path.expanduser("~/.cache/lektor-bench/learn/mos/prosody_ref_nemo.json"))
    ap.add_argument("--build-ref", help="write a prosody reference (robust stats) from the inputs to this path")
    ap.add_argument("--threads", type=int, default=2, help="torch/onnx threads (laptop is shared: keep it low)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    try:
        import torch
        torch.set_num_threads(a.threads)
    except ImportError:
        pass
    mets = a.metrics.split(",")
    files = files_of(a.inputs)
    models = []
    for name, cls in (("dnsmos", Dnsmos), ("utmos", Utmos), ("distill", Distill), ("squim", Squim)):
        if name in mets and not a.build_ref:
            t0 = time.time()
            models.append((name, cls()))
            print(f"loaded {name} in {time.time() - t0:.1f}s", file=sys.stderr)
    ref = None
    if "prosody" in mets and not a.build_ref and os.path.exists(a.ref):
        ref = json.load(open(a.ref))
    res = {}
    for i, f in enumerate(files):
        y = load(f)
        r = {"dur": round(len(y) / SR, 3)}
        for name, m in models:
            try:
                r.update({k: round(float(v), 4) for k, v in m(y).items()})
            except Exception as e:  # keep going on one bad file
                r[name + "_err"] = str(e)[:200]
        if "prosody" in mets or a.build_ref:
            pf = prosody_features(y)
            if pf:
                r["pros"] = {k: round(float(v), 4) for k, v in pf.items()}
                if ref:
                    d, z = pdist(pf, ref)
                    r["pdist"] = round(d, 3)
                    r["pz"] = {k: round(v, 2) for k, v in z.items()}
        res[f] = r
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(files)}", file=sys.stderr, flush=True)
            json.dump(res, open(a.out + ".part", "w"))  # partial results survive a timeout
    if a.build_ref:
        rows = [r["pros"] for r in res.values() if "pros" in r]
        ref = {"n": len(rows), "feats": PFEATS}
        for k in PFEATS:
            x = np.array([r[k] for r in rows])
            m = float(np.median(x))
            s = float(1.4826 * np.median(np.abs(x - m))) or float(np.std(x)) or 1.0
            ref[k] = {"med": m, "scale": s, "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}
        json.dump(ref, open(a.build_ref, "w"), indent=1)
        print(f"reference from {len(rows)} clips -> {a.build_ref}", file=sys.stderr)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
