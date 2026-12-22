"""Formant part of the naturalness benchmark (owner, 23:30: "formants may matter"). Cheap and language-agnostic: reads
vowel nuclei (n0/n1) from a bank-format jsonl (bench/pl_align.py), measures F1/F2 with Praat (Burg) in each nucleus,
and z-scores per-clip features against a reference bank of the same voice class (male/female by the clip's median
pitch, < 165 Hz = low voice), so no speaker labels are needed for our clips.

  naturalness_formants.py REF_BANK REF_WAVDIR CLIPS_BANK CLIPS_WAVDIR [--nref 300] [--out JSON]

Per clip (all in Bark, so male/female vowel spaces are comparable):
  disp    vowel-space dispersion: mean distance of the vowel tokens' (F1, F2) from the clip's centroid
          (an area proxy that works with few vowels; reduced = mumbled/flattened, large = over-articulated or errors)
  jitter  median |frame-to-frame change| of F2 inside nuclei (5 ms steps): PSOLA/VC smearing shows as jumps
  wiggle  in long nuclei (>= 0.10 s): SD of F1/F2 around a straight line over the middle 60 % (a smooth transition is
          near-linear; warbling is not)
z = (x - reference median) / (1.4826 * MAD) within the voice class; fz = RMS of the three z (lower = more corpus-like).
"""
import argparse
import json
import os
import sys

import numpy as np
import parselmouth

VOW = "aeiouyąęó"


def bark(f):
    return 13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def vowel_of(syl):
    for c in syl.lower():
        if c in VOW:
            return {"ó": "u", "ą": "o", "ę": "e"}.get(c, c)
    return None


def spectral(u, snd):
    """Reference-free spectral features (owner, 23:50: Fourier/spectrogram): flux at syllable joins vs inside
    syllables, high-band ratio, spectral tilt, harmonics-to-noise level and spread over voiced frames."""
    s16 = snd.resample(16000)
    y = s16.values[0]
    n, hop = 512, 160
    if len(y) < n * 2:
        return {}
    fr = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * np.hanning(n)
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-10
    fq = np.fft.rfftfreq(n, 1 / 16000)
    t = (np.arange(len(S)) * hop + n / 2) / 16000
    L = 10 * np.log10(S)
    flux = np.r_[0, np.sqrt(np.mean(np.diff(L, axis=0) ** 2, axis=1))]
    e = L.max(1)
    loud = e > e.max() - 30
    h = s16.to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
    hn = np.array([h.get_value(x) if h.get_value(x) is not None else np.nan for x in t])
    voiced = loud & (hn > 2)
    ss = [sy for w in u["words"] for sy in w["syl"]]
    joins = [sy["t1"] for sy in ss[:-1]]
    inner = [(sy["t0"] + sy["t1"]) / 2 for sy in ss]
    def at(ts):  # flux max over +-1 frame around each time
        k = np.clip(np.round((np.array(ts) * 16000 - n / 2) / hop).astype(int), 1, len(flux) - 2)
        return np.maximum(np.maximum(flux[k - 1], flux[k]), flux[k + 1])
    out = {}
    if joins:
        out["join_flux"] = float(np.log(np.median(at(joins)) / max(np.median(at(inner)), 1e-6)))
    if voiced.sum() >= 5:
        P = S[voiced]
        lo, hi = P[:, (fq >= 100) & (fq < 4000)].sum(1), P[:, fq >= 4000].sum(1)
        out["hf_ratio"] = float(np.median(10 * np.log10(hi / lo)))
        band = (fq >= 100) & (fq <= 4000)
        X = np.log2(fq[band])
        out["tilt"] = float(np.median([np.polyfit(X, row[band], 1)[0] for row in L[voiced]]))  # dB per octave
        out["hnr"] = float(np.nanmedian(hn[voiced]))
        out["hnr_sd"] = float(np.nanstd(hn[voiced]))
    return out


FEATS = ("disp", "jitter", "wiggle", "join_flux", "hf_ratio", "tilt", "hnr", "hnr_sd")


def feats(u, wav):
    snd = parselmouth.Sound(wav)
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    low = (u.get("med_hz") or 150) < 165
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5, maximum_formant=5000 if low else 5500,
                             window_length=0.025)
    toks, jit, wig = [], [], []
    for w in u["words"]:
        for s in w["syl"]:
            v = vowel_of(s["syl"])
            n0, n1 = s.get("n0"), s.get("n1")
            if v is None or n0 is None or n1 - n0 < 0.04:
                continue
            ts = np.arange(n0 + 0.01, n1 - 0.01, 0.005)
            f1 = np.array([fm.get_value_at_time(1, t) for t in ts], float)
            f2 = np.array([fm.get_value_at_time(2, t) for t in ts], float)
            ok = np.isfinite(f1) & np.isfinite(f2)
            if ok.sum() < 4:
                continue
            b1, b2 = bark(f1[ok]), bark(f2[ok])
            mid = slice(len(b1) // 4, max(len(b1) * 3 // 4, len(b1) // 4 + 1))
            toks.append((v, float(np.median(b1[mid])), float(np.median(b2[mid]))))
            jit.append(float(np.median(np.abs(np.diff(b2)))))
            if n1 - n0 >= 0.10 and ok.sum() >= 10:
                k0, k1 = int(len(b1) * 0.2), int(len(b1) * 0.8)
                x = np.arange(k1 - k0)
                r = []
                for b in (b1[k0:k1], b2[k0:k1]):
                    p = np.polyfit(x, b, 1)
                    r.append(np.std(b - np.polyval(p, x)))
                wig.append(float(np.mean(r)))
    if len(toks) < 4:
        return None
    P = np.array([[a, b] for _, a, b in toks])
    disp = float(np.mean(np.linalg.norm(P - P.mean(0), axis=1)))
    return {"low": low, "disp": disp, "jitter": float(np.median(jit)),
            "wiggle": float(np.median(wig)) if wig else None, "n_vow": len(toks), **spectral(u, snd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("refwav")
    ap.add_argument("clips")
    ap.add_argument("clipwav")
    ap.add_argument("--nref", type=int, default=300)
    ap.add_argument("--exclude", help="json list of file_ids to leave out of the reference")
    ap.add_argument("--out")
    a = ap.parse_args()
    ex = set(json.load(open(a.exclude))) if a.exclude else set()
    ref = []
    for l in open(a.ref):
        u = json.loads(l)
        if u["file_id"] in ex:
            continue
        ref.append(u)
    rng = np.random.default_rng(0)
    ref = [ref[i] for i in rng.permutation(len(ref))[:a.nref]]
    R = [f for f in (feats(u, f"{a.refwav}/{u['file_id']}.wav") for u in ref) if f]
    stat = {}
    for low in (True, False):
        rr = [f for f in R if f["low"] == low]
        for k in FEATS:
            x = np.array([f[k] for f in rr if f.get(k) is not None])
            m = float(np.median(x))
            stat[(low, k)] = (m, float(1.4826 * np.median(np.abs(x - m))) or 1.0, len(x))
    print("reference:", {f"{'low' if l else 'high'}/{k}": (round(m, 3), round(s, 3), n) for (l, k), (m, s, n) in stat.items()},
          file=sys.stderr)
    res = {}
    for l in open(a.clips):
        u = json.loads(l)
        p = f"{a.clipwav}/{u['file_id']}.wav"
        f = feats(u, p if os.path.exists(p) else f"{a.refwav}/{u['file_id']}.wav")
        if not f:
            continue
        z = {k: (f[k] - stat[(f["low"], k)][0]) / stat[(f["low"], k)][1] for k in FEATS if f.get(k) is not None}
        f["z"] = z
        f["fz"] = float(np.sqrt(np.mean([v * v for v in z.values()])))
        res[u["file_id"]] = f
    groups = {}
    for k, f in res.items():
        g = k.split("_", 1)[1]
        groups.setdefault(g if g in ("edge", "dirgpre", "cdirg") else "human", []).append(f)
    print("| set | n | low voice | " + " | ".join(f"{k} (z)" for k in FEATS) + " | fz |")
    print("|---|---|---|" + "---|" * (len(FEATS) + 1))
    for g, fs in groups.items():
        c = lambda k: (np.median([f[k] for f in fs if f.get(k) is not None]), np.median([f["z"][k] for f in fs if k in f["z"]]))
        cells = " | ".join(f"{m:.2f} ({zz:+.1f})" for m, zz in (c(k) for k in FEATS))
        print(f"| {g} | {len(fs)} | {sum(f['low'] for f in fs)} | {cells} | {np.median([f['fz'] for f in fs]):.2f} |")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
