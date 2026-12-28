"""Can the meter hear air in the voice, an unsteady voice and a closed jaw? Tried on nEMO, where the same people say the same sentences in several emotions. Usage: x BENCH
nEMO is overplayed and gives NO rules for speaking (owner); here it only checks the instruments. Every number: emotion minus neutral, same person and same sentence, same vowels, in that person's neutral spreads; mean over speakers, + how many of the speakers go the same way."""
import json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, parselmouth
N = Path(sys.argv[2]).expanduser() / "corpora/nEMO"; SR = 16000
K = ["H1-H2 (air)", "CPP (clear tone)", "HNR", "tilt (soft)", "F1 (open jaw)", "F1 of a, e", "level swing in vowel", "pitch shake", "closeness of s, z hiss", "syllables per s", "vowel fades out"]


def one(r):
    try: s = parselmouth.Sound(str(N / "wav" / (r["file_id"] + ".wav"))).convert_to_mono().resample(SR)
    except Exception: return None
    x = s.values[0]; p = s.to_pitch_ac(.01, 65, pitch_ceiling=600); hz = p.selected_array["frequency"]; tp = p.xs(); fm = s.to_formant_burg(.01, 5, 5000 if r["gender"] == "male" else 5500, .025, 50); hn = s.to_harmonicity_cc(.01, 75); O = defaultdict(list); w = np.hanning(1024); n = 0; T = []
    for word, sp in zip(r["words"], r["spans"]):
        L = [(a * r["fr"], b * r["fr"], q) for a, b, q in sp]; T += [L[0][0], L[-1][1]] if L else []
        for k, c in enumerate(word[:len(L)]):
            a, b, q = L[k]; e = min(L[k + 1][0] if k + 1 < len(L) else b + .08, a + .16); n += c in "aeouyąęó"
            if c in "sz" and q > .8:
                y = x[int(a * SR) - 256:int(a * SR) + 256]
                if len(y) == 512: A = np.abs(np.fft.rfft(y * np.hanning(512))) ** 2; f = np.fft.rfftfreq(512, 1 / SR); g = f > 1500; O[c, "s"].append((f[g] * A[g]).sum() / A[g].sum())
            if c not in "aeouyi" or q < .7: continue
            t = np.arange(a, e, .01); h = np.interp(t, tp, hz); h = np.array([hz[np.abs(tp - u).argmin()] for u in t]); m = h > 0
            if m.sum() < 4: continue
            db = []; V = []
            for u, f0 in zip(t[m], h[m]):
                i = int(u * SR); y = x[max(0, i - 512):i + 512]
                if len(y) < 1024: continue
                A = np.abs(np.fft.rfft(y * w, 4096)); D = 20 * np.log10(A + 1e-9); df = SR / 4096; pk = lambda g: D[int(g * .9 / df):int(g * 1.1 / df) + 2].max(); c0 = np.fft.irfft(np.log(np.abs(np.fft.rfft(y * w)) + 1e-9)); q0 = c0[int(SR / 500):int(SR / 70)]; j = np.arange(len(q0)); fr = np.arange(len(A)) * df
                V.append((pk(f0) - pk(2 * f0), (q0 - np.polyval(np.polyfit(j, q0, 1), j)).max(), hn.get_value(u), 10 * np.log10((A[fr < 1000] ** 2).sum() / (A[(fr > 1000) & (fr < 4000)] ** 2).sum()), fm.get_value_at_time(1, u))); z = x[i - 80:i + 80]; db.append(10 * np.log10((z ** 2).mean() + 1e-10))
            if len(V) < 4: continue
            st = 12 * np.log2(h[m] / 100); d2 = np.abs(np.diff(st, 2)); O[c, "v"].append([*np.nanmedian(np.array(V, float), 0), np.std(np.diff(db)), np.median(d2) if len(d2) else np.nan, np.mean(db[-2:]) - np.max(db)])
    return (r["speaker_id"], r["emotion"], r["normalized_text"], {k: np.nanmean(v, 0) for k, v in O.items()}, n / max(.3, max(T) - min(T)) if T else np.nan)


def flat(o):
    """One vector per clip and letter -> dict (letter, measure) -> value."""
    D = {}
    for (c, k), v in o[3].items():
        if k == "s": D[c, 8] = v
        else:
            for i, j in enumerate((0, 1, 2, 3, 4)): D[c, j] = v[i]
            if c in "ae": D[c, 5] = v[4]
            D[c, 6], D[c, 7], D[c, 10] = v[5], v[6], v[7]
    D["", 9] = o[4]; return D


if __name__ == "__main__":
    M = {r["file_id"]: r for r in map(json.loads, open(N / "meta.jsonl"))}; R = [{**M[r["file_id"]], **r} for r in map(json.loads, open(N / "fa.jsonl")) if r["file_id"] in M]; txt = sorted({r["normalized_text"] for r in R}); keep = set(txt[::2]); R = [r for r in R if r["normalized_text"] in keep]
    with Pool(8) as p: X = [o for o in p.map(one, R, 8) if o]
    G = {(s, e, t): flat(o) for o in X for s, e, t in [o[:3]]}; E = sorted({k[1] for k in G} - {"neutral"}); SP = sorted({k[0] for k in G}); sd = defaultdict(list)
    for (s, e, t), d in G.items():
        if e == "neutral":
            for k, v in d.items(): sd[s, k].append(v)
    print(len(X), "clips,", len(SP), "speakers\n" + " " * 26 + "".join(f"{e:>17s}" for e in E))
    for j, name in enumerate(K):
        row = ""
        for e in E:
            per = []
            for s in SP:
                z = [(v - G[s, "neutral", t][k]) / (np.nanstd(sd[s, k]) + 1e-9) for (s2, e2, t), d in G.items() if s2 == s and e2 == e and (s, "neutral", t) in G for k, v in d.items() if k[1] == j and k in G[s, "neutral", t] and len(sd[s, k]) > 5]; z = np.array(z); z = z[np.isfinite(z)]
                if len(z) > 10: per.append(np.mean(np.clip(z, -4, 4)))
            per = np.array(per); row += f"{per.mean():+9.2f} ({(np.sign(per) == np.sign(per.mean())).sum()}/{len(per)})  "
        print(f"{name:26s}{row}")
