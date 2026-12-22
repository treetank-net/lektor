"""Which way of putting a human's melody and lengths on Edge sounds least processed? (owner 2026-12-23 00:19: the
transplant sounds unnatural even with the perfect score.) The 16 lines of the ceiling test, several variants:
  edge     Edge as is                                  psola    Edge through PSOLA with nothing changed (tool floor)
  cur      every syllable forced to the human's length, no limit (what the ceiling page had)
  rm       cur, but Edge speaks at the human's tempo first (rate match), so PSOLA stretches less
  rmlim    rm + per-syllable stretch limited to 0.67-1.5
  rmvow    rmlim + the vowel takes most of the stretch, consonants little (f ** 0.35)
  pitch    rate match + melody only, Edge's own syllable lengths
usage: (venv/od) transplant_ab.py OUT_DIR [VARIANT,...] -> OUT_DIR/{VARIANT}/<fid>.wav + stretch.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import abs_loop as AL  # noqa: E402

BASE = {**AL.DEFAULT, "pitch": "full"}
VAR = {"cur": {}, "rm": {"rate": "match"}, "rmlim": {"rate": "match", "smin": 0.67, "smax": 1.5},
       # round 2: which way of laying the melody costs least (all: Edge's own lengths, rate matched)
       "p_slope": {"rate": "match", "dur": "none", "pitch": "slope"},
       "p_sm": {"rate": "match", "dur": "none", "smooth": 0.06},
       "p_micro": {"rate": "match", "dur": "none", "pitch": "flat", "smooth": 0.06, "micro": 1.0},
       "p_half": {"rate": "match", "dur": "none", "pitch": "flat", "smooth": 0.06, "micro": 1.0, "gain": 0.5},
       "p_flat": {"rate": "match", "dur": "none", "pitch": "flat", "gain": 0.0},
       "rmvow": {"rate": "match", "smin": 0.67, "smax": 1.5}, "pitch": {"rate": "match", "dur": "none"}}


def vowel_map(orig, exp=0.35):
    """time_map whose syllables are split into consonants (factor f ** exp) and nucleus (the rest of the length)."""
    def f(E, H, P):
        out = []
        for s in orig(E, H, P):
            a, b, q = s[:3]
            syl = next((y for y in E["syl"] if abs(y["t0"] - a) < 1e-6 and abs(y["t1"] - b) < 1e-6), None)
            if syl is None:
                out.append((a, b, q))
                continue
            n0, n1 = max(a, syl["n0"]), min(b, syl["n1"])
            dv, dc = n1 - n0, (b - a) - (n1 - n0)
            if dv < 0.02:
                out.append((a, b, q))
                continue
            qc = q ** exp
            qv = float(np.clip((q * (b - a) - qc * dc) / dv, 0.5, 2.0))
            out += [x for x in ((a, n0, qc), (n0, n1, qv), (n1, b, qc)) if x[1] - x[0] > 1e-3]
        return out
    return f


def main():
    out = Path(sys.argv[1]).expanduser()
    if len(sys.argv) > 2:  # only these variants
        for v in [v for v in VAR if v not in sys.argv[2].split(",")]:
            VAR.pop(v)
    M = AL.meta()
    ids = [i["out"][:-9] for i in json.loads((AL.LEARN / "vc-in/manifest.json").read_text())["items"]
           if i["out"].endswith("__abs.wav")]
    orig, st = AL.time_map, {}
    for v in ("edge", "psola", *VAR):
        (out / v).mkdir(parents=True, exist_ok=True)
    for fid in ids:
        H = AL.human(fid, M)
        E0 = AL.edge(fid, M, 0)
        E0["snd"].save(str(out / "edge" / f"{fid}.wav"), "WAV")
        AL.resynth_full(E0["snd"], lambda t, old: old, None).save(str(out / "psola" / f"{fid}.wav"), "WAV")
        for v, p in VAR.items():
            P = {**BASE, **p}
            E = AL.edge(fid, M, P["rate"])
            if len(E["syl"]) != len(H["syl"]):
                print("syllable mismatch", fid, v)
                continue
            AL.time_map = vowel_map(orig) if v == "rmvow" else orig
            snd, segs, _ = AL.transplant(E, H, P)
            snd.save(str(out / v / f"{fid}.wav"), "WAV")
            fs = [s[2] for s in segs]
            st.setdefault(v, {})[fid] = {"rate": E["rate"], "max": max(fs), "min": min(fs), "dur": snd.duration,
                                         "human": H["syl"][-1]["t1"] - H["syl"][0]["t0"]}
        print(fid, flush=True)
    (out / f"stretch{'-' + sys.argv[2] if len(sys.argv) > 2 else ''}.json").write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
