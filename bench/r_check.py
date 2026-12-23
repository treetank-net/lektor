"""Is the "r" / "ł" still Polish after voice conversion? (owner 2026-12-23 09:17: "stlasznie", "dłogi", "naphawdę")
Per "r" of the text, on the clip: F3 minimum (English approximant r pulls F3 under ~2000 Hz, Polish tapped r does not)
and the MMS aligner's evidence for the letter r against l / w (log-prob difference, higher = clearer r).
(venv/od) r_check.py: Edge before VC vs VC with a clean Polish voice vs VC with the film voice, same clips."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
B = Path("~/.cache/lektor-bench").expanduser()
K = B / "out/film/word-prosody-corpus"


def one(job):
    import parselmouth, torch, torchaudio
    import abs_loop as AL
    torch.set_num_threads(2)
    key, p, text = job
    F = AL._fa()
    sr = F["b"].sample_rate
    s = parselmouth.Sound(str(p))
    s = (s.convert_to_mono() if s.n_channels > 1 else s).resample(sr)
    with torch.inference_mode():
        em, _ = F["model"](torch.from_numpy(s.values.astype(np.float32)))
        lp = torch.log_softmax(em[0], -1)
        rom = text.lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz"))
        words = [w for w in "".join(c if c.isalpha() else " " for c in rom).split()]
        ids = [F["dic"][c] for w in words for c in w]
        al, sc = torchaudio.functional.forced_align(lp[None], torch.tensor([ids]))
        sp = torchaudio.functional.merge_tokens(al[0], sc[0].exp())
    dt = s.duration / lp.shape[0]
    fm = s.to_formant_burg(time_step=0.005, max_number_of_formants=5, maximum_formant=5000 if key[2] == "m" else 5500)
    out, k = [], 0
    for w in words:
        for c in w:
            if c == "r":
                a, b = sp[k].start, sp[k].end
                z = lp[max(a - 1, 0):b + 1]
                ev = float(z[:, F["dic"]["r"]].max() - max(z[:, F["dic"]["l"]].max(), z[:, F["dic"]["w"]].max()))
                t = np.arange((a - 1) * dt, (b + 2) * dt, 0.005)
                f3 = [fm.get_value_at_time(3, x) for x in t]
                f3 = [x for x in f3 if x == x]
                out.append((w, ev, min(f3) if f3 else None))
            k += 1
    return key, out


if __name__ == "__main__":
    plan = {l["id"]: l for l in json.load(open(B / "out/film/dub-profile/plan.json"))["lines"]}
    meta = {d["file_id"]: d for d in map(json.loads, open(B / "corpora/nEMO/meta.jsonl"))}
    J, C = [], B / "learn/cross"
    for p in sorted((C / "vc-in/src").glob("*.wav")):
        kind, i = p.stem.split("-", 1)
        if kind == "film":
            text, g = " ".join(w[0] for w in json.load(open(K / f"{i}-edge.json"))), "f" if "Zofia" in plan[int(i)]["voice"] else "m"
        else:
            text, g = meta[i]["raw_text"], meta[i]["gender"][0]
        if "r" not in text.lower():
            continue
        for v, q in (("edge", p), ("clean", C / f"vc-out/{p.stem}__clean.wav"), ("film", C / f"vc-out/{p.stem}__film.wav")):
            J.append(((p.stem, v, g), q, text))
    os.environ["OMP_NUM_THREADS"] = "2"
    with ProcessPoolExecutor(3) as ex:
        R = dict(ex.map(one, J, chunksize=5))
    S = {v: [] for v in ("edge", "clean", "film")}
    for p in sorted({k[0] for k in R}):
        g = next(k[2] for k in R if k[0] == p)
        for n, (w, *_ ) in enumerate(R[(p, "edge", g)]):
            row = [R[(p, v, g)][n] for v in S]
            for v, x in zip(S, row):
                S[v].append(x[1:])
            print(f"{p:24}{w:14}", *(f"{v} ev {x[1]:+5.1f} F3 {x[2] or 0:5.0f} |" for v, x in zip(S, row)))
    for v, x in S.items():
        print(v, "n", len(x), "median evidence", round(float(np.median([a for a, _ in x])), 1), "median F3 min", round(float(np.median([b for _, b in x if b]))),
              "share F3 < 2000:", round(float(np.mean([b < 2000 for _, b in x if b])), 2))
