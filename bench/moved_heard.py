"""How much of the move of a sample reaches the recording: pitch and formants of half and low against full, line by line, in semitones, beside the same for the samples. Usage (venv/od): moved_heard.py BENCH -> out/likes-moved/heard.json"""
import json, sys
from pathlib import Path
import numpy as np, parselmouth
B = Path(sys.argv[1]).expanduser(); D = B / "projects/cellar-near/out/likes_clean"; M = B / "projects/cellar-match"; Q = dict(full=M, half=B / "projects/cellar-near", low=B / "projects/cellar-far")
who = {l[0]: l[1] for l in json.load(open(M / "lines.json"))}; names = dict(S0="Harry", S1="Ben", S2="Tom")
def look(f):  # median pitch and median F1-F4 over the voiced moments
    s = parselmouth.Sound(str(f)); p = s.to_pitch_ac(pitch_floor=60., pitch_ceiling=400.); h = p.selected_array["frequency"]; t = p.xs()[h > 0]; F = s.to_formant_burg(maximum_formant=5000.)
    return [float(np.median(h[h > 0]))] + [float(np.nanmedian([F.get_value_at_time(i, x) for x in t])) for i in (1, 2, 3, 4)]
st = lambda a, b: 12 * np.log2(np.array(a) / np.array(b)); R = {}
for k in sorted({f.name[:4] for f in D.glob("*-low.wav")}):
    a = look(D / f"{k}-full.wav"); r = look(M / f"out/run_in/ref/match-{k}.wav")
    for l in ("half", "low"):
        q = next(i["ref"] for i in json.load(open(Q[l] / "out/run_in/manifest.json"))["items"] if i["out"] == f"{k}-0.wav"); R.setdefault((who[str(int(k))], l), []).append((st(look(D / f"{k}-{l}.wav"), a), st(look(Q[l] / "out/run_in" / q), r)))
out = {}; g = np.random.default_rng(1)
print("semitones against full: pitch | formants (mean of F1-F4) ; 95 % range over the lines")
for (w, l), X in sorted(R.items()):
    c = lambda j: (lambda V: [(round(float(v.mean()), 2), *np.round(np.percentile([g.choice(v, len(v)).mean() for _ in range(2000)], [2.5, 97.5]), 2).tolist()) for v in (V[:, 0], V[:, 1:].mean(1))])(np.array([x[j] for x in X]))
    out[f"{names[w]} {l}"] = dict(n=len(X), recording=c(0), sample=c(1)); print(names[w], l, len(X), "lines: recording", *c(0), "| sample", *c(1))
json.dump(out, open(B / "out/likes-moved/heard.json", "w"), indent=1)
