"""Question 4 of notes/learning/corpus-plan.md: how do short words at the start of a sentence move ("no", "tak")? Two plays, acted dialogue. Usage: x BENCH
move = pitch in the last third of the word minus the first third, st; next = pitch of the next word's stressed vowel minus the end of the opener; gap = silence after it, s. 95 % intervals: bootstrap over occurrences."""
import json, re, sys
from pathlib import Path
import numpy as np
from pl_syl import pl_syllables
C = Path(sys.argv[2]).expanduser() / "corpora/play"; F = {"dulska": ["moralnosc-pani-dulskiej_001_akt-i", "moralnosc-pani-dulskiej_002_akt-ii", "moralnosc-pani-dulskiej_003_akt-iii"], "rozmowy": ["benedictsson-rozmowy-przez-telefon"]}
VOW = "aeiouyąęó"


def words(play, kind="cue"):
    """Pitch comes from play_creak.py when it was run (weak low voice not read as an octave down). Every spoken word with the mark written after it, its times, and the next word of the same speech."""
    PZ = [np.load(C / f"{f}.pitch.npz") for f in F[play]]; G = [C / f"{f}.melody.npz" for f in F[play]]; PZ = [(np.load(g)["hz"] if g.exists() else z["hz"], z["db"]) for z, g in zip(PZ, G)]; R = [json.loads(l) for l in open(C / f"{play}.jsonl")]; out = []
    for p, r in enumerate(R):
        if r["kind"] != kind: continue
        marks = [m.group(2) for m in re.finditer(r"([^\W\d_’]+)([^\w]*)", r["text"])]
        if len(marks) != len(r["words"]): continue
        for q, (w, m) in enumerate(zip(r["words"], marks)): out.append(dict(play=play, who=r["who"], cue=r["cue"] if kind == "cue" else -p, w=w[0], t0=w[1], t1=w[2], sc=w[3], let=w[4], mark=m.strip(), first=q == 0 or bool(re.search(r"[.!?…—]", marks[q - 1])), act=r["act"], n=q, last=q == len(marks) - 1))
    for a, b in zip(out, out[1:]): a["next"] = b if b["cue"] == a["cue"] else None
    out[-1]["next"] = None; return out, PZ


def track(z, a, b, floor=22):
    """Pitch in [a, b], st above 100 Hz, only loud enough and without jumps of an octave."""
    i, j = int(a * 100), int(b * 100) + 1; h, d = z[0][i:j], z[1][i:j]
    if len(h) < 3: return None, None
    k = (h > 0) & (d > d.max() - floor); t = np.arange(i, j)[k] * .01
    if k.sum() < 5: return None, None
    s = 12 * np.log2(h[k] / 100); m = np.median(s); g = np.abs(s - m) < 9; return t[g], s[g]


def end(z, w):
    """Where the word really ends: the aligner marks the start of the last letter; go on while the voice stays within 15 dB."""
    lim = w["next"]["t0"] if w["next"] else w["t1"] + .5; i = int(w["let"][-1] * 100); top = z[1][int(w["t0"] * 100):i + 8].max(); j = i + 4
    while j < min(len(z[1]) - 1, lim * 100) and z[1][j] > top - 15: j += 1
    return j * .01


ci = lambda v: tuple(np.percentile([np.median(np.random.default_rng(i).choice(v, len(v))) for i in range(1000)], [2.5, 97.5]))
if __name__ == "__main__":
    A = []
    for play in F:
        X, Z = words(play)
        for w in X:
            if w["w"].lower() not in ("no", "tak") or not w["first"] or w["sc"] < .4: continue
            z = Z[w["act"]]; e = end(z, w); t, s = track(z, w["t0"] - .02, e)
            if t is None: continue
            a, b = t[0], t[-1]; L = (b - a) / 3; m = np.median(s[t >= b - L]) - np.median(s[t <= a + L]); g = w["next"]["t0"] - e if w["next"] else 9.; nx = np.nan
            if w["next"]:
                v = w["next"]; q = [k for k, c in enumerate(v["w"].lower()) if c in VOW]; q = q[-2] if len(q) > 1 else q[0] if q else 0; tt, ss = track(z, v["let"][min(q, len(v["let"]) - 1)] - .02, v["let"][min(q, len(v["let"]) - 1)] + .14)
                nx = np.median(ss) - np.median(s[t >= b - L]) if tt is not None else np.nan
            A.append((play, w["w"].lower(), w["who"], g, m, e - w["t0"], nx, w["mark"], (w["next"] or {}).get("w", ""), w["act"], w["t0"], e))
    json.dump(A, open(C / "openers.json", "w"), ensure_ascii=False, default=float); print(len(A), "occurrences")
    for wd in ("no", "tak"):
        for name, f in (("leads on (gap < .12 s)", lambda r: r[3] < .12), ("small gap .12-.35", lambda r: .12 <= r[3] < .35), ("stands alone (gap > .35 s)", lambda r: r[3] >= .35)):
            for pl in F:
                G = [r for r in A if r[1] == wd and f(r) and r[0] == pl]
                if len(G) < 5: continue
                m = np.array([r[4] for r in G]); d = np.array([r[5] for r in G]); nx = np.array([r[6] for r in G]); nx = nx[nx == nx]
                print(f"{wd:4s}{name:28s}{pl:8s} n={len(G):3d} move {np.median(m):+5.1f} [{ci(m)[0]:+.1f} {ci(m)[1]:+.1f}] falls>1.5: {np.mean(m < -1.5):.2f} rises>1.5: {np.mean(m > 1.5):.2f} length {np.median(d):.2f} s" + (f" next {np.median(nx):+.1f} st (n={len(nx)})" if len(nx) > 4 else ""))
