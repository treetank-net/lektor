"""Every word of the play measured on its own, and the words most like the ones in which the owner heard anger. Usage: x BENCH -> corpora/play/words_like.json
All measures are z against the same character in the same act (same recording). step = height against the sentence's median; move = last third minus first third of the word; wide = range inside the word;
slow = length per syllable; attack = steepest rise of loudness, dB per 30 ms; breath = loudness of the voiceless .25 s after the word against the word itself; hiss, tilt, hnr as in play_voice.py."""
import json, sys
import numpy as np
from play_openers import C, F, VOW, end, track, words
from play_sheet import table
from pl_syl import pl_syllables
K = ["step", "move", "wide", "slow", "loud", "attack", "breath", "hiss", "tilt", "hnr"]
SEED = [(1748, "Pogotowie"), (1753, "Nie"), (1756, "Trzy"), (1756, "razy"), (1756, "nazwisko"), (1759, "nazwisko")]


def measure():
    X, Z = words("dulska"); V = [{k: v[k] for k in ("hnr", "hiss", "tilt")} for v in (np.load(C / f"{f}.voice.npz") for f in F["dulska"])]; S = table("dulska"); out = []
    for w in X:
        z = Z[w["act"]]; e = end(z, w); a, b = int(w["t0"] * 100), int(e * 100) + 1; t, h = track(z, w["t0"] - .02, e + .01, 25)
        if w["sc"] < .4 or t is None or len(w["w"]) < 3: continue
        s = next((s for s in S if s["act"] == w["act"] and s["t0"] - .05 <= w["t0"] <= s["t1"]), None)
        if s is None: continue
        d = z[1][a:b]; v = z[0][a:b] > 0; L = (t[-1] - t[0]) / 3; n = max(1, sum(any(c in VOW for c in q) for q in pl_syllables(w["w"].lower()))); q = z[1][b:b + 25]; u = z[0][b:b + 25] == 0; free = not w["next"] or w["next"]["t0"] - e > .2
        out.append(dict(act=w["act"], t0=w["t0"], t1=e, who=w["who"], w=w["w"], mark=w["mark"], s0=s["t0"], s1=s["t1"], text=" ".join(x[0] for x in s["words"]), step=np.median(h) - s["h"], move=np.median(h[t >= t[-1] - L]) - np.median(h[t <= t[0] + L]), wide=np.ptp(np.percentile(h, [5, 95])), slow=np.log((e - w["t0"]) / n), loud=np.percentile(d, 85), attack=max(d[3:] - d[:-3]) if len(d) > 4 else np.nan, breath=np.median(q[u]) - np.percentile(d, 85) if free and u.sum() > 10 else np.nan, **{k: np.median(V[w["act"]][k][a:b][v]) if v.any() else np.nan for k in V[0]}))
    for g in {(o["who"], o["act"]) for o in out}:
        G = [o for o in out if (o["who"], o["act"]) == g]
        for k in K:
            x = np.array([o[k] for o in G], float); m = np.nanmedian(x); r = 1.4826 * np.nanmedian(np.abs(x - m)) + 1e-3
            for o in G: o["z_" + k] = float(np.clip((o[k] - m) / r, -4, 4)) if o[k] == o[k] and len(G) > 40 else np.nan
    return out


if __name__ == "__main__":
    A = measure(); print(len(A), "words"); T = [next(o for o in A if o["act"] == 0 and o["w"] == w and abs(o["s0"] - t) <= 1) if any(o["act"] == 0 and o["w"] == w and abs(o["s0"] - t) <= 1 for o in A) else None for t, w in SEED]
    print(f"{'':12s}" + " ".join(f"{k:>7s}" for k in K)); R = []
    for (_, w), o in zip(SEED, T): print(f"{w:12s}" + (" ".join(f"{o['z_' + k]:+7.1f}" for k in K) if o else "not measured"))
    for q in filter(None, T):
        k = [k for k in K if q["z_" + k] == q["z_" + k]]; D = []
        for o in A:
            z = np.array([o["z_" + x] for x in k]); f = np.isfinite(z)
            if f.sum() < len(k) - 1 or (o["act"] == 0 and 1700 < o["t0"] < 1800): continue
            y = np.array([q["z_" + x] for x in k]); W = 1 + np.abs(y); D.append((float(np.sqrt((W[f] * (z - y)[f] ** 2).sum() / W[f].sum())), o))
        D.sort(key=lambda x: x[0]); print(f"\nlike '{q['w']}' ({q['s0']:.0f})")
        for d, o in D[:9]: print(f"  {d:.2f} act {o['act'] + 1} {o['t0']:.0f} {o['who'][:6]:6s} [{o['w']}] {o['text'][:90]}"); R.append(dict(seed=q["w"], d=d, **{k: o[k] for k in ("act", "t0", "t1", "who", "w", "s0", "s1", "text")}))
    json.dump(R, open(C / "words_like.json", "w"), ensure_ascii=False, default=float)
