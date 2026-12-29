"""The plays read one line after another, with what is heard written next to the words. Usage: x BENCH norm | x BENCH sheet PLAY ACT FROM TO
norm = how sentences are put together: narration against characters, same actress. sheet = per sentence: [pause before, s] height (st from the character's usual), range, tempo (syllables/s without pauses),
loudness (dB from the character's usual), then words with the height of the stressed syllable (none for words without a vowel: w, z); * = that syllable much longer than usual; (0.4) = pause inside; end = move over the last .3 s."""
import json, sys
import numpy as np
from play_openers import C, F, VOW, end, track, words
from pl_syl import pl_syllables


def table(play, kind="cue"):
    X, Z = words(play, kind); S, cur = [], []
    for w in X:
        cur.append(w)
        if any(c in w["mark"] for c in ".!?…—") or w["last"]: S.append(cur); cur = []
    out, pe, pa = [], 0., -1
    for s in S:
        a = s[0]["t0"] - .02; z = Z[s[0]["act"]]; b = end(z, s[-1]); t, h = track(z, a, b, 30)
        if t is None or min(w["sc"] for w in s) < .3 or b - a < .25: pe, pa = b, s[0]["act"]; continue
        W, n = [], 0
        for w, x in zip(s, [*s[1:], None]):
            y = [q for q in pl_syllables(w["w"].lower()) if any(c in VOW for c in q)]; n += len(y); L = [k for k, c in enumerate(w["w"].lower()) if c in VOW and not (c == "i" and k + 1 < len(w["w"]) and w["w"][k + 1].lower() in VOW)]; k = min(L[-2] if len(L) > 1 else L[0] if L else 0, len(w["let"]) - 1); e = end(z, w); u = w["let"][k]; v = w["let"][k + 1] if k + 1 < len(w["let"]) else min(e, u + .3); tt, hh = track(z, u - .01, max(v, u + .07)); tt, hh = (tt, hh) if hh is not None else track(z, w["t0"], e)
            W.append((w["w"] + w["mark"], float(np.median(hh)) if hh is not None and L else np.nan, v - u, max(0., x["t0"] - e) if x else 0.))
        pau = sum(q[3] for q in W if q[3] > .12); q = (t - t[0]) / (t[-1] - t[0] + 1e-6); d = z[1][int(a * 100):int(b * 100)]; last = h[t > t[-1] - .3]
        out.append(dict(play=play, who=s[0]["who"], act=s[0]["act"], cue=s[0]["cue"], t0=a, t1=b, before=a - pe if pa == s[0]["act"] else 9., n=n, words=W, h=float(np.median(h)), top=float(np.percentile(h, 95)), low=float(np.percentile(h, 5)), tempo=n / (b - a - pau), loud=float(np.percentile(d, 85)), start=float(np.median(h[q < .2])), stop=float(np.median(h[q > .8])), last=float(np.median(last[-10:]) - np.median(last[:10])), mark=s[-1]["mark"], pau=sum(x[3] > .15 for x in W[:-1]))); pe, pa = b, s[0]["act"]
    return out


def usual(A):
    U = {}
    for w in {a["who"] for a in A}: G = [a for a in A if a["who"] == w]; U[w] = (np.median([a["h"] for a in G]), np.median([a["loud"] for a in G]))
    return U


if __name__ == "__main__":
    if sys.argv[3] == "norm":
        for play in F:
            K, D = table(play), table(play, "dir"); U = usual(K)
            for name, G in [("narration", D)] + [(w, [a for a in K if a["who"] == w]) for w in sorted(U, key=lambda w: -sum(a["who"] == w for a in K))[:7]]:
                G = [a for a in G if a["n"] >= 5]; f = lambda k: np.array([a[k] for a in G]); st = [a for a in G if a["mark"][:1] == "." and not a["mark"].startswith("..")]
                if len(G) > 20: print(f"{play[:3]} {name[:12]:12s} n={len(G):4d} height {np.median(f('h')):5.1f} spread between sentences {np.std(f('h')):.1f} | range inside {np.median(f('top') - f('low')):4.1f} | tempo {np.median(f('tempo')):.1f} spread {np.std(f('tempo')):.1f} | loud spread {np.std(f('loud')):.1f} | start-to-end {np.median(f('stop') - f('start')):+.1f} (statements {np.median([a['stop'] - a['start'] for a in st]) if st else 0:+.1f}) | pause before {np.median(np.minimum(f('before'), 5)):.2f}")
    else:
        play, act, a, b = sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]); K = table(play); U = usual(K); Lm = np.median([w[2] for x in K for w in x["words"]])
        for s in K:
            if s["act"] == act and a <= s["t0"] < b:
                u = U[s["who"]]; print("%.0f %s [%.1f] h%+.0f r%.0f t%.1f l%+.0f | " % (s["t0"], s["who"][:4], s["before"], s["h"] - u[0], s["top"] - s["low"], s["tempo"], s["loud"] - u[1]) + " ".join(w[0] + ("" if w[1] != w[1] else "%+.0f" % (w[1] - u[0])) + ("*" if w[2] > 2.2 * Lm else "") + (" (%.1f)" % w[3] if w[3] > .2 else "") for w in s["words"]) + " end%+.0f" % s["last"])
