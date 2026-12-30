"""Which word carries the sentence: what a language model says from the text and the context, against what the actress does (Dulska, Rozmowy; Polish to Polish). Written 2026-12-30.
Two questions at once: is the LLM's order of stress any good, and which cues of the sound tell the carrying word best (its answers serve as weak labels for learning an ear for Polish sentence stress).
Usage (venv/od, from bench/): main_word.py ask BENCH CHUNK [MODEL] -> corpora/play/main/CHUNK-MODEL.json | main_word.py test BENCH [MODEL] -> table and corpora/play/main/ear.json
CHUNK = a0..a5 (Dulska, two passages an act), r0, r1 (Rozmowy). The LLM never hears anything; the marks were not looked at before the test was written."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
do, B = sys.argv[1], Path(sys.argv[2]).expanduser(); A = sys.argv[3:]; sys.argv = ["x", "x", str(B)]  # ear.py imports this too
from play_openers import C, F, VOW, end, track, words
from play_model import FUNC
from pl_syl import pl_syllables
O = C / "main"; O.mkdir(exist_ok=True); PER = 75


def passages(play):  # -> chunk name -> list of sentences (lists of words) in the order of the play
    X, Z = words(play); S, cur = [], []
    for w in X:
        cur.append(w)
        if re.search(r"[.!?…]", w["mark"]) or w["last"]: S.append(cur); cur = []
    P = {}
    for act in sorted({s[0]["act"] for s in S}):
        Q = [s for s in S if s[0]["act"] == act]; good = [i for i, s in enumerate(Q) if fits(s)]; n = 2 if play == "dulska" else 2
        for h in range(n):
            g = good[len(good) * h // n:][:PER]; P[f"{'a' if play == 'dulska' else 'r'}{act * 2 + h if play == 'dulska' else h}"] = (Q[max(g[0] - 6, 0):g[-1] + 1], {id(Q[i]) for i in g})
    return P, Z


def fits(s): return 4 <= len(s) <= 14 and min(w["sc"] for w in s) > .3 and sum(w["w"].lower() not in FUNC for w in s) >= 2


def ask(chunk, model="sonnet"):
    P, _ = passages("dulska" if chunk[0] == "a" else "rozmowy"); S, g = P[chunk]; t = []; who = None; n = 0
    for s in S:
        if s[0]["cue"] != who: who = s[0]["cue"]; t.append(f"\n{s[0]['who']}:")
        if id(s) in g: t.append(f"[{n}] " + " ".join(f"{w['w']}({j}){w['mark']}" for j, w in enumerate(s, 1))); n += 1
        else: t.append(" ".join(w["w"] + w["mark"] for w in s))
    q = """You direct actors in a Polish theatre. Below is a passage of an old play. In every sentence which begins with a number in [ ], the words are numbered in ( ). For each of them decide from the meaning and the context which ONE word carries the sentence when a good actor says it aloud: the word which would stand out most. Think of what is new, contrasted, answered or denied. If a second word stands out nearly as much, name it too, else 0. sure = 0..1, how sure you are that a good actor would do so.
Answer with ONLY a JSON object: {"0": [main word number, second word number or 0, sure], "1": [...], ...} for every numbered sentence.
""" + "\n".join(t)
    r = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--setting-sources", ""], input=q, capture_output=True, text=True, timeout=900).stdout
    D = json.loads(r[r.index("{"):r.rindex("}") + 1]); json.dump(D, open(O / f"{chunk}-{model}.json", "w")); print(chunk, model, len(D), "of", n)


CUES = ["height", "fall_after", "rise_in", "long", "onset", "loud", "after", "slow", "range"]


def cues(s, z, usual):  # one row a word: what the sound does at its stressed vowel, against the sentence
    V = []
    for j, w in enumerate(s):
        y = pl_syllables(w["w"].lower()); own = [i for i, q in enumerate(y) if any(c in VOW for c in q)]
        if not own: V.append(None); continue
        i = own[-2] if len(own) > 1 else own[-1]; k = sum(map(len, y[:i])); a = [q for q, c in enumerate(y[i]) if c in VOW][-1]; L = w["let"]; e = end(z, w); at = lambda q: L[q] if q < len(L) else e
        t0, t1 = at(k + a), max(at(k + a + 1), at(k + a) + .04); t1 = min(t1, t0 + .25); tr, h = track(z, t0 - .01, max(t1, t0 + .06)); tw, hw = track(z, w["t0"], e)
        n0 = min(k + a + 1 + (len(y[i]) - a - 1), len(L) - 1); tn, hn = track(z, at(n0), min(at(n0) + .22, e if len(own) > 1 else at(n0) + .22)); d = z[1][int(t0 * 100):int(t1 * 100) + 1]
        V.append(dict(t=t0, h=np.median(h) if h is not None else np.nan, hn=np.median(hn) if hn is not None else np.nan, rise=(np.median(h[-3:]) - np.median(h[:3])) if h is not None and len(h) > 5 else 0., long=np.log2(max(t1 - t0, .03) / usual.get(y[i][a], .08)), onset=np.log2(max(t0 - at(k), .02) / (.075 * a)) if a else 0., loud=d.max() if len(d) else np.nan, after=min((w["next"]["t0"] - e) if w["next"] else .3, .6) if j < len(s) - 1 else .3, slow=np.log2((e - w["t0"]) / len(L) / .075), wide=np.ptp(np.percentile(hw, [10, 90])) if hw is not None else np.nan))
    ok = [v for v in V if v and v["h"] == v["h"]]
    if len(ok) < 3: return None
    t, h = np.array([v["t"] for v in ok]), np.array([v["h"] for v in ok]); base = np.polyfit(t, h, 1) if len(ok) > 3 else [0, h.mean()]; md = np.nanmedian([v["loud"] for v in V if v]); X = np.full((len(s), len(CUES)), np.nan)
    for j, v in enumerate(V):
        if v: X[j] = [(v["h"] - np.polyval(base, v["t"])) / 3, (v["h"] - v["hn"]) / 6, v["rise"] / 3, v["long"], v["onset"], (v["loud"] - md) / 6, v["after"] * 3, v["slow"], v["wide"] / 6]
    m = np.nanmedian(X, 0); return np.clip(np.where(np.isnan(X), 0, X - np.where(np.isnan(m), 0, m)), -4, 4)


def text(s):  # what is known without hearing: place, function word, length
    n = len(s); return np.array([[w["w"].lower() in FUNC, j == n - 1, j == 0, j / (n - 1), min(len(w["w"]), 12) / 6, bool(w["mark"])] for j, w in enumerate(s)], float)


def fit(G, lam=1.):  # softmax over the words of a sentence; G = [(rows, index of the main word, weight)]
    from scipy.optimize import minimize
    k = G[0][0].shape[1]
    def f(b):
        L = lam * (b ** 2).sum(); g = 2 * lam * b
        for X, y, w in G: u = X @ b; p = np.exp(u - u.max()); p /= p.sum(); L -= w * np.log(p[y] + 1e-12); g -= w * (X[y] - p @ X)
        return L, g
    return minimize(f, np.zeros(k), jac=True).x


def test(model="sonnet"):
    D = []
    for play in ("dulska", "rozmowy"):
        P, Z = passages(play); u = {}
        for w in words(play)[0]:
            for q, c in enumerate(w["w"].lower()):
                if c in VOW and q + 1 < len(w["let"]): u.setdefault(c, []).append(w["let"][q + 1] - w["let"][q])
        u = {c: float(np.median(v)) for c, v in u.items()}
        for c, (S, g) in P.items():
            fs = {m: O / f"{c}-{m}.json" for m in (model, "opus")}
            if not fs[model].exists(): continue
            R = json.load(open(fs[model])); R2 = json.load(open(fs["opus"])) if fs["opus"].exists() else {}
            for n, s in enumerate([s for s in S if id(s) in g]):
                r = R.get(str(n)); X = cues(s, Z[s[0]["act"]], u)
                if r and X is not None and 1 <= r[0] <= len(s): D.append(dict(chunk=c, play=play, act=s[0]["act"], s=s, X=X, T=text(s), y=int(r[0]) - 1, y2=int(r[1]) - 1, sure=float(r[2]), o=int(R2[str(n)][0]) - 1 if str(n) in R2 else None))
    print(len(D), "sentences,", {p: sum(d["play"] == p for d in D) for p in ("dulska", "rozmowy")}, "| words in one, middle:", np.median([len(d["s"]) for d in D])); both = [d for d in D if d["o"] is not None]
    if both: print(f"two LLMs name the same word: {np.mean([d['y'] == d['o'] for d in both]):.2f} of {len(both)}")
    def score(name, pick, E):  # share where the first choice is the LLM's word, and where it is among the first two; 95 % by sentences
        h = np.array([[np.argmax(u := pick(d)) == d["y"], d["y"] in np.argsort(-u)[:2]] for d in E], float); r = np.random.default_rng(0); q = [h[r.integers(0, len(h), len(h)), 0].mean() for _ in range(500)]; print(f"{name:52} {h[:, 0].mean():.2f} [{np.percentile(q, 2.5):.2f} {np.percentile(q, 97.5):.2f}]  first two {h[:, 1].mean():.2f}  n {len(h)}")
    hard = lambda d: np.where(d["T"][:, 0] > 0, -9., 0.)  # function words out
    W0 = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0.])
    for E, nm in (([d for d in D if d["play"] == "dulska"], "Dulska"), ([d for d in D if d["play"] == "rozmowy"], "Rozmowy")):
        if not E: continue
        print("\n" + nm); score("chance, content words", lambda d: hard(d) + np.random.default_rng(len(d["s"])).random(len(d["s"])), E); score("last content word (no hearing)", lambda d: hard(d) + np.arange(len(d["s"])) * .1, E); score("detect.py's weights on these cues", lambda d: d["X"] @ W0 + hard(d), E)
        for i, c in enumerate(CUES): score("  only " + c, lambda d: d["X"][:, i] + hard(d), E)
        if nm == "Dulska":
            M = {}
            for a in sorted({d["act"] for d in E}):
                tr = [d for d in E if d["act"] != a]
                for q, get in (("text", lambda d: d["T"]), ("sound", lambda d: np.c_[d["X"], d["T"][:, :1]]), ("both", lambda d: np.c_[d["X"], d["T"]])): M[a, q] = (fit([(get(d), d["y"], d["sure"]) for d in tr]), get)
            for q in ("text", "sound", "both"): score(f"learned on the other acts: {q}", lambda d: M[d["act"], q][1](d) @ M[d["act"], q][0], E)
        full = {q: (fit([(get(d), d["y"], d["sure"]) for d in D if d["play"] == "dulska"]), get) for q, get in (("text", lambda d: d["T"]), ("sound", lambda d: np.c_[d["X"], d["T"][:, :1]]), ("both", lambda d: np.c_[d["X"], d["T"]]))}
        if nm == "Rozmowy":
            for q in full: score(f"learned on Dulska: {q}", lambda d: full[q][1](d) @ full[q][0], E)
    print("\nweights, sound:", dict(zip(CUES + ["function word"], full["sound"][0].round(2)))); json.dump(dict(cues=CUES + ["function"], sound=full["sound"][0].tolist(), both=full["both"][0].tolist()), open(O / "ear.json", "w"))
    # control: words before a pause and the last one are long anyway, so only words inside a phrase compete with each other
    I = []
    for d in D:
        k = np.array([bool(t[0] == 0 and not t[5] and j < len(d["s"]) - 1) for j, t in enumerate(d["T"])])
        if k[d["y"]] and k.sum() > 1: X = d["X"][k]; I.append(d | dict(X=X - np.median(X, 0), y=int(np.cumsum(k)[d["y"]] - 1), P=np.arange(k.sum()) / (k.sum() - 1), T=np.zeros((k.sum(), 6)), s=[w for w, q in zip(d["s"], k) if q], agree=d["o"] == d["y"]))
    print("\nOnly content words inside a phrase, no mark after them, not the last one"); no = lambda d: np.random.default_rng(int(d["s"][0]["t0"] * 100)).random(len(d["s"]))
    for nm, E in (("Dulska", [d for d in I if d["play"] == "dulska"]), ("Rozmowy", [d for d in I if d["play"] == "rozmowy"]), ("two LLMs agree", [d for d in I if d["agree"]])):
        print(nm); print(f"{'expected by chance':52} {np.mean([1 / len(d['s']) for d in E]):.2f}"); score("the first such word", lambda d: -d["P"], E); score("the last such word", lambda d: d["P"], E); score("detect.py's weights", lambda d: d["X"] @ W0, E)
        for i, c in enumerate(CUES): score("  only " + c, lambda d: d["X"][:, i], E)
        if nm != "two LLMs agree":
            tr = lambda d: [q for q in I if (q["play"], q["act"]) != (d["play"], d["act"])] if nm == "Dulska" else [q for q in I if q["play"] == "dulska"]; M = {}
            for d in E: M.setdefault((d["play"], d["act"]), None)
            for k in M: M[k] = fit([(q["X"], q["y"], q["sure"]) for q in tr(dict(play=k[0], act=k[1]))], 2.)
            score("learned elsewhere: sound", lambda d: d["X"] @ M[d["play"], d["act"]], E); ear = M
    b = fit([(d["X"], d["y"], 1.) for d in I], 2.); print("weights inside a phrase, all:", {c: float(v) for c, v in zip(CUES, b.round(2))}); r = np.random.default_rng(0); q = np.array([fit([(I[i]["X"], I[i]["y"], 1.) for i in r.integers(0, len(I), len(I))], 2.) for _ in range(200)]); print("95 %:", {c: (round(float(l), 2), round(float(h), 2)) for c, l, h in zip(CUES, *np.percentile(q, [2.5, 97.5], 0))}); json.dump(dict(cues=CUES, inside=b.tolist(), sound=full["sound"][0].tolist(), both=full["both"][0].tolist()), open(O / "ear.json", "w")); print("LLM sure:", np.percentile([d["sure"] for d in D], [5, 25, 50, 75, 95]))


if __name__ == "__main__": (ask if do == "ask" else test)(*A)
