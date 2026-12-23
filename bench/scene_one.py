"""Third build of the scene: every speech in one go, every speech of a character from the SAME voice sample, sample ends in silence,
room for the silence the model puts first. (venv/od) scene_one.py prep BENCH_DIR -> learn/one/vc-in"""
import json, sys
import numpy as np
import parselmouth
from scene_full import B, PLAYED, POOLT, SR, T, VOC, rd, syl
D, TAKES = B / "learn/one", 2
KEEP = ("6", "52", "54", "57")  # the owner's own choices, not made again
LEAD, TAIL = 0.35, 0.35


def units():
    """Neighbouring lines of one person with less than 0.7 s between them are one speech (up to 9.5 s)."""
    U = []
    for k, t in enumerate(T):
        p = U[-1] if U else None
        if p and p[-1][1] == t[1] and t[2] - p[-1][3] < 0.7 and t[3] - p[0][2] < 9.5 and t[0] not in KEEP and p[-1][0] not in KEEP:
            p.append(t)
        else:
            U.append([t])
    return U


def prep():
    (D / "vc-in/ref").mkdir(parents=True, exist_ok=True)
    r = lambda x: x / np.sqrt(np.mean(x ** 2))
    radio = next(t for t in T if t[1] == "R")
    for s in ("S0", "S1", "R"):
        y = r(rd(VOC, radio[2] - 0.08, radio[3] + 0.08) if s == "R" else rd(B / f"learn/xv/vc-in/ref/pool-{s}.wav"))
        m = int(0.03 * SR)
        y[-m:] *= np.linspace(1, 0, m)
        parselmouth.Sound(np.r_[0.9 * y / np.abs(y).max(), np.zeros(int(0.35 * SR))], SR).save(str(D / f"vc-in/ref/{s}.wav"), "WAV")
    items, U = [], units()
    for j, u in enumerate(U):
        if u[0][0] in KEEP:
            continue
        a, b = u[0][2], u[-1][3]
        end = U[j + 1][0][2] if j + 1 < len(U) else 268.0
        text = " ".join(t[5] for t in u)
        c = syl(text)
        d = float(np.clip(b - a, c / 5.8, max(c / 4.2, 0.6))) if len(u) == 1 and u[0][0] not in PLAYED else max(b - a, c / 5.8)
        d = min(d, max(end - a - 0.05, c / 6.8))
        print("+".join(t[0] for t in u), u[0][1], f"film {b - a:.1f} s, {c} syl, speech {d:.1f} s ({c / d:.1f}/s)")
        for q in range(TAKES):
            items.append({"ref": f"ref/{u[0][1]}.wav", "ref_text": radio[4] if u[0][1] == "R" else POOLT[u[0][1]], "ref_lang": "en", "text": text,
                          "dur": round(d + LEAD + TAIL, 2), "seed": q, "out": f"{int(u[0][0]):04d}-one-{q}.wav"})
    items.sort(key=lambda x: x["seed"])
    (D / "vc-in/manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    print(len(U), "speeches,", len(items), "clips")


NAMES = ("dżoni", "barbar", "pitsburg", "słucham", "krzyknął")  # Whisper marks these down for spelling or punctuation, not sound


def speech_level(x):
    h = int(0.01 * SR)
    e = (x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1)
    return float(np.sqrt(e[e > e.max() * 0.01].mean()))


def db(x):
    h = int(0.005 * SR)
    e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12)
    return np.convolve(np.pad(e, 1, "edge"), np.ones(3) / 3, "valid") - e.max()


def trim(x, edge=0.03):
    """Silence off both ends; what is left opens and closes with a short fade."""
    v = np.where(db(x) > -36)[0]
    k = int(0.005 * SR)
    y = x[max(v[0] * k - int(edge * SR), 0):(v[-1] + 1) * k + int(2 * edge * SR)].copy()
    m = int(edge * SR) // 2
    y[:m] *= np.linspace(0, 1, m)
    y[-m:] *= np.linspace(1, 0, m)
    return y


def pieces(x, u):
    """Cut a speech between its lines, at the quietest point between the last word of one and the first word of the next.
    -> [samples], [level at the cut, dB]; a cut above -20 dB means the two sentences run together."""
    from abs_loop import analyse, words_of
    if len(u) == 1:
        return [trim(x)], []
    W = analyse(parselmouth.Sound(x, SR), " ".join(" ".join(words_of(t[5])) for t in u))["words"]
    e, k, at, lv, n = db(x), 0.005, [0], [], 0
    for t in u[:-1]:
        n += len(words_of(t[5]))
        a, b = int((W[n - 1][1] - 0.06) / k), int((W[n][0] + 0.06) / k)
        q = a + int(np.argmin(e[a:max(b, a + 1)]))
        at.append(int(q * k * SR))
        lv.append(round(float(e[q])))
    at.append(len(x))
    return [trim(x[a:b]) for a, b in zip(at, at[1:])], lv


def place(P, u, gap=0.12):
    """Every sentence starts with the actor's; a late one starts right after the previous, so the delay is won back in the pauses."""
    t, out = 0.0, []
    for x, l in zip(P, u):
        t = max(l[2], t + gap if out else 0)
        out.append(round(t, 3))
        t += len(x) / SR
    return out, t


def fit(src="vc-out"):
    from spk_sim import Spk
    K = Spk(B)
    W = json.load(open(D / src / "stt.json"))
    U = units()
    E = {}
    for f in sorted((D / src).glob("*.wav")):
        E[f.name] = K.emb(rd(f), SR)
    who = {f"{int(u[0][0]):04d}": u[0][1] for u in U}
    C = {s: (lambda m: m / np.linalg.norm(m))(np.mean([e for f, e in E.items() if who[f[:4]] == s and "-one-" in f], 0)) for s in ("S0", "S1", "R")}
    (D / "pick").mkdir(exist_ok=True)
    times, bad = {}, 0
    for j, u in enumerate(U):
        i = f"{int(u[0][0]):04d}"
        end = U[j + 1][0][2] if j + 1 < len(U) else 268.0
        fs = [f for f in sorted(E) if f.startswith(i)]
        if u[0][0] in KEEP:
            use = json.load(open(B / "listen/cala/use.json"))
            x = trim(rd(B / use[u[0][0]]))
            c = [(0, "owner's choice", [x], [], [u[0][2]], u[0][2] + len(x) / SR, 0, 0, [])]
        else:
            c = []
            for f in fs:
                x = rd(D / src / f)
                P, lv = pieces(x, u)
                at, stop = place(P, u)
                v = float(E[f] @ C[u[0][1]])
                w = min([q for t, q in W[f]["words"] if not t.lower().startswith(NAMES)] or [0])
                cut = db(x)[-8:-2].max()
                why = [n for n, q in (("CUT", cut > -22), ("WORD", w < -3.5), ("GLUED", any(q > -18 for q in lv)), ("LATE", stop > end + 0.15), ("VOICE", v < 0.6)) if q]
                cost = 3 * (1 - v) + max(-w - 2, 0) * 0.5 + (2 if cut > -22 else 0) + max(stop - end, 0) * 3 + sum(0.5 for q in lv if q > -18)
                c.append((cost, f, P, lv, at, stop, v, w, why))
        c.sort(key=lambda q: q[0])
        _, f, P, lv, at, stop, v, w, why = c[0]
        bad += bool(why)
        g = 0.05 / speech_level(np.concatenate(P))  # one gain for the whole speech
        for t, x, q in zip(u, P, at):
            parselmouth.Sound(np.clip(x * g, -0.99, 0.99), SR).save(str(D / f"pick/{int(t[0]):04d}.wav"), "WAV")
            times[t[0]] = {"at": q, "loud": [u[0][2], u[-1][3]]}
        print("+".join(t[0] for t in u), u[0][1], f, f"voice {v:.2f} word {w:.1f} cuts {lv} start late by {[round(q - t[2], 2) for q, t in zip(at, u)]}",
              f"ends {stop - end:+.1f} s to next", *why)
    json.dump(times, open(D / "pick/times.json", "w"))
    print(bad, "of", len(U), "speeches flagged")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
