"""Polish melody from a corpus bank: retrieve the nearest corpus utterances for a Polish line and transplant their
per-syllable melody and timing onto it deterministically (agent "teach", 2026-12-22; owner: "dawać mu próbki jak
taka melodia, sylaby ile powinny trwać ... na podstawie korpusu").

  teach_retrieve.py "Polish line" --emotion anger [--accent 3] [--k 5] [--gender male] [--bank BANK]
      prints JSON: syllables, per-syllable [start st, end st, length factor] (the dirg score format), and the examples

Language- and corpus-agnostic apart from the Lang adapter (syllabifier + stress rule); Polish is the default.
Bank = bench/pl_align.py output (nEMO, CC BY-NC-SA: it stays in ~/.cache; this module holds code only).
Pitch is in semitones against the utterance median, length factor = syllable duration / the line's mean syllable.

Transplant (align from the end: the last stress and the final syllable decide a Polish statement's tune): a
piecewise-linear warp of syllable positions with anchors first<->first, last<->last and the k-th stressed syllable
from the end <-> the example's k-th stressed syllable from the end (plus, when given, the actor's accent syllable <->
the example's pre-nuclear peak). The example's st/st0/st1 are interpolated at the warped positions. Lengths: a
log-linear model fitted on the pool (letters, stress, word-final, line-final, emotion) times half the example's
residual at the warped position.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from word_prosody import VOWELS  # noqa: E402
try:  # the bank's own syllabifier (bench/pl_syl.py), so targets split like the bank
    from pl_syl import pl_syllables  # noqa: E402
except ImportError:
    from word_prosody import pl_syllables  # noqa: E402

BANK = Path.home() / ".cache/lektor-bench/corpora/nEMO/bank.jsonl"
EMOTIONS = ["neutral", "anger", "fear", "happiness", "sadness", "surprised"]
EMO_WORDS = {"angry": "anger", "anger": "anger", "furious": "anger", "irritated": "anger", "annoyed": "anger",
             "fear": "fear", "afraid": "fear", "scared": "fear", "panic": "fear", "anxious": "fear",
             "happy": "happiness", "happiness": "happiness", "joy": "happiness", "cheerful": "happiness",
             "sad": "sadness", "sadness": "sadness", "grief": "sadness", "tired": "sadness",
             "surprise": "surprised", "surprised": "surprised", "astonished": "surprised", "shock": "surprised",
             "neutral": "neutral", "calm": "neutral", "flat": "neutral"}
# monosyllables that lean on the next/previous word and carry no stress of their own
CLITICS = set("a i o u w z ze we na do od po za ze że by bo nie się sie mi ci go mu jej ich je to ten ta tu tak już "
              "jak czy co pan pani".split())


class Lang:
    """Language adapter: the only language-specific part. syllables(word) -> written syllables; stressed(word,
    n_syll, j) -> is syllable j stressed; vowels for "has a nucleus". Bank format and transplant are generic."""

    def __init__(self, syllables, stressed, vowels, clean=r"[^\w]"):
        self.syllables, self.stressed, self.vowels, self.clean = syllables, stressed, vowels, clean

    def has_vowel(self, s):
        return any(c in self.vowels for c in s.lower())


def _pl_stressed(word, n, j):
    # Polish: penultimate; monosyllables stressed unless a clitic
    return (n - 1 - j == 1) if n >= 2 else (word not in CLITICS)


POLISH = Lang(pl_syllables, _pl_stressed, VOWELS, r"[^\wąćęłńóśźż]")


def norm_emotion(e):
    e = (e or "neutral").lower()
    if e in EMOTIONS:
        return e
    for w in re.findall(r"[a-z]+", e):
        if w in EMO_WORDS:
            return EMO_WORDS[w]
    return "neutral"


def syllabify(text, lang=POLISH):
    """Line -> [{syl, wi, from_end, stressed, letters}]; vowel-less words ("w", "z") join the next syllable."""
    out, carry = [], ""
    raw = [w for w in text.split() if re.sub(lang.clean, "", w.lower())]
    words = [re.sub(lang.clean, "", w.lower()) for w in raw]
    clause_end = {wi for wi, w in enumerate(raw[:-1]) if re.search(r"[,;:\u2013\u2014-]$", w)}
    for wi, w in enumerate(words):
        if not lang.has_vowel(w):
            carry += w + " "
            continue
        sy = lang.syllables(w)
        for j, s in enumerate(sy):
            fe = len(sy) - 1 - j
            out.append({"syl": (carry + s) if j == 0 else s, "wi": wi, "from_end": fe,
                        "stressed": lang.stressed(w, len(sy), j),
                        "letters": len(s) + (len(carry) - carry.count(" ") if j == 0 else 0),
                        "clause_end": fe == 0 and wi in clause_end})
        carry = ""
    return out


def load_bank(path=BANK, lang=POLISH):
    """bank.jsonl -> utterances with a flat syllable list (vowel-less pseudo-syllables merged into the next one)."""
    utts = []
    for line in open(path):
        u = json.loads(line)
        if "low_score" in (u.get("flags") or []) or u.get("score", 1) < 0.7:  # unsure alignment (bank, 22:55)
            continue
        sy, carry = [], None
        cl = set(u.get("clauses") or [])
        for wi, w in enumerate(u["words"]):
            n = len(w["syl"])
            for j, s in enumerate(w["syl"]):
                if not lang.has_vowel(s["syl"]):
                    carry = s
                    continue
                d = dict(s, wi=wi)
                # unreliable pitch (creak, near-unvoiced, tracker outliers) -> unknown
                if d["st"] is None or abs(d["st"]) > 12 or d.get("voiced", 1) < 0.3:
                    d["st"] = d["st0"] = d["st1"] = None
                for e in ("st0", "st1"):
                    if d["st"] is not None and (d[e] is None or abs(d[e]) > 12 or abs(d[e] - d["st"]) > 8):
                        d[e] = d["st"]
                if carry is not None:
                    d["syl"], d["t0"] = carry["syl"] + " " + s["syl"], carry["t0"]
                    carry = None
                d["stressed"] = lang.stressed(w["w"], n, j)
                d["letters"] = len(d["syl"].replace(" ", ""))
                d["clause_end"] = j == n - 1 and wi in cl
                d["dur"] = max(0.02, d["t1"] - d["t0"])
                sy.append(d)
        if len(sy) < 3 or sum(s["st"] is not None for s in sy) < 3:
            continue
        mdur = float(np.mean([s["dur"] for s in sy]))
        for s in sy:
            s["rel"] = s["dur"] / mdur
        u["syl"] = sy
        u["text"] = u.get("raw_text", "")
        utts.append(u)
    return utts


def feats(sy):
    """Retrieval key, all known at dub time: syllable count, stress positions, clause breaks (punctuation)."""
    n = len(sy)
    stress = [i for i, s in enumerate(sy) if s["stressed"]]
    last = stress[-1] if stress else n - 1
    breaks = [n - 1 - i for i, s in enumerate(sy) if s.get("clause_end")]
    return {"n": n, "ns": len(stress), "last_from_end": n - 1 - last, "nw": len({s["wi"] for s in sy}),
            "breaks": breaks, "first_stress": stress[0] if stress else 0}


def peak_pos(u):
    """Relative position (0..1) of an example's highest voiced stressed syllable (its main accent)."""
    sy = u["syl"]
    c = [(s["st"], i) for i, s in enumerate(sy) if s["stressed"] and s["st"] is not None]
    return max(c)[1] / max(1, len(sy) - 1) if c else None


def distance(ft, fe, emo_t, emo_e, gender_t=None, gender_e=None):
    d = abs(ft["n"] - fe["n"]) / 2 + 2.0 * (ft["last_from_end"] != fe["last_from_end"]) + 0.5 * abs(ft["ns"] - fe["ns"])
    d += 0.5 * abs(ft["first_stress"] - fe["first_stress"])
    # clause structure: same number of breaks, and each at a similar distance from the end
    d += 2.0 * abs(len(ft["breaks"]) - len(fe["breaks"]))
    d += 0.3 * sum(abs(a - b) for a, b in zip(ft["breaks"], fe["breaks"]))
    d += 4.0 * (emo_t != emo_e)
    if gender_t and gender_e and gender_t != gender_e:
        d += 0.5
    return d


def retrieve(sy, emotion, pool, k=5, gender=None, exclude_text=None, exclude_speaker=None, accent=None):
    """k nearest pool utterances. exclude_text / exclude_speaker drop the same sentence / speaker (for evaluation);
    accent (target syllable index of the actor's main accent) prefers examples whose peak sits at the same place."""
    ft = feats(sy)
    emotion = norm_emotion(emotion)
    acc = accent / max(1, len(sy) - 1) if accent is not None else None
    scored = []
    for u in pool:
        if exclude_text and u["text"] == exclude_text:
            continue
        if exclude_speaker and u.get("speaker_id") == exclude_speaker:
            continue
        d = distance(ft, feats(u["syl"]), emotion, u["emotion"], gender, u.get("gender"))
        if acc is not None:
            pp = peak_pos(u)
            d += 3.0 * (abs(pp - acc) if pp is not None else 0.5)
        scored.append((d, u["file_id"], u))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [u for _, _, u in scored[:k]]


def filled(vals):
    """Unvoiced (None) values linearly interpolated from voiced neighbours (edges held)."""
    x = np.array([np.nan if v is None else float(v) for v in vals])
    ok = ~np.isnan(x)
    if not ok.any():
        return np.zeros(len(x))
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def warp(sy_t, sy_e, accent=None):
    """Target syllable index -> fractional example index (anchors from the end, see the module doc)."""
    n, m = len(sy_t), len(sy_e)
    st_t = [i for i, s in enumerate(sy_t) if s["stressed"]]
    st_e = [i for i, s in enumerate(sy_e) if s["stressed"]]
    anchors = {0: 0.0, n - 1: float(m - 1)}
    for a, b in zip(reversed(st_t), reversed(st_e)):
        anchors[a] = float(b)
    if accent is not None and 0 <= accent < n:
        pre = [i for i in st_e[:-1]] or st_e
        if pre:
            stv = filled([s["st"] for s in sy_e])
            anchors[accent] = float(max(pre, key=lambda i: stv[i]))
    # keep a monotonic chain, preferring anchors near the end
    keys = sorted(anchors, reverse=True)
    chain, lastv = [], math.inf
    for kk in keys:
        v = anchors[kk]
        if v < lastv or kk == 0:
            chain.append((kk, min(v, lastv - 1e-3) if kk == 0 and v >= lastv else v))
            lastv = chain[-1][1]
    chain.sort()
    xs, ys = [c[0] for c in chain], [c[1] for c in chain]
    return np.interp(np.arange(n), xs, ys)


DUR_FEATS = ["1", "log_letters", "stressed", "word_final", "line_final", "first"] + [f"emo_{e}" for e in EMOTIONS[1:]]


def dur_x(sy, emotion):
    n = len(sy)
    rows = []
    for i, s in enumerate(sy):
        r = {"1": 1, "log_letters": math.log(max(1, s["letters"])), "stressed": float(s["stressed"]),
             "word_final": float(s["from_end"] == 0), "line_final": float(i == n - 1), "first": float(i == 0)}
        for e in EMOTIONS[1:]:
            r[f"emo_{e}"] = float(emotion == e)
        rows.append([r[f] for f in DUR_FEATS])
    return np.array(rows)


def fit_dur(pool):
    X = np.vstack([dur_x(u["syl"], u["emotion"]) for u in pool])
    y = np.concatenate([[math.log(s["rel"]) for s in u["syl"]] for u in pool])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def dur_model(sy, emotion, coef):
    f = np.exp(dur_x(sy, norm_emotion(emotion)) @ coef)
    return f / f.mean()


def transplant(sy_t, ex, emotion, coef, accent=None, resid_w=0.5):
    """One example's melody and timing mapped onto the target syllables -> [[st0, st1, f], ...]."""
    sy_e = ex["syl"]
    x = warp(sy_t, sy_e, accent)
    idx = np.arange(len(sy_e))
    st, st0, st1 = (filled([s[k] for s in sy_e]) for k in ("st", "st0", "st1"))
    # st0/st1 of a syllable are its own edges: keep them relative to its median, positioned by the median curve
    med = np.interp(x, idx, st)
    near = np.clip(np.rint(x).astype(int), 0, len(sy_e) - 1)
    s0 = med + (st0 - st)[near]
    s1 = med + (st1 - st)[near]
    base_e = dur_model(sy_e, ex["emotion"], coef)
    resid = np.log(np.array([s["rel"] for s in sy_e]) / base_e)
    f = dur_model(sy_t, emotion, coef) * np.exp(resid_w * np.interp(x, idx, resid))
    f = f / f.mean()
    c = float(np.median(med))
    return [[round(float(a - c), 1), round(float(b - c), 1), round(float(ff), 2)] for a, b, ff in zip(s0, s1, f)]


def rule_template(sy):
    """A fixed statement contour from the published rules and the bank's medians (no corpus lookup): early peak on the
    first stressed syllable, declination of 3 st over the line, +1.5 st on stressed syllables, a fall from the last
    stressed syllable to the end; lengths by letters with the last syllable x1.6."""
    n = len(sy)
    stress = [i for i, s in enumerate(sy) if s["stressed"]]
    last = stress[-1] if stress else n - 1
    first = stress[0] if stress else 0
    out = []
    for i, s in enumerate(sy):
        v = 2.0 - 3.0 * i / max(1, n - 1) + (1.5 if s["stressed"] else 0) + (1.0 if i in (0, first) else 0)
        e = v - 1.5 if i == last else v
        if i > last:
            v, e = v - 2.0, v - 4.0
        out.append([v, e, max(1, s["letters"]) / 2.5 * (1.6 if i == n - 1 else 1.0)])
    fm = np.mean([o[2] for o in out])
    return [[round(a, 1), round(b, 1), round(c / fm, 2)] for a, b, c in out]


def predict(text_or_sy, emotion, pool, coef=None, k=5, accent=None, gender=None, exclude_text=None, mode="mean",
            lang=POLISH, exclude_speaker=None):
    """-> {"syllables", "score" [[st0, st1, f]], "examples", "candidates" (each example transplanted)}.
    mode "nn": the nearest example; "mean": the per-syllable mean of the k transplants (smoother, safer);
    "blend" (best measured, notes/learning/teach.md): pitch = half the k-mean + half rule_template, lengths of the
    k-mean."""
    sy = syllabify(text_or_sy, lang) if isinstance(text_or_sy, str) else text_or_sy
    emotion = norm_emotion(emotion)
    coef = fit_dur(pool) if coef is None else coef
    exs = retrieve(sy, emotion, pool, k, gender, exclude_text, exclude_speaker, accent)
    cands = [transplant(sy, e, emotion, coef, accent) for e in exs]
    if mode == "nn" or len(cands) == 1:
        score = cands[0]
    else:
        a = np.array(cands, dtype=float).mean(0)
        if mode == "blend":
            t = np.array(rule_template(sy), dtype=float)
            a[:, :2] = (a[:, :2] + t[:, :2]) / 2
            a[:, :2] -= np.median(a[:, :2].mean(1))
        score = [[round(float(p), 1), round(float(q), 1), round(float(r), 2)] for p, q, r in a]
    return {"syllables": [s["syl"] for s in sy], "stressed": [bool(s["stressed"]) for s in sy], "score": score,
            "examples": [e["file_id"] for e in exs], "candidates": cands}


def load_banks(spec, lang=POLISH):
    """Colon-separated bank paths, deduplicated by file_id."""
    out, seen = [], set()
    for p in spec.split(":"):
        for u in load_bank(p, lang):
            if u["file_id"] not in seen:
                seen.add(u["file_id"])
                out.append(u)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="the Polish line (or use --from-bank)")
    p.add_argument("--emotion", default="neutral", help="corpus label or free words (angry, scared, ...)")
    p.add_argument("--accent", type=int, help="target syllable index of the actor's main accent")
    p.add_argument("--gender")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", default="blend", choices=["blend", "mean", "nn"])
    p.add_argument("--bank", default=str(BANK), help="bank.jsonl path(s), colon-separated")
    p.add_argument("--exclude-text", help="drop pool utterances with this exact text")
    p.add_argument("--exclude-speaker", help="drop pool utterances by this speaker id")
    p.add_argument("--from-bank", help="comma-separated bank file_ids: predict each from its text/emotion/gender, "
                   "excluding its sentence and speaker (JSONL out; for analysis-by-synthesis checks)")
    a = p.parse_args()
    pool = load_banks(a.bank)
    coef = fit_dur(pool)
    if a.from_bank:
        by = {u["file_id"]: u for u in pool}
        for fid in a.from_bank.split(","):
            u = by[fid]
            sy = [{k: s[k] for k in ("syl", "wi", "from_end", "stressed", "letters", "clause_end")} for s in u["syl"]]
            sub = [v for v in pool if v["text"] != u["text"] and v["speaker_id"] != u["speaker_id"]]
            r = predict(sy, u["emotion"], sub, fit_dur(sub), k=a.k, accent=a.accent, gender=u.get("gender"),
                        mode=a.mode)
            r.pop("candidates")
            print(json.dumps({"file_id": fid, **r}, ensure_ascii=False))
        return
    r = predict(a.text, a.emotion, pool, coef, k=a.k, accent=a.accent, gender=a.gender, mode=a.mode,
                exclude_text=a.exclude_text, exclude_speaker=a.exclude_speaker)
    r.pop("candidates")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
