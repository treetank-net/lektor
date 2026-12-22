"""Polish prosody statistics from the nEMO melody bank: syllable timing, end tones, pitch range, steps, declination,
comma boundaries and recurring melody templates. Turns the corpus into a compact, aggregate-only model for the
intonation agent (DIRECTOR_PROMPT / SCORE_PROMPT in word_prosody.py) and the "dirg" build's rhythm factors.

  (venv/od) pl_prosody_stats.py BANK.jsonl [OUT_DIR] [--vowels aeiouy...] [--digraphs ch,cz,...] [--focus FOCUS.json]
      BANK    ~/.cache/lektor-bench/corpora/nEMO/bank.jsonl (pl_align.py); wavs are read from BANK's dir/wav/
      OUT_DIR default ~/.cache/lektor-bench/learn/patterns/ -> pl_prosody_model.json (aggregates only),
              examples.json (medoid file_ids per template; corpus ids, stays in ~/.cache), report.txt

Corpus-agnostic: reads any bank in the pl_align.py format (file_id, emotion/label, speaker_id, gender, med_hz,
raw_text, words[].syl[] with t0/t1/st/st0/st1/voiced/from_end; optional syl "stress" (bool) and utterance "type").
Language-specific parts are only the vowel letters (--vowels, for letter/consonant counts) and the stress default
(the bank's "stress" field, else from_end == 1 = Polish penultimate). Labels (emotions) are taken from the data.
--focus prints per-clip numbers (against the corpus norms) for a list of file_ids.

nEMO is CC BY-NC-SA: nothing per-utterance leaves ~/.cache. Needs numpy (+ scikit-learn for k-means/silhouette).

Measurement notes:
- Syllable span = bank t0..t1 (written syllables; a word's last syllable ends at its last letter's CTC span).
  CTC (MMS_FA) spans are peaky: the last letter before a pause stops early, so word-final syllables before a gap
  are re-ended here on the waveform ("t1x": the loudness stays above the utterance's p95 - 25 dB). Both the raw
  and the fixed lengthening are reported. Bank v2 (field "v": 2) grows word edges itself, so the fix is skipped there.
- st = median pitch of the syllable in semitones over the utterance's median (bank field); a syllable counts as
  voiced when its voiced share >= 0.5.
- Duration factors are exp(beta) of log syllable duration, with a per-utterance fixed effect (each line is its own
  baseline, so speaker, emotion and rate drop out) and the number of letters as a covariate.
"""
import json
import math
import re
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

VOWELS = "aeiouyąęó"
EMOS = ["neutral", "sadness", "happiness", "anger", "fear", "surprised"]  # replaced by the bank's labels in main()
WH = {"co", "gdzie", "kto", "dlaczego", "jak", "kiedy", "czemu", "ile", "który", "która", "które", "jaki", "jaka",
      "jakie", "skąd", "dokąd", "kogo", "komu", "czego", "czym"}


def q(a, ps=(10, 25, 50, 75, 90)):
    a = np.asarray([x for x in a if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if not len(a):
        return {"n": 0}
    d = {f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps}
    d["n"] = int(len(a))
    return d


def letters(s):
    return len(re.sub(r"[^\wąćęłńóśźż]", "", s.lower()))


# Polish adapter: written letters -> approximate phone count (digraphs and a softening "i" before a vowel are one
# phone). Other languages: pass --digraphs "" (letters are used as phones).
DIGRAPHS = ["dzi", "ch", "cz", "dz", "dź", "dż", "rz", "sz", "ci", "si", "zi", "ni"]


def phones(s):
    w = re.sub(r"[^\wąćęłńóśźż]", "", s.lower())
    n, k = 0, 0
    while k < len(w):
        for dg in DIGRAPHS:
            if w.startswith(dg, k) and (not dg.endswith("i") or (k + len(dg) < len(w) and w[k + len(dg)] in VOWELS)):
                k += len(dg)
                break
        else:
            k += 1
        n += 1
    return n


def consonants(s):
    w = re.sub(r"[^\wąćęłńóśźż]", "", s.lower())
    return sum(1 for c in w if c not in VOWELS)


def wav_db(path):
    """10 ms frame loudness (dB, 25 ms window) of a wav; (times, db)."""
    with wave.open(str(path)) as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(float)
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    hop, win = int(sr * 0.01), int(sr * 0.025)
    nf = max(1, (len(x) - win) // hop)
    fr = np.lib.stride_tricks.as_strided(x, (nf, win), (x.strides[0] * hop, x.strides[0]))
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-9)
    return np.arange(nf) * 0.01 + 0.0125, db


def comma_flags(raw, words):
    """Per bank word: True when the raw text puts a comma (or ; : –) after it. None when tokens don't line up."""
    toks = [t for t in raw.split() if re.search(r"[\wąćęłńóśźż]", t, re.I)]
    if len(toks) != len(words):
        return None
    return [bool(re.search(r"[,;:–—]\W*$", t)) for t in toks]


def sent_type(u):
    if u.get("type"):
        return u["type"]
    raw = u.get("raw_text", "").strip()
    if raw.endswith("?"):
        first = raw.split()[0].lower().strip("„\"") if raw.split() else ""
        return "wh" if first in WH else "yesno"
    if raw.endswith("!"):
        return "exclamation"
    return "statement"


def load(bank_p):
    wav_dir = Path(bank_p).parent / "wav"
    utts = []
    for line in open(bank_p):
        u = json.loads(line)
        ws = u.get("words") or []
        if not ws:
            continue
        if u.get("score") is not None and u["score"] < 0.7:  # bank v2: mean CTC letter probability; bad alignment
            continue
        u["emotion"] = u.get("emotion") or u.get("label") or "all"
        u.setdefault("gender", "unknown")
        u.setdefault("speaker_id", "unknown")
        if "clauses" in u:  # bank v2: word indices followed by , ; : or a dash
            cf = [i in set(u["clauses"]) for i in range(len(ws))]
        else:
            cf = comma_flags(u.get("raw_text", ""), ws)
        u["_commas"] = cf
        wp = wav_dir / f"{u['file_id']}.wav"
        # bank v2 already grows word edges next to silence into the speech; the waveform fix is for v1 only
        tdb = wav_db(wp) if wp.exists() and u.get("v", 1) < 2 else None
        if tdb is not None:
            thr = float(np.percentile(tdb[1], 95)) - 25
        syls = []
        for wi, w in enumerate(ws):
            nxt = ws[wi + 1]["t0"] if wi + 1 < len(ws) else None
            comma = bool(cf and cf[wi])
            utt_final = wi + 1 == len(ws)
            nsy = len(w["syl"])
            for s in w["syl"]:
                d = dict(s)
                d.update(wi=wi, nw=len(ws), nsy=nsy, comma=comma, utt_final=utt_final, word=w["w"],
                         nl=letters(s["syl"]), nph=phones(s["syl"]), nc=consonants(s["syl"]), dur=s["t1"] - s["t0"])
                d["word_final"] = s["from_end"] == 0
                d["gap"] = (nxt - w["t1"]) if nxt is not None else None
                d["t1x"] = s["t1"]
                if d["word_final"] and tdb is not None and (utt_final or (d["gap"] or 0) > 0.03):
                    lim = nxt if nxt is not None else s["t1"] + 0.6
                    t_, db_ = tdb
                    k = int(np.searchsorted(t_, s["t1"]))
                    while k < len(t_) and t_[k] < lim and db_[k] > thr:
                        k += 1
                    d["t1x"] = max(s["t1"], float(t_[min(k, len(t_) - 1)]) if k < len(t_) else s["t1"])
                    d["t1x"] = min(d["t1x"], lim)
                d["durx"] = d["t1x"] - s["t0"]
                syls.append(d)
        # pauses after the fixed word ends
        for d in syls:
            if d["word_final"] and d["gap"] is not None:
                d["gapx"] = max(0.0, ws[d["wi"] + 1]["t0"] - d["t1x"])
        u["_syls"] = syls
        u["_type"] = sent_type(u)
        utts.append(u)
    return utts


def fe_regression(rows, feats, ycol="ldur"):
    """Within-utterance OLS: y and X demeaned per utterance. rows: dicts with 'uid', ycol and feats."""
    by = defaultdict(list)
    for r in rows:
        by[r["uid"]].append(r)
    Y, X = [], []
    for g in by.values():
        if len(g) < 3:
            continue
        y = np.array([r[ycol] for r in g])
        x = np.array([[r[f] for f in feats] for r in g], float)
        Y.append(y - y.mean())
        X.append(x - x.mean(0))
    Y, X = np.concatenate(Y), np.vstack(X)
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ b
    dof = max(1, len(Y) - len(feats) - len(by))
    s2 = float(res @ res) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return {f: {"factor": round(float(np.exp(bb)), 3), "ci95": [round(float(np.exp(bb - 1.96 * e)), 3),
                                                              round(float(np.exp(bb + 1.96 * e)), 3)]}
            for f, bb, e in zip(feats, b, se)}, float(np.sqrt(s2)), len(Y)


def dur_rows(utts, durcol="durx"):
    rows = []
    for u in utts:
        ss = u["_syls"]
        for j, d in enumerate(ss):
            du = d[durcol]
            if not (0.03 <= du <= 1.2):
                continue
            mono = d["nsy"] == 1
            phr_end = d["word_final"] and (d["utt_final"] or d["comma"])
            rows.append({
                "uid": u["file_id"], "ldur": math.log(du), "emotion": u["emotion"],
                "penult": float(not mono and d["from_end"] == 1),
                "final_poly": float(not mono and d["from_end"] == 0),
                "mono": float(mono),
                "utt_final": float(d["word_final"] and d["utt_final"]),
                "comma_final": float(d["word_final"] and d["comma"] and not d["utt_final"]),
                "pause_final": float(d["word_final"] and not phr_end and (d.get("gapx") or 0) > 0.1),
                "utt_final_penult": float(d["utt_final"] and not mono and d["from_end"] == 1),
                "utt_initial": float(j == 0),
                "phones": float(d["nph"]),
            })
    return rows


FEATS = ["penult", "final_poly", "mono", "utt_final", "comma_final", "pause_final", "utt_final_penult",
         "utt_initial", "phones"]


def duration_stats(utts):
    out = {}
    for col in ("durx", "dur"):
        rows = dur_rows(utts, col)
        fac, sd, n = fe_regression(rows, FEATS)
        out[f"factors_{'fixed_end' if col == 'durx' else 'raw_ctc'}"] = fac
        if col == "durx":
            out["residual_sd_log"] = round(sd, 3)
            out["n_syll"] = n
    # per emotion and per rate tertile (fixed ends)
    rows = dur_rows(utts, "durx")
    out["factors_by_emotion"] = {}
    for e in EMOS:
        rr = [r for r in rows if r["emotion"] == e]
        if len(rr) > 200:
            f, _, n = fe_regression(rr, FEATS)
            out["factors_by_emotion"][e] = {k: f[k]["factor"] for k in ("penult", "utt_final", "comma_final",
                                                                        "mono", "phones")} | {"n": n}
    rate = {}
    for u in utts:
        sp = sum(w["t1"] - w["t0"] for w in u["words"])
        ns = sum(len(w["syl"]) for w in u["words"])
        if sp > 0.3:
            rate[u["file_id"]] = ns / sp
    out["rate_syl_per_s"] = q(rate.values())
    cuts = np.percentile(list(rate.values()), [33.3, 66.7])
    out["factors_by_rate_tertile"] = {}
    for name, lo, hi in (("slow", 0, cuts[0]), ("mid", cuts[0], cuts[1]), ("fast", cuts[1], 99)):
        rr = [r for r in rows if lo <= rate.get(r["uid"], -1) < hi]
        f, _, n = fe_regression(rr, FEATS)
        out["factors_by_rate_tertile"][name] = {k: f[k]["factor"] for k in ("penult", "utt_final", "comma_final",
                                                                            "mono")} | {
            "rate_lo": round(float(lo), 2), "rate_hi": round(float(hi), 2), "n": n}
    # absolute durations (s)
    by = defaultdict(list)
    for u in utts:
        for d in u["_syls"]:
            if not 0.03 <= d["durx"] <= 1.2:
                continue
            if d["nsy"] == 1:
                pos = "mono"
            else:
                pos = {0: "final", 1: "penult"}.get(d["from_end"], "antepenult+")
            fin = "utt_final" if d["utt_final"] and d["word_final"] else (
                "comma_final" if d["comma"] and d["word_final"] else "inner")
            if d["utt_final"] and pos == "penult":
                fin = "utt_final_word"
            by[f"{pos}|{fin}"].append(d["durx"])
            by[f"letters={min(d['nl'], 6)}"].append(d["durx"])
            by[f"phones={min(d['nph'], 5)}"].append(d["durx"])
            by[f"consonants={min(d['nc'], 4)}"].append(d["durx"])
    out["abs_syl_s"] = {k: q(v) for k, v in sorted(by.items())}
    # by emotion: syllable duration and rate
    out["by_emotion"] = {}
    for e in EMOS:
        uu = [u for u in utts if u["emotion"] == e]
        out["by_emotion"][e] = {
            "syl_s": q([d["durx"] for u in uu for d in u["_syls"] if 0.03 <= d["durx"] <= 1.2]),
            "rate_syl_per_s": q([rate[u["file_id"]] for u in uu if u["file_id"] in rate]),
        }
    # within-line variability
    cv, cv_inner, mx, res_cv = [], [], [], []
    for u in utts:
        dd = np.array([d["durx"] for d in u["_syls"] if 0.03 <= d["durx"] <= 1.2])
        di = np.array([d["durx"] for d in u["_syls"] if 0.03 <= d["durx"] <= 1.2 and not d["utt_final"]])
        if len(dd) >= 5:
            cv.append(dd.std() / dd.mean())
            mx.append(dd.max() / np.median(dd))
        if len(di) >= 5:
            cv_inner.append(di.std() / di.mean())
    out["cv_within_line"] = q(cv)
    out["cv_within_line_excl_last_word"] = q(cv_inner)
    out["max_over_median_within_line"] = q(mx, (50, 90, 95, 99))
    # neighbouring syllables: duration ratio (inside a word)
    nb = []
    for u in utts:
        ss = u["_syls"]
        for a, b in zip(ss, ss[1:]):
            if a["wi"] == b["wi"] and 0.03 <= a["durx"] <= 1.2 and 0.03 <= b["durx"] <= 1.2:
                nb.append(abs(math.log(b["durx"] / a["durx"])))
    out["neighbour_ratio_in_word"] = {k: (round(math.exp(v), 3) if k != "n" else v) for k, v in
                                      q(nb, (50, 90, 95, 99)).items()}
    # how much the CTC fix extended final syllables
    out["ctc_end_fix_s"] = q([d["t1x"] - d["t1"] for u in utts for d in u["_syls"]
                              if d["word_final"] and d["utt_final"]])
    # duration profile of the last 4 syllables, against the line's median syllable
    prof = defaultdict(list)
    for u in utts:
        ss = [d for d in u["_syls"]]
        dd = [d["durx"] for d in ss if 0.03 <= d["durx"] <= 1.2]
        if len(ss) < 6 or not dd:
            continue
        m = float(np.median(dd))
        for k in range(1, 5):
            prof[f"s-{k}"].append(ss[-k]["durx"] / m)
    out["last4_over_line_median"] = {k: q(v, (25, 50, 75)) for k, v in sorted(prof.items())}
    return out, rate


def stressed(d):
    if "stress" in d:
        return bool(d["stress"])
    return d["nsy"] > 1 and d["from_end"] == 1


def vs(d):
    """Reliable pitch: voiced share >= 0.5 and within +-12 st of the line median (beyond = creak or tracker octave)."""
    return d.get("st") is not None and (d.get("voiced") or 0) >= 0.5 and abs(d["st"]) <= 12


def pitch_stats(utts, spk_neutral):
    out = {}
    # end of line: last 3 syllables, by type x emotion x gender
    end = defaultdict(lambda: defaultdict(list))
    for u in utts:
        ss = u["_syls"]
        if len(ss) < 4:
            continue
        key = f"{u['_type']}|{u['emotion']}|{u['gender']}"
        for k in (1, 2, 3):
            if vs(ss[-k]):
                end[key][f"s-{k}"].append(ss[-k]["st"])
        if ss[-1].get("st0") is not None and ss[-1].get("st1") is not None and vs(ss[-1]):
            end[key]["glide_last"].append(ss[-1]["st1"] - ss[-1]["st0"])
        if vs(ss[-1]) and vs(ss[-2]):
            end[key]["last_minus_penult"].append(ss[-1]["st"] - ss[-2]["st"])
        end[key]["unvoiced_last"].append(0.0 if vs(ss[-1]) else 1.0)
    out["end"] = {k: {kk: q(vv, (25, 50, 75)) if kk != "unvoiced_last" else round(float(np.mean(vv)), 3)
                      for kk, vv in sorted(v.items())} for k, v in sorted(end.items())}
    # end, emotion only (both sexes)
    end2 = defaultdict(lambda: defaultdict(list))
    for u in utts:
        ss = u["_syls"]
        if len(ss) < 4:
            continue
        for k in (1, 2, 3, 4):
            if vs(ss[-k]):
                end2[u["emotion"]][f"s-{k}"].append(ss[-k]["st"])
        if vs(ss[-1]) and vs(ss[-2]):
            end2[u["emotion"]]["last_minus_penult"].append(ss[-1]["st"] - ss[-2]["st"])
            mv = ss[-1]["st"] - ss[-2]["st"]
            end2[u["emotion"]]["rise_gt1"].append(float(mv > 1))
            end2[u["emotion"]]["fall_lt-1"].append(float(mv < -1))
    out["end_by_emotion"] = {e: {kk: (q(vv, (25, 50, 75)) if not kk.startswith(("rise", "fall"))
                                      else round(float(np.mean(vv)), 3)) for kk, vv in sorted(v.items())}
                             for e, v in end2.items()}
    # range, level, declination, peak
    rng, lvl, decl, decl_str, peak_fe, peak_rel, peak_str, peak_wi = (defaultdict(list) for _ in range(8))
    steps_in, steps_x, steps_all, glides = [], [], defaultdict(list), []
    for u in utts:
        ss = [d for d in u["_syls"] if vs(d)]
        key = f"{u['emotion']}|{u['gender']}"
        if u["speaker_id"] in spk_neutral and u.get("med_hz"):
            lvl[key].append(12 * math.log2(u["med_hz"] / spk_neutral[u["speaker_id"]]))
        if len(ss) < 5:
            continue
        st = np.array([d["st"] for d in ss])
        rng[key].append(float(st.max() - st.min()))
        rng[key + "|p90-p10"].append(float(np.percentile(st, 90) - np.percentile(st, 10)))
        tm = np.array([(d["t0"] + d["t1"]) / 2 for d in ss])
        if np.ptp(tm) > 0.5:
            decl[u["emotion"]].append(float(np.polyfit(tm, st, 1)[0]))
            ks = [j for j, d in enumerate(ss) if stressed(d)]
            if len(ks) >= 3 and np.ptp(tm[ks]) > 0.5:
                decl_str[u["emotion"]].append(float(np.polyfit(tm[ks], st[ks], 1)[0]))
        allv = u["_syls"]
        j = int(np.argmax(st))
        pk = ss[j]
        idx_all = allv.index(pk)
        peak_fe[u["emotion"]].append(len(allv) - 1 - idx_all)
        peak_rel[u["emotion"]].append(idx_all / max(1, len(allv) - 1))
        peak_str[u["emotion"]].append(float(stressed(pk)))
        peak_wi[u["emotion"]].append(min(pk["wi"], 4))
        for a, b in zip(u["_syls"], u["_syls"][1:]):
            if vs(a) and vs(b):
                dlt = b["st"] - a["st"]
                (steps_in if a["wi"] == b["wi"] else steps_x).append(dlt)
                steps_all[u["emotion"]].append(dlt)
        for d in ss:
            if d.get("st0") is not None and d.get("st1") is not None:
                glides.append(d["st1"] - d["st0"])
    out["range_st_max_min"] = {k: q(v, (25, 50, 75)) for k, v in sorted(rng.items()) if "p90" not in k}
    out["range_st_p90_p10"] = {k.replace("|p90-p10", ""): q(v, (25, 50, 75)) for k, v in sorted(rng.items())
                               if "p90" in k}
    out["level_st_vs_speaker_neutral"] = {k: q(v, (25, 50, 75)) for k, v in sorted(lvl.items())}
    out["declination_st_per_s"] = {k: q(v, (25, 50, 75)) for k, v in decl.items()}
    out["declination_stressed_st_per_s"] = {k: q(v, (25, 50, 75)) for k, v in decl_str.items()}
    out["peak_syllables_from_end"] = {k: q(v, (10, 25, 50, 75, 90)) for k, v in peak_fe.items()}
    out["peak_rel_position"] = {k: q(v, (25, 50, 75)) for k, v in peak_rel.items()}
    out["peak_on_stressed_share"] = {k: round(float(np.mean(v)), 3) for k, v in peak_str.items()}
    out["peak_word_index_share"] = {k: {str(i): round(float(np.mean(np.array(v) == i)), 3) for i in range(5)}
                                    for k, v in peak_wi.items()}
    out["step_st_abs"] = {"in_word": q(np.abs(steps_in), (50, 75, 90, 95, 99)),
                          "across_words": q(np.abs(steps_x), (50, 75, 90, 95, 99))}
    out["step_st_signed"] = {"in_word": q(steps_in, (5, 25, 50, 75, 95)),
                             "across_words": q(steps_x, (5, 25, 50, 75, 95))}
    out["step_st_abs_by_emotion"] = {k: q(np.abs(v), (50, 90, 95, 99)) for k, v in steps_all.items()}
    out["glide_in_syllable_st"] = q(glides, (5, 25, 50, 75, 95))
    out["glide_in_syllable_abs_st"] = q(np.abs(glides), (50, 90, 95, 99))
    return out


def boundary_stats(utts):
    out = {}
    mv_c, mv_u, st_c, gap_c, gap_n, gap_n_all = [], [], [], [], [], []
    cls_c = []
    for u in utts:
        ss = u["_syls"]
        for i, d in enumerate(ss):
            if not d["word_final"]:
                continue
            # end move: the word's last syllable against the preceding syllable (the stressed one in a polysyllable)
            prev = ss[i - 1] if i > 0 else None
            mv = (d["st"] - prev["st"]) if prev is not None and vs(d) and vs(prev) else None
            if d["comma"] and not d["utt_final"]:
                if mv is not None:
                    mv_c.append(mv)
                    cls_c.append("rise" if mv > 1 else "fall" if mv < -1 else "level")
                if vs(d):
                    st_c.append(d["st"])
                if d.get("gapx") is not None:
                    gap_c.append(d["gapx"])
            elif d["utt_final"]:
                if mv is not None:
                    mv_u.append(mv)
            elif d.get("gapx") is not None:
                gap_n_all.append(d["gapx"])
                if u["_commas"] is not None:
                    gap_n.append(d["gapx"])
        # glide inside the comma syllable
    out["comma_end_move_st"] = q(mv_c, (10, 25, 50, 75, 90))
    out["comma_end_class_share"] = {c: round(cls_c.count(c) / max(1, len(cls_c)), 3) for c in ("rise", "level", "fall")}
    out["comma_last_syl_st"] = q(st_c, (25, 50, 75))
    out["utt_final_end_move_st"] = q(mv_u, (10, 25, 50, 75, 90))
    out["comma_pause_s"] = q(gap_c, (10, 25, 50, 75, 90))
    out["comma_pause_gt_0.1_share"] = round(float(np.mean(np.array(gap_c) > 0.1)), 3) if gap_c else None
    out["word_gap_no_comma_s"] = q(gap_n_all, (50, 75, 90, 95, 99))
    out["word_gap_no_comma_gt_0.1_share"] = round(float(np.mean(np.array(gap_n_all) > 0.1)), 3) if gap_n_all else None
    out["n_utts_with_comma_aligned"] = sum(1 for u in utts if u["_commas"] and any(u["_commas"][:-1]))
    return out


def contour(u, n=8):
    ss = u["_syls"]
    if len(ss) < 6:
        return None
    y = np.array([d["st"] if vs(d) else np.nan for d in ss], float)
    ok = ~np.isnan(y)
    if ok.mean() < 0.6:
        return None
    x = np.arange(len(y))
    y = np.interp(x, x[ok], y[ok])
    return np.interp(np.linspace(0, len(y) - 1, n), x, y)


def tail(u, k=4):
    ss = u["_syls"]
    if len(ss) < k + 2:
        return None
    y = np.array([d["st"] if vs(d) else np.nan for d in ss[-(k + 2):]], float)
    ok = ~np.isnan(y)
    if ok.sum() < k:
        return None
    x = np.arange(len(y))
    y = np.interp(x, x[ok], y[ok])
    return y[-k:]


def describe(c, kind):
    c = [round(float(v), 1) for v in c]
    j = int(np.argmax(c))
    n = len(c)
    if kind == "line":
        where = "early" if j < n / 3 else "mid-line" if j < 2 * n / 3 else "late"
        return (f"starts at {c[0]:+.1f} st, peak {c[j]:+.1f} st {where} (point {j + 1}/{n}), "
                f"ends {c[-1]:+.1f} st; overall drop {c[-1] - c[j]:+.1f} st from the peak")
    return f"last {n} syllables at " + ", ".join(f"{v:+.1f}" for v in c) + f" st (move into the last {c[-1] - c[-2]:+.1f})"


def templates(utts, kind, kmax=6, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    X, U = [], []
    for u in utts:
        v = contour(u) if kind == "line" else tail(u)
        if v is not None:
            X.append(v)
            U.append(u)
    X = np.array(X)
    best = None
    sil = {}
    for k in range(3, kmax + 1):
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        s = silhouette_score(X, km.labels_, sample_size=min(3000, len(X)), random_state=seed)
        sil[k] = round(float(s), 3)
        if best is None or s > best[0] + 0.01:
            best = (s, k, km)
    _, k, km = best
    order = np.argsort(-np.bincount(km.labels_))
    res, ex = [], {}
    for rank, c in enumerate(order):
        m = km.labels_ == c
        cen = km.cluster_centers_[c]
        spread = np.percentile(np.abs(X[m] - cen), 50, axis=0)
        tid = f"{'L' if kind == 'line' else 'E'}{rank + 1}"
        emo = {e: round(float(np.mean([U[i]["emotion"] == e for i in np.where(m)[0]])), 3) for e in EMOS}
        # share of each emotion's lines in this template
        emo_in = {e: round(float(np.sum(m & np.array([x["emotion"] == e for x in U])) /
                                 max(1, sum(x["emotion"] == e for x in U))), 3) for e in EMOS}
        gen = {g: round(float(np.sum(m & np.array([x["gender"] == g for x in U])) /
                              max(1, sum(x["gender"] == g for x in U))), 3) for g in ("male", "female")}
        dist = np.linalg.norm(X[m] - cen, axis=1)
        med = [U[i]["file_id"] for i in np.where(m)[0][np.argsort(dist)[:5]]]
        ex[tid] = med
        res.append({"id": tid, "st": [round(float(v), 2) for v in cen],
                    "abs_dev_median_st": [round(float(v), 2) for v in spread], "share": round(float(m.mean()), 3),
                    "emotion_mix": emo, "share_of_emotion": emo_in, "share_of_gender": gen,
                    "say": describe(cen, kind), "n": int(m.sum())})
    return {"k": int(k), "silhouette": sil, "n": int(len(X)), "templates": res}, ex


def focus_report(utts, ids, model):
    """Per-clip numbers for a focus list, each against the corpus percentiles."""
    by = {u["file_id"]: u for u in utts}
    for fid in ids:
        u = by.get(fid)
        if u is None:
            print(fid, "not in bank")
            continue
        ss = u["_syls"]
        dd = np.array([d["durx"] for d in ss if 0.03 <= d["durx"] <= 1.2])
        vv = [d for d in ss if vs(d)]
        st = np.array([d["st"] for d in vv]) if vv else np.array([0.0])
        last = ss[-1]
        fin = last["durx"] / float(np.median(dd)) if len(dd) else float("nan")
        mv = (ss[-1]["st"] - ss[-2]["st"]) if len(ss) > 1 and vs(ss[-1]) and vs(ss[-2]) else None
        pk = ss.index(vv[int(np.argmax(st))]) if vv else -1
        sp = sum(w["t1"] - w["t0"] for w in u["words"])
        commas = [round(d.get("gapx") or 0, 2) for d in ss if d["word_final"] and d["comma"] and not d["utt_final"]]
        print(f"{fid}: syl={len(ss)} rate={len(ss) / max(sp, 0.1):.1f}/s cv={dd.std() / dd.mean():.2f} "
              f"last/med={fin:.2f} range={st.max() - st.min():.1f}st end_move={mv if mv is None else round(mv, 1)}st "
              f"last_st={last.get('st')} peak_from_end={len(ss) - 1 - pk} voiced_share={len(vv) / len(ss):.2f} "
              f"comma_pauses={commas}")


def derive_rules(m):
    """Recommended build / prompt parameters, all read off the measured aggregates above."""
    d, p = m["duration"], m["pitch"]
    f = {k: v["factor"] for k, v in d["factors_fixed_end"].items()}
    em = d["factors_by_emotion"]
    return {
        "duration_vs_tts_inner_reading": {
            "note": "for a TTS that reads the line as non-final (e.g. Edge with a trailing word): keep its syllable "
                    "lengths, multiply only these; penult/word-final factors are already in any TTS's reading",
            "line_final_syllable": f["utt_final"], "last_word_penult": f["utt_final_penult"],
            "comma_final_syllable": f["comma_final"], "pause_final_syllable": f["pause_final"],
            "line_final_syllable_by_emotion": {e: v["utt_final"] for e, v in em.items()}},
        "duration_absolute": {
            "note": "syllable seconds at the median rate: median by phone count x position factors; scale by "
                    "(median rate / target rate)",
            "median_rate_syl_per_s": d["rate_syl_per_s"].get("p50"),
            "by_phones_s": {k.split("=")[1]: v.get("p50") for k, v in d["abs_syl_s"].items()
                            if k.startswith("phones=")},
            "per_phone": f["phones"], "penult": f["penult"], "word_final": f["final_poly"], "mono": f["mono"],
            "line_final_extra": f["utt_final"], "last_word_penult_extra": f["utt_final_penult"],
            "residual_sd_log": d["residual_sd_log"]},
        "duration_limits": {"cv_within_line_p90": d["cv_within_line"].get("p90"),
                            "max_over_line_median_p95": d["max_over_median_within_line"].get("p95"),
                            "neighbour_ratio_in_word_p95": d["neighbour_ratio_in_word"].get("p95")},
        "max_step_st": {"all_p95": p["step_st_abs"]["in_word"].get("p95"),
                        "all_p99": p["step_st_abs"]["in_word"].get("p99"),
                        "by_emotion_p95": {e: v.get("p95") for e, v in p["step_st_abs_by_emotion"].items()}},
        "end_last_syllable_st_p50": {e: v["s-1"].get("p50") for e, v in p["end_by_emotion"].items() if "s-1" in v},
        "end_move_last_minus_prev_st_p50": {e: v["last_minus_penult"].get("p50")
                                            for e, v in p["end_by_emotion"].items() if "last_minus_penult" in v},
        "declination_st_per_s_p50": {e: v.get("p50") for e, v in p["declination_st_per_s"].items()},
    }


def shape_classes(utts):
    """Rule-based line shapes: where the peak is (early = first 30 % of syllables, late = last 3 syllables, else mid)
    x how the line ends (the last reliable syllable among the last two minus the reliable syllable before it: fall
    < -1.5 st, rise > +1.5, else level). Per class: share (overall and per label), the median 8-point contour, the median last-4 st and the
    median last-4 durations over the line's median syllable."""
    cls = defaultdict(list)
    for u in utts:
        ss = u["_syls"]
        c = contour(u)
        if c is None or len(ss) < 6:
            continue
        vv = [j for j, d in enumerate(ss) if vs(d)]
        j = max(vv, key=lambda j: ss[j]["st"])
        n = len(ss)
        pk = "early" if j < 0.3 * n else "late" if j >= n - 3 else "mid"
        # end move: the last reliable syllable among the last two against the reliable syllable before it
        # (a creaky or devoiced last syllable is common in statements; its neighbour then carries the end tone)
        lv = [k for k in vv if k >= n - 2]
        if not lv or lv[-1] == vv[0]:
            end = "unvoiced_end"
        else:
            a = vv[vv.index(lv[-1]) - 1]
            mv = ss[lv[-1]]["st"] - ss[a]["st"]
            end = "fall" if mv < -1.5 else "rise" if mv > 1.5 else "level"
        dd = [d["durx"] for d in ss if 0.03 <= d["durx"] <= 1.2]
        m = float(np.median(dd))
        t = tail(u)
        cls[f"{pk}-peak/{end}"].append((u, c, t, [ss[-k]["durx"] / m for k in (4, 3, 2, 1)]))
    tot = sum(len(v) for v in cls.values())
    out, ex = {}, {}
    for k, v in sorted(cls.items(), key=lambda kv: -len(kv[1])):
        C = np.array([x[1] for x in v])
        T = np.array([x[2] for x in v if x[2] is not None]) if any(x[2] is not None for x in v) else None
        D = np.array([x[3] for x in v])
        out[k] = {"share": round(len(v) / tot, 3), "n": len(v),
                  "share_of_emotion": {e: round(sum(x[0]["emotion"] == e for x in v) /
                                             max(1, sum(u["emotion"] == e for u in utts)), 3) for e in EMOS},
                  "contour8_st_p50": [round(float(x), 1) for x in np.median(C, 0)],
                  "contour8_st_iqr": [round(float(b - a), 1) for a, b in zip(*np.percentile(C, [25, 75], 0))],
                  "last4_st_p50": [round(float(x), 1) for x in np.median(T, 0)] if T is not None else None,
                  "last4_dur_over_median_p50": [round(float(x), 2) for x in np.median(D, 0)]}
        cen = np.median(C, 0)
        ex[k] = [v[i][0]["file_id"] for i in np.argsort(np.linalg.norm(C - cen, axis=1))[:5]]
    return out, ex


def main():
    args = sys.argv[1:]
    focus = None
    if "--focus" in args:
        i = args.index("--focus")
        focus = json.load(open(Path(args[i + 1]).expanduser()))
        del args[i:i + 2]
    if "--digraphs" in args:
        i = args.index("--digraphs")
        global DIGRAPHS
        DIGRAPHS = [x for x in args[i + 1].split(",") if x]
        del args[i:i + 2]
    if "--vowels" in args:
        i = args.index("--vowels")
        global VOWELS
        VOWELS = args[i + 1]
        del args[i:i + 2]
    bank_p = Path(args[0]).expanduser()
    out_dir = Path(args[1] if len(args) > 1 else "~/.cache/lektor-bench/learn/patterns").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    utts = load(bank_p)
    global EMOS
    EMOS = sorted({u["emotion"] for u in utts}, key=lambda e: (e not in EMOS, EMOS.index(e) if e in EMOS else 0, e))
    # speaker's neutral level: median of med_hz over his neutral lines
    spk = defaultdict(list)
    for u in utts:
        if u["emotion"] == "neutral" and u.get("med_hz"):
            spk[u["speaker_id"]].append(u["med_hz"])
    spk_neutral = {k: float(np.median(v)) for k, v in spk.items()}
    model = {
        "source": "nEMO (CC BY-NC-SA) via bank.jsonl; aggregates only",
        "n_utts": len(utts),
        "n_by_emotion": {e: sum(u["emotion"] == e for u in utts) for e in EMOS},
        "n_by_type": {t: sum(u["_type"] == t for u in utts) for t in sorted({u["_type"] for u in utts})},
        "n_speakers": len({u["speaker_id"] for u in utts}),
    }
    model["duration"], _ = duration_stats(utts)
    model["pitch"] = pitch_stats(utts, spk_neutral)
    model["boundaries"] = boundary_stats(utts)
    model["shape_classes"], ex0 = shape_classes(utts)
    tl, ex1 = templates(utts, "line")
    te, ex2 = templates(utts, "tail")
    model["templates"] = {"line": tl, "tail": te,
                          "note": "line: per-syllable st (vs the utterance median) resampled to 8 points by syllable "
                                  "index; tail: st of the last 4 syllables. k-means, k by silhouette."}
    model["rules"] = derive_rules(model)
    (out_dir / "pl_prosody_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1))
    (out_dir / "examples.json").write_text(json.dumps(ex0 | ex1 | ex2, indent=1))
    if focus:
        focus_report(utts, focus, model)
    else:
        print(json.dumps(model, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
