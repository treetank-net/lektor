"""Can an LLM PICK the right melody from a narrow, code-built candidate set? (agent "pick", 2026-12-23)

Owner's hypothesis: the LLM fails at prosody when it gets material without context, unreadable drawings or no prior
search; with a narrow search space prepared by code and a comparative picture it can read, it can choose well.
teach_eval.py showed the LLM inventing a contour ties with the code (r ~0.51); here it only chooses.

  llm_pick.py build                 candidates + one PNG per held-out line -> OUT/cands.json, OUT/img/<anon>.png
  llm_pick.py run COND --model M    COND = img (PNG) or tab (same candidates as number tables); LLM answers cached
                                    in OUT/raw/; --only N limits to the first N lines (pilot)
  llm_pick.py score                 metrics vs the real recording + paired statistics -> OUT/results.json, a table

Held-out set: teach_eval's split (learn/teach/split.json), on the full bank (corpora/nEMO/bank.jsonl).
Per line, all on the target's syllable grid ([start st, end st, length factor], st vs the line median):
  - nb1..nb3: retrieved neighbours transplanted (teach_retrieve.retrieve k=12 -> transplant, near-duplicates dropped:
    pitch r > 0.9 with an already kept one); pool = bank minus the target sentence (every emotion) and speaker;
  - blend: teach_retrieve.predict(mode="blend") (the code's default, the baseline);
  - tpl: teach_retrieve.rule_template;
  - ref: the "actor reference" = ANOTHER speaker's reading of the same sentence, same emotion (seeded choice among
    those available; falls back to any emotion and records it). Its own st0/st1 and length shares.
  - mix: pitch 0.5 ref + 0.5 blend, lengths geometric mean.
Letters A.. are assigned in a seeded random order per line (no position bias toward the baseline).
Note: the reference shares the target's text and syllables. In the film the actor speaks English on another
syllable grid, so this is an optimistic stand-in for "follow the actor".

nEMO is CC BY-NC-SA: everything per-utterance (PNGs, prompts, answers, candidates) stays in OUT (~/.cache).
"""
import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import teach_retrieve as tr  # noqa: E402
import teach_eval as te  # noqa: E402

OUT = Path(os.environ.get("PICK_OUT", Path.home() / ".cache/lektor-bench/learn/pick"))
SPLIT = Path.home() / ".cache/lektor-bench/learn/teach/split.json"
BANK = Path.home() / ".cache/lektor-bench/corpora/nEMO/bank.jsonl"
BATCH = 4
SEED = 23

RULES_SHORT = """Polish statement prosody (measured on a Polish emotional speech corpus):
- Stress is on the penultimate syllable of a word (CAPITALS). The line's peak is usually early (first or second
  word), then pitch steps down gradually; steps between neighbouring syllables are mostly small (|step| < 2 st,
  rarely > 6 st), and Polish rarely jumps UP between syllables.
- Statements END LOW: the last syllable sits 1-4 st below the line median (neutral glides down ~2 st, anger and
  happiness ~4 st with a step down on the last syllable; sadness stays nearly level, ~1 st below).
- Surprise is a rise-fall: a high peak on the stressed (penultimate) syllable of the last word, then a 4-8 st drop.
- A comma ends level near the median (no big rise); the syllable before a comma is lengthened (x1.3).
- Line-final lengthening: the last syllable is ~1.5x a typical syllable, the penultimate of the last word ~1.15x;
  longer syllables are the ones with more letters.
- Two real speakers reading the same sentence agree only moderately: a single reference is one valid choice, not
  the answer."""

EMO_DESC = te.EMO_DESC


# ------------------------------------------------------------------------------------------------------ data


def load():
    utts = tr.load_bank(BANK)
    by = {u["file_id"]: u for u in utts}
    ids = [i for i in json.load(open(SPLIT))["test"] if i in by]
    return utts, [by[i] for i in ids]


def centred(a):
    a = np.array(a, float)
    a[:, :2] -= np.median(a[:, :2].mean(1))
    a[:, 2] /= a[:, 2].mean()
    return a


def ref_score(r):
    sy = r["syl"]
    st0, st1 = tr.filled([s["st0"] for s in sy]), tr.filled([s["st1"] for s in sy])
    st = tr.filled([s["st"] for s in sy])
    st0 = np.where(np.isnan(st0), st, st0)
    rel = np.array([s["rel"] for s in sy])
    return centred(np.c_[st0, st1, rel])


def pick_reference(u, utts, rng):
    n = len(u["syl"])
    same = [v for v in utts if v["text"] == u["text"] and v["speaker_id"] != u["speaker_id"] and len(v["syl"]) == n]
    se = [v for v in same if v["emotion"] == u["emotion"]]
    cands = se or same
    if not cands:
        return None, None
    cands.sort(key=lambda v: v["file_id"])
    return rng.choice(cands), ("same" if se else "other")


def mid(a):
    return (np.asarray(a)[:, 0] + np.asarray(a)[:, 1]) / 2


def build_candidates(u, utts, rng):
    sy = te.target_sy(u)
    pool = te.pool_for(u, utts)
    coef = tr.fit_dur(pool)
    out = {}
    exs = tr.retrieve(sy, u["emotion"], pool, k=12, gender=u.get("gender"))
    kept = []
    for e in exs:
        c = centred(tr.transplant(sy, e, u["emotion"], coef))
        if all(te.pearson(mid(c), mid(k)) < 0.9 for k in kept):
            kept.append(c)
        if len(kept) == 3:
            break
    for j, c in enumerate(kept):
        out[f"nb{j + 1}"] = c
    blend = centred(tr.predict(sy, u["emotion"], pool, coef, k=5, gender=u.get("gender"), mode="blend")["score"])
    out["blend"] = blend
    out["tpl"] = centred(tr.rule_template(sy))
    ref, kind = pick_reference(u, utts, rng)
    if ref is not None:
        rs = ref_score(ref)
        out["ref"] = rs
        mx = blend.copy()
        mx[:, :2] = 0.5 * rs[:, :2] + 0.5 * blend[:, :2]
        mx[:, 2] = np.sqrt(rs[:, 2] * blend[:, 2])
        out["mix"] = centred(mx)
    names = list(out)
    rng.shuffle(names)
    letters = {chr(65 + i): nm for i, nm in enumerate(names)}
    return {"anon": u["file_id_anon"], "file_id": u["file_id"], "ref_id": ref["file_id"] if ref else None,
            "ref_kind": kind, "letters": letters,
            "cands": {nm: [[round(float(x), 2) for x in row] for row in c] for nm, c in out.items()}}


# ------------------------------------------------------------------------------------------------------ PNG


def render(path, u, rec, ref_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sy = te.target_sy(u)
    n = len(sy)
    labels = [s["syl"].upper() if s["stressed"] else s["syl"] for s in sy]
    letters = rec["letters"]
    cands = {k: np.array(v) for k, v in rec["cands"].items()}
    ref = cands.get("ref")
    if ref_only:  # stage 1 of the query condition: only the reference, drawn as the main line
        letters, cands, ref = {"REF": "ref"}, {"ref": ref}, None
    allv = np.concatenate([c[:, :2].ravel() for c in cands.values()])
    lo, hi = max(-12, np.floor(allv.min()) - 1), min(12, np.ceil(allv.max()) + 1)
    lo, hi = 2 * np.floor(lo / 2), 2 * np.ceil(hi / 2)
    word_starts = [i for i in range(1, n) if sy[i]["wi"] != sy[i - 1]["wi"]]
    stressed = [i for i in range(n) if sy[i]["stressed"]]
    rows = len(letters)
    fig = plt.figure(figsize=(13.3, 1.3 + 2.05 * rows), dpi=90)
    outer = fig.add_gridspec(rows, 1, hspace=0.28)
    note = ("Reference reading (another speaker, same sentence): pitch per syllable (st vs its median) and, below, "
            "syllable lengths (1 = average)." if ref_only else
            "BOLD GREY = reference reading (another speaker, same sentence). Coloured = candidate. "
            "Lower strip = syllable length (bar = candidate, grey outline = reference).")
    fig.suptitle(f'"{u["text"]}"   emotion: {u["emotion"]}   ({n} syllables, CAPS = stressed)\n{note}',
                 fontsize=11, x=0.01, ha="left", y=0.995)
    x = np.arange(n)

    def contour(ax, sc, **kw):
        for i in range(n):
            ax.plot([i - 0.32, i + 0.32], [sc[i, 0], sc[i, 1]], solid_capstyle="round", **kw)
        ax.plot(x, mid(sc), lw=0.8, ls=":", color=kw.get("color"), alpha=0.8)

    for r, (L, nm) in enumerate(sorted(letters.items())):
        c = cands[nm]
        inner = outer[r].subgridspec(2, 1, height_ratios=[3.2, 1], hspace=0.0)
        ax = fig.add_subplot(inner[0])
        axd = fig.add_subplot(inner[1], sharex=ax)
        for i in stressed:
            ax.axvspan(i - 0.5, i + 0.5, color="#fff2c8", zorder=0)
        for i in word_starts:
            ax.axvline(i - 0.5, color="0.55", lw=0.9, zorder=1)
            axd.axvline(i - 0.5, color="0.55", lw=0.9, zorder=1)
        ax.set_yticks(np.arange(lo, hi + 0.1, 2))
        ax.grid(axis="y", color="0.85", lw=0.6)
        ax.axhline(0, color="0.5", lw=0.8)
        if ref is not None:
            contour(ax, ref, color="0.45", lw=6, alpha=0.55)
        contour(ax, c, color="#c0392b", lw=3)
        ax.set_ylim(lo, hi)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel("st", fontsize=8)
        ax.text(0.003, 0.96, L, transform=ax.transAxes, fontsize=20, fontweight="bold", va="top", color="#c0392b",
                bbox=dict(facecolor="white", edgecolor="#c0392b", pad=2))
        ax.tick_params(axis="x", labelbottom=False, length=0)
        if r == 0:
            ax.tick_params(axis="x", labeltop=True)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=9)
        axd.bar(x, c[:, 2], width=0.6, color="#c0392b", alpha=0.75)
        if ref is not None:
            axd.bar(x, ref[:, 2], width=0.8, fill=False, edgecolor="0.3", lw=1.2)
        axd.axhline(1, color="0.6", lw=0.6)
        axd.set_ylim(0, 2.4)
        axd.set_yticks([1])
        axd.tick_params(axis="y", labelsize=6)
        axd.set_xticks(x)
        axd.set_xticklabels(labels, fontsize=9)
        for t, i in zip(axd.get_xticklabels(), range(n)):
            if sy[i]["stressed"]:
                t.set_fontweight("bold")
        axd.set_xlim(-0.6, n - 0.4)
    fig.subplots_adjust(left=0.05, right=0.995, top=1 - 0.95 / (1.3 + 2.05 * rows), bottom=0.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def table_text(u, rec):
    sy = te.target_sy(u)
    labels = [s["syl"].upper() if s["stressed"] else s["syl"] for s in sy]
    w = max(5, max(len(s) for s in labels) + 1)
    head = "syllable:  " + "".join(f"{s:>{w}}" for s in labels)
    lines = [head]
    cands = rec["cands"]

    def rows(name, sc):
        sc = np.array(sc)
        return [f"{name} pitch:".ljust(11) + "".join(f"{v:>+{w}.1f}" for v in mid(sc)),
                f"{name} end  :".ljust(11) + "".join(f"{v:>+{w}.1f}" for v in sc[:, 1]),
                f"{name} len  :".ljust(11) + "".join(f"{v:>{w}.2f}" for v in sc[:, 2])]
    if "ref" in cands:
        lines += rows("REF", cands["ref"])
    for L, nm in sorted(rec["letters"].items()):
        lines += rows(f"  {L}", cands[nm])
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------ LLM

INTRO = """You choose the MELODY (pitch per syllable) and RHYTHM (syllable lengths) for Polish lines to be spoken by a
speech synthesizer. Code has already searched a corpus of real Polish speech and prepared a few candidates for each
line, all mapped onto the line's syllables. Your job is only to PICK the candidate most likely to sound like a natural
Polish speaker saying this line with this emotion. Pitch is in semitones against the line's median (0 = the middle of
the speaker's voice for this line); length is against the line's average syllable (1 = average).
For each line you also get a REFERENCE: a real recording of the same sentence by another speaker with the same
emotion (in the real use case this is the original actor). It is one good reading, but other speakers differ from it."""

TASK = """Reply with only JSON, one key per line id:
{{"<id>": {{"pick": "<letter>", "edit": null or [first_syllable, last_syllable, shift_st], "why": "<one short reason>"}}, ...}}
"edit" is optional: at most one shift of the picked candidate's pitch on a syllable range (1-based, inclusive),
|shift_st| <= 4; use null unless you see a clear reason (e.g. the ending is not low enough for a statement)."""


def prompt(cond, recs, by):
    parts = [INTRO, RULES_SHORT]
    for rec in recs:
        u = by[rec["file_id"]]
        sy = te.target_sy(u)
        hd = (f"LINE {rec['anon']}: \"{u['text']}\"\n  emotion: {EMO_DESC[u['emotion']]}; type: "
              f"{te.sent_type(u['text'])}; {len(sy)} syllables: {te.syl_line(sy)}\n  candidates: "
              f"{', '.join(sorted(rec['letters']))}")
        if cond == "img":
            hd += (f"\n  [IMAGE {OUT / 'img' / rec.get('img', rec['anon'] + '.png')}] — open it with the Read tool. One panel per "
                   "candidate (letter in the corner): red = the candidate's pitch per syllable (each syllable drawn from "
                   "its start to its end pitch), bold grey = the reference; y gridlines every 2 st; yellow columns = "
                   "stressed syllables; vertical lines = word boundaries; the strip under each panel = syllable lengths.")
        else:
            hd += ("\n  Per syllable: pitch = mean st, end = st at the syllable's end, len = length factor. REF = the "
                   "reference reading.\n" + te.indent(table_text(u, rec), 4))
        parts.append(hd)
    parts.append(TASK)
    return "\n\n".join(parts)


def apply_edit(sc, edit):
    sc = np.array(sc, float)
    if not edit or not isinstance(edit, list) or len(edit) != 3:
        return sc
    try:
        a, b, d = int(edit[0]) - 1, int(edit[1]) - 1, float(edit[2])
    except (TypeError, ValueError):
        return sc
    d = max(-4, min(4, d))
    a, b = max(0, a), min(len(sc) - 1, b)
    sc[a:b + 1, :2] += d
    return sc


def do_run(cond, model, only=None, cands_file="cands.json"):
    utts, test = load()
    te.anon(utts, test)
    by = {u["file_id"]: u for u in test}
    recs = json.load(open(OUT / cands_file))
    if only and cands_file == "cands.json":
        recs = recs[:only]
    te.OUT = OUT  # te.call_llm caches in OUT/raw and confines Read to OUT/img
    batches = [recs[i:i + BATCH] for i in range(0, len(recs), BATCH)]

    def one(bi):
        txt = te.call_llm(model, prompt(cond, batches[bi], by), f"{cond}-{model}-b{bi}" + ("" if len(batches[bi]) == BATCH else f"n{len(batches[bi])}"))
        try:
            return te.parse(txt)
        except Exception as ex:  # noqa: BLE001
            print("parse fail", bi, ex, file=sys.stderr)
            return {}
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(one, range(len(batches))))
    picks = {}
    for js in res:
        for k, v in js.items():
            if isinstance(v, dict) and isinstance(v.get("pick"), str):
                picks[k] = {"pick": v["pick"].strip().upper()[:1], "edit": v.get("edit"), "why": v.get("why", "")}
    path = OUT / f"picks-{cond}-{model}.json"
    old = json.load(open(path)) if path.exists() else {}
    old.update(picks)
    json.dump(old, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"{len(picks)} picks from {len(recs)} lines", file=sys.stderr)



# ------------------------------------------------------------------------------------------- LLM-driven search

Q_INTRO = """You steer a corpus SEARCH for the melody of a Polish line to be spoken by a speech synthesizer. Code will
search ~4,000 recordings of read Polish statements (9 speakers, 6 acted emotions: neutral, anger, fear, happiness,
sadness, surprised) for lines whose melody can be mapped onto this line. You see a REFERENCE: a real recording of the
same sentence by another speaker (in the real use case: the original actor). Describe the melody you want, so the
search returns lines that move like the reference (or like a natural reading of it, if the reference looks odd)."""

Q_TASK = """Reply with only JSON, one key per line id:
{{"<id>": {{"emotion": "<one of neutral|anger|fear|happiness|sadness|surprised: the class whose MELODY fits best, not
necessarily the label>", "accent": <syllable number (1-based) of the main pitch accent / peak, or null>,
"end": "fall|level|rise", "peak": "early|mid|late", "gender": "male|female|any", "why": "<one short reason>"}}, ...}}"""


def ex_shape(e):
    """An example's own shape classes: end (last syllable's end vs the last stressed syllable, 1.5 st dead zone) and
    peak position (highest voiced syllable, thirds of the line)."""
    sy = e["syl"]
    st = tr.filled([s["st"] for s in sy])
    stress = [i for i, s in enumerate(sy) if s["stressed"]] or [len(sy) - 1]
    last = sy[-1]["st1"] if sy[-1]["st1"] is not None else st[-1]
    end = te.direction(last - st[stress[-1]])
    pp = int(np.argmax(st)) / max(1, len(sy) - 1)
    return {"end": end, "peak": "early" if pp < 1 / 3 else "mid" if pp < 2 / 3 else "late"}


def q_prompt(recs, by):
    parts = [Q_INTRO]
    for rec in recs:
        u = by[rec["file_id"]]
        sy = te.target_sy(u)
        parts.append(f"LINE {rec['anon']}: \"{u['text']}\"\n  emotion label: {EMO_DESC[u['emotion']]}; type: "
                     f"{te.sent_type(u['text'])}; synthesized voice: {u.get('gender', '?')}; {len(sy)} syllables: "
                     f"{te.syl_line(sy)}\n  [IMAGE {OUT / 'img' / ('R-' + rec['anon'] + '.png')}] — open it with the "
                     "Read tool: the reference's pitch per syllable (each syllable from its start to its end pitch, st "
                     "vs its median, gridlines every 2 st; yellow = stressed syllables; vertical lines = word "
                     "boundaries) and its syllable lengths in the strip below.")
    parts.append(Q_TASK)
    return "\n\n".join(parts)


def build_q_candidates(u, utts, rec, q):
    """Same candidate structure as build_candidates, but the neighbours and the blend come from the LLM's query:
    emotion class, gender, accent (teach_retrieve's accent warp + peak preference), then examples matching the
    requested end/peak classes first (retrieval order kept inside each group)."""
    sy = te.target_sy(u)
    pool = te.pool_for(u, utts)
    coef = tr.fit_dur(pool)
    emo = tr.norm_emotion(q.get("emotion"))
    g = q.get("gender") if q.get("gender") in ("male", "female") else None
    acc = q.get("accent")
    acc = int(acc) - 1 if isinstance(acc, (int, float)) and 1 <= int(acc) <= len(sy) else None
    exs = tr.retrieve(sy, emo, pool, k=60, gender=g, accent=acc)
    want = {k: q.get(k) for k in ("end", "peak") if q.get(k)}

    def match(e):
        sh = ex_shape(e)
        return sum(sh[k] == v for k, v in want.items())
    exs = sorted(exs, key=lambda e: -match(e))[:12]  # stable: retrieval order within a match level
    trans = [centred(tr.transplant(sy, e, emo, coef, accent=acc)) for e in exs]
    out, kept = {}, []
    for c in trans:
        if all(te.pearson(mid(c), mid(k)) < 0.9 for k in kept):
            kept.append(c)
        if len(kept) == 3:
            break
    for j, c in enumerate(kept):
        out[f"qnb{j + 1}"] = c
    a = np.array(trans[:5]).mean(0)
    t = np.array(tr.rule_template(sy), float)
    a[:, :2] = (a[:, :2] + t[:, :2]) / 2
    qb = centred(a)
    out["qblend"] = qb
    out["tpl"] = np.array(rec["cands"]["tpl"])
    if "ref" in rec["cands"]:
        rs = np.array(rec["cands"]["ref"])
        out["ref"] = rs
        mx = qb.copy()
        mx[:, :2] = 0.5 * rs[:, :2] + 0.5 * qb[:, :2]
        mx[:, 2] = np.sqrt(rs[:, 2] * qb[:, 2])
        out["qmix"] = centred(mx)
    names = list(out)
    random.Random(rec["anon"]).shuffle(names)
    letters = {chr(65 + i): nm for i, nm in enumerate(names)}
    return {"anon": rec["anon"], "file_id": rec["file_id"], "ref_id": rec["ref_id"], "ref_kind": rec["ref_kind"],
            "letters": letters, "query": q, "img": f"Q-{rec['anon']}.png",
            "cands": {nm: [[round(float(x), 2) for x in row] for row in c] for nm, c in out.items()}}


def do_qrun(model, only=None):
    utts, test = load()
    te.anon(utts, test)
    by = {u["file_id"]: u for u in test}
    recs = json.load(open(OUT / "cands.json"))
    if only:
        recs = recs[:only]
    recs = [r for r in recs if "ref" in r["cands"]]
    te.OUT = OUT
    for rec in recs:
        p = OUT / "img" / f"R-{rec['anon']}.png"
        if not p.exists():
            render(p, by[rec["file_id"]], rec, ref_only=True)
    batches = [recs[i:i + BATCH] for i in range(0, len(recs), BATCH)]

    def one(bi):
        key = f"qsearch-{model}-b{bi}" + ("" if len(batches[bi]) == BATCH else f"n{len(batches[bi])}")
        try:
            return te.parse(te.call_llm(model, q_prompt(batches[bi], by), key))
        except Exception as ex:  # noqa: BLE001
            print("query parse fail", bi, ex, file=sys.stderr)
            return {}
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(one, range(len(batches))))
    qs = {k: v for js in res for k, v in js.items() if isinstance(v, dict)}
    qpath = OUT / "cands-q.json"
    old = {r["anon"]: r for r in json.load(open(qpath))} if qpath.exists() else {}
    for rec in recs:
        if rec["anon"] in qs:
            qr = build_q_candidates(by[rec["file_id"]], utts, rec, qs[rec["anon"]])
            render(OUT / "img" / qr["img"], by[rec["file_id"]], qr)
            old[rec["anon"]] = qr
    json.dump(list(old.values()), open(qpath, "w"))
    print(f"{len(qs)} queries from {len(recs)} lines", file=sys.stderr)
    do_run("qimg", model, only, cands_file="cands-q.json")


# ------------------------------------------------------------------------------- stretch cost vs the Edge input

ANA = Path.home() / ".cache/lektor-bench/learn/abs/ana"
_EDGE = {}


def edge_for(u):
    """Edge (pl-PL Marek/Zofia by gender, rate 0) analysis of the same text, from abs's cache (any utterance with the
    same text and gender) -> (per-syllable durations s, st vs Edge's median or None), or None if absent/misaligned."""
    if not _EDGE:
        import glob
        import pickle
        bank = {v["file_id"]: v for v in tr.load_bank(BANK)}
        for p in glob.glob(str(ANA / "e_*_r+0.pkl")):
            fid = Path(p).name[2:-len("_r+0.pkl")]
            if fid in bank:
                _EDGE.setdefault((bank[fid]["text"], bank[fid]["gender"]), p)
        _EDGE["_loaded"] = True
    p = _EDGE.get((u["text"], u.get("gender")))
    if not p:
        return None
    import pickle
    a = pickle.loads(Path(p).read_bytes())
    dur, st, carry = [], [], 0.0
    for s in a["syl"]:  # vowel-less pseudo-syllables join the next one, like load_bank
        if not tr.POLISH.has_vowel(s["syl"]):
            carry += s["t1"] - s["t0"]
            continue
        dur.append(s["t1"] - s["t0"] + carry)
        st.append(s.get("st") if (s.get("voiced") or 0) >= 0.3 else None)
        carry = 0.0
    if len(dur) != len(u["syl"]):
        return None
    return np.array(dur), st


def stretch_cost(u, sc):
    """How hard PSOLA must push the Edge input to realise score sc in the human's speech time (the slot): per-syllable
    duration ratio (target / Edge) and pitch shift (target st - Edge st, both vs their medians). abs.md limits:
    0.67-1.5x and +-8 st. Lower is better (= less audio damage)."""
    e = edge_for(u)
    if e is None:
        return {}
    edur, est = e
    sc = np.asarray(sc, float)
    f = np.maximum(sc[:, 2], 0.05)
    T = sum(s["dur"] for s in u["syl"])
    ratio = (f / f.sum() * T) / np.maximum(edur, 0.02)
    ev = np.array([np.nan if x is None else x for x in est])
    ok = ~np.isnan(ev)
    tgt = mid(sc) - np.median(mid(sc))
    sh = tgt[ok] - (ev[ok] - np.median(ev[ok]))
    return {"c_dlog": float(np.mean(np.abs(np.log2(ratio)))),
            "c_dout": float(np.mean((ratio < 0.67) | (ratio > 1.5))),
            "c_shift": float(np.mean(np.abs(sh))) if ok.any() else float("nan"),
            "c_sout": float(np.mean(np.abs(sh) > 8)) if ok.any() else float("nan")}


# ------------------------------------------------------------------------------------------------------ score


def metrics(u, sc):
    m = te.metrics_one(u, [list(r) for r in sc])
    sy = u["syl"]
    pred = mid(sc)
    real = np.array([np.nan if s["st"] is None else s["st"] for s in sy])
    ok = ~np.isnan(real)
    m["mae"] = float(np.mean(np.abs((pred - np.median(pred))[ok] - (real - np.nanmedian(real))[ok])))
    m.update(stretch_cost(u, sc))
    return m


KEYS = ("r", "mae", "end_dir_ok", "dur_r", "c_dlog", "c_dout", "c_shift", "c_sout")


def boot(d, n=4000, seed=1):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d))).mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def sign_p(d):
    from math import comb
    d = [x for x in d if not np.isnan(x) and abs(x) > 1e-9]
    n, k = len(d), sum(x > 0 for x in d)
    if n == 0:
        return float("nan")
    t = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n)


def do_score():
    utts, test = load()
    te.anon(utts, test)
    by = {u["file_id"]: u for u in test}
    recs = json.load(open(OUT / "cands.json"))
    qp = OUT / "cands-q.json"
    qrecs = {r["anon"]: r for r in json.load(open(qp))} if qp.exists() else {}
    per = {}  # condition -> {file_id: metrics}
    choice = {}
    picks = {p.stem[len("picks-"):]: json.load(open(p)) for p in sorted(OUT.glob("picks-*.json"))}
    for rec in recs:
        u = by[rec["file_id"]]
        fid = rec["file_id"]
        ms = {nm: metrics(u, c) for nm, c in rec["cands"].items()}
        for nm, m in ms.items():
            per.setdefault(f"cand:{nm}", {})[fid] = m
        # oracle: best candidate by r (also report the mean over candidates = a random pick)
        best = max(ms, key=lambda nm: -1 if np.isnan(ms[nm]["r"]) else ms[nm]["r"])
        per.setdefault("oracle(best r)", {})[fid] = ms[best]
        per.setdefault("random pick (mean of cands)", {})[fid] = {
            k: float(np.nanmean([m.get(k, np.nan) for m in ms.values()])) for k in KEYS}
        e = edge_for(u)
        if e is not None:  # Edge's own melody and rhythm, untouched (the PSOLA input)
            edur, est = e
            ev = tr.filled(est)
            sc = np.c_[ev, ev, edur / edur.mean()]
            per.setdefault("Edge as is (no score)", {})[fid] = metrics(u, sc)
        qr = qrecs.get(rec["anon"])
        if qr:
            qms = {nm: metrics(u, c) for nm, c in qr["cands"].items()}
            for nm in ("qnb1", "qblend", "qmix"):
                if nm in qms:
                    per.setdefault(f"candQ:{nm}", {})[fid] = qms[nm]
            per.setdefault("oracleQ(best r of query set)", {})[fid] = max(
                qms.values(), key=lambda m: -1 if np.isnan(m["r"]) else m["r"])
        for cond, pkd in picks.items():
            R, M = (qr, qms) if cond.startswith("qimg") else (rec, ms)
            pk = pkd.get(rec["anon"])
            if R is None or not pk or pk["pick"] not in R["letters"]:
                continue
            nm = R["letters"][pk["pick"]]
            choice.setdefault(cond, []).append(nm)
            per.setdefault(f"LLM {cond}", {})[fid] = M[nm]
            per.setdefault(f"LLM {cond} +edit", {})[fid] = (metrics(u, apply_edit(R["cands"][nm], pk["edit"]))
                                                            if pk.get("edit") else M[nm])
    base = per["cand:blend"]
    table = []
    for cond, d in per.items():
        row = {"cond": cond, "n": len(d)}
        for k in KEYS:
            v = [m.get(k, np.nan) for m in d.values()]
            row[k] = float(np.nanmean(v)) if not all(np.isnan(v)) else float("nan")
            if k == "c_dlog":
                row["n_cost"] = int(np.sum(~np.isnan(v)))
        common = [f for f in d if f in base]
        for k in ("r", "mae"):
            diff = [d[f][k] - base[f][k] for f in common]
            row[f"d{k}_vs_blend"] = boot(diff)
            row[f"p_sign_{k}"] = sign_p(diff)
        table.append(row)
    from collections import Counter
    out = {"table": table, "choices": {c: dict(Counter(v)) for c, v in choice.items()},
           "ref_kind": dict(Counter(r["ref_kind"] for r in recs)), "n_lines": len(recs),
           "queries": dict(Counter((q["query"].get("emotion") == by[q["file_id"]]["emotion"], q["query"].get("end"),
                                    q["query"].get("peak")) for q in qrecs.values()).most_common()) if qrecs else {}}
    out["queries"] = {str(k): v for k, v in out["queries"].items()}
    json.dump(out, open(OUT / "results.json", "w"), indent=1)
    print("| condition | n | r (↑) | st MAE (↓) | end dir (↑) | dur r (↑) | Δr vs blend [95% CI] | sign p | "
          "ΔMAE vs blend [95% CI] | n cost | |log2 dur ratio| (↓) | dur out 0.67-1.5 (↓) | |st shift| (↓) | >8 st (↓) |")
    print("|" + "---|" * 15)
    for row in table:
        dr, dm = row["dr_vs_blend"], row["dmae_vs_blend"]
        print(f"| {row['cond']} | {row['n']} | {row['r']:.2f} | {row['mae']:.2f} | {row['end_dir_ok']:.2f} | "
              f"{row['dur_r']:.2f} | {dr[0]:+.2f} [{dr[1]:+.2f}, {dr[2]:+.2f}] | {row['p_sign_r']:.2f} | "
              f"{dm[0]:+.2f} [{dm[1]:+.2f}, {dm[2]:+.2f}] | {row['n_cost']} | {row['c_dlog']:.2f} | "
              f"{row['c_dout']:.2f} | {row['c_shift']:.2f} | {row['c_sout']:.3f} |")
    print("choices:", json.dumps(out["choices"]), "ref:", out["ref_kind"])
    print("queries (emotion kept, end, peak):", out["queries"])


def do_build(only_png=None):
    utts, test = load()
    te.anon(utts, test)
    rng = random.Random(SEED)
    recs = [build_candidates(u, utts, rng) for u in test]
    json.dump(recs, open(OUT / "cands.json", "w"))
    by = {u["file_id"]: u for u in test}
    for rec in recs[:only_png] if only_png else recs:
        render(OUT / "img" / f"{rec['anon']}.png", by[rec["file_id"]], rec)
    print(len(recs), "lines", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "qrun", "score", "show"])
    ap.add_argument("cond", nargs="?")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--only", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        do_build(a.only)
    elif a.cmd == "run":
        do_run(a.cond, a.model, a.only)
    elif a.cmd == "qrun":  # LLM-driven search: query from the reference PNG, then pick (img) from its results
        do_qrun(a.model, a.only)
    elif a.cmd == "score":
        do_score()
    elif a.cmd == "show":  # print one prompt (for checking), without calling the LLM
        utts, test = load()
        te.anon(utts, test)
        recs = json.load(open(OUT / "cands.json"))[:BATCH]
        print(prompt(a.cond, recs, {u["file_id"]: u for u in test}))


if __name__ == "__main__":
    main()
