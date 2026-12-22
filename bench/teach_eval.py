"""How to show corpus melody to the LLM agent: held-out prediction on a corpus bank (agent "teach", 2026-12-22).

  teach_eval.py split                  picks the test set (focus clips + balanced extra), writes OUT/split.json
  teach_eval.py run COND [--model M]   runs one condition (LLM calls cached in OUT/raw/), writes OUT/pred-COND-M.json
  teach_eval.py feedback COND --model M   one revision round on COND's predictions (contour vs nearest corpus)
  teach_eval.py score                  metrics for every OUT/pred-*.json -> OUT/results.json + a table
  teach_eval.py codedur COND --model M    COND's pitch with the code's length factors
Env: TEACH_BANK = bank.jsonl path(s), colon-separated (the 22:xx run: learn/bank/focus24/bank.jsonl + OUT/bank-snap.jsonl);
TEACH_OUT = output dir (default ~/.cache/lektor-bench/learn/teach; LLM answers are cached there per condition/batch).

The LLM gets only what the film would give: the line's text, its emotion in words, the sentence type and the syllable
list (stress marked). It returns per syllable [start st, end st, length factor] (the dirg score format; st against
the line median, factor 1 = the line's mean syllable). Compared with the recording: per-syllable st (st = the mean of
start and end; both sides centred on their median), r and RMSE; end movement = last syllable's end st minus the last
stressed syllable's st (MAE, and direction fall/level/rise with a 1.5 st dead zone); r of log length factors.

Leakage: for each test utterance the example pool excludes its sentence (in every emotion) and its speaker.

Conditions: bare, rules, fewnum, fewviz, pick (retrieval + transplant, the LLM picks one of k and may nudge <= 2
values); fewrules / vizrules (rules + examples); draft (the code's blend as a draft + 3 tables + rules, LLM edits
pitch); image conditions (PNG via matplotlib, opened by the claude CLI's Read tool; run with a python that has
matplotlib, e.g. ~/.cache/lektor-bench/learn/teach/venv): imgF rules + 3 example melody PNGs, imgG the code's draft
drawn on top of the 3 examples + its numbers (edit pitch only), imgH imgF + the tables, imgS the examples as
spectrograms (0-5 kHz) with the pitch line; no-LLM baselines: flat, ruletpl, nn (nearest transplanted), knn (mean of 5 transplants), knn3, blend (knn +
rule template, teach_retrieve's default), durlet (letters only), ceil (same sentence by another speaker: leaky).
Corpus-derived data (bank, predictions) stays in OUT (~/.cache), never in the repo.
"""
import argparse
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import teach_retrieve as tr  # noqa: E402

import os
OUT = Path(os.environ.get("TEACH_OUT", Path.home() / ".cache/lektor-bench/learn/teach"))
FOCUS = Path.home() / ".cache/lektor-bench/learn/focus.json"
SCRATCH = Path("/tmp/claude-1000/s/326970816835/scratchpad/teach")
EMO_DESC = {"neutral": "neutral, matter-of-fact (calm statement)",
            "anger": "angry (the speaker is furious, scolding)",
            "fear": "afraid (the speaker is scared, anxious)",
            "happiness": "happy (the speaker is cheerful, delighted)",
            "sadness": "sad (the speaker is sad, dejected)",
            "surprised": "surprised (the speaker is astonished)"}
BATCH = 6
K_EX = 4

# --------------------------------------------------------------------------------------------------------- data


def bank_paths():
    import os
    ps = [Path(x) for x in os.environ.get("TEACH_BANK", "").split(":") if x] or \
        [Path.home() / ".cache/lektor-bench/corpora/nEMO/bank.jsonl"]
    return [p for p in ps if p.exists()]


def load_all():
    utts, seen = [], set()
    for p in bank_paths():
        for u in tr.load_bank(p):
            if u["file_id"] not in seen:
                seen.add(u["file_id"])
                utts.append(u)
    return utts


def pool_for(u, utts):
    return [v for v in utts if v["text"] != u["text"] and v["speaker_id"] != u["speaker_id"]]


def sent_type(text):
    t = text.strip()
    if t.endswith("?"):
        return "question"
    if t.endswith("!"):
        return "exclamation"
    return "statement" + (" with a comma clause" if "," in t else "")


def target_sy(u):
    """What the LLM may see about the test utterance's syllables (no measurements)."""
    return [{k: s[k] for k in ("syl", "wi", "from_end", "stressed", "letters", "clause_end")} for s in u["syl"]]


# ------------------------------------------------------------------------------------------------------ formats


def syl_line(sy):
    return " ".join(f"{i + 1}:" + (s["syl"].upper() if s["stressed"] else s["syl"]) for i, s in enumerate(sy))


def table(u, with_header=True):
    rows = [f"{s['syl'].upper() if s['stressed'] else s['syl']:>6} "
            f"{fmt(s['st0'])} {fmt(s['st1'])} {s['rel']:.2f}" for s in u["syl"]]
    head = "   syl start   end len" if with_header else ""
    return (head + "\n" if head else "") + "\n".join(rows)


def fmt(v):
    return "   -- " if v is None else f"{v:+5.1f} "


def sketch(sy_text, stressed, st0, st1, rel, lo=-8, hi=8, step=2):
    """ASCII contour: one row per 2 st, each syllable a run of chars (length ~ duration), its start half at st0 and
    end half at st1; stressed syllables written in capitals below."""
    cols = []
    for s, a, b, r in zip(sy_text, st0, st1, rel):
        w = max(2, int(round(r * 4)))
        cols.append((w, a, b, s, ))
    def row(v):
        return None if v is None else int(min(hi, max(lo, step * round(v / step))))
    rows = []
    for lev in range(hi, lo - 1, -step):
        line = f"{lev:+3d} |"
        for w, a, b, s in cols:
            line += "".join("#" if row(a if k < w / 2 else b) == lev else " " for k in range(w)) + " "
        rows.append(line.rstrip())
    lab = "    |"
    for (w, a, b, s), st in zip(cols, stressed):
        t = s.upper() if st else s
        lab += (t[:w]).ljust(w) + " "
    rows.append(lab.rstrip())
    return "\n".join(rows)


def sketch_u(u):
    sy = u["syl"]
    return sketch([s["syl"] for s in sy], [s["stressed"] for s in sy], [s["st0"] for s in sy],
                  [s["st1"] for s in sy], [s["rel"] for s in sy])


def sketch_score(sy, score):
    return sketch([s["syl"] for s in sy], [s["stressed"] for s in sy], [p[0] for p in score], [p[1] for p in score],
                  [p[2] for p in score])


def _panel(ax, title, labels, stressed, t0, t1, st0, st1, db=None):
    """One melody sketch in the listening page's style: pitch line over time (each syllable from its start st at 20%
    to its end st at 80% of its span, joined across syllables), darker where louder, the line median as a grey line,
    the syllables under their nuclei (stressed in capitals, bold), st scale on the y axis."""
    import matplotlib.colors as mc
    ax.axhline(0, color="0.6", lw=1, zorder=0)
    pts = []
    for a, b, p, q in zip(t0, t1, st0, st1):
        if p is None or q is None:
            pts.append(None)
            continue
        pts.append([(a + 0.2 * (b - a), p), (a + 0.8 * (b - a), q)])
    dbs = [d for d in (db or []) if d is not None]
    lo, hi = (min(dbs), max(dbs)) if dbs else (0, 1)
    prev = None
    for k, seg in enumerate(pts):
        if seg is None:
            prev = None
            continue
        lvl = 0.0 if not dbs or db[k] is None else (db[k] - lo) / max(1e-6, hi - lo)
        col = mc.to_hex((0.75 - 0.7 * lvl, 0.75 - 0.7 * lvl, 0.95 - 0.35 * lvl)) if dbs else "#1f3b99"
        xs, ys = zip(*seg)
        ax.plot(xs, ys, color=col, lw=3.2, solid_capstyle="round")
        if prev is not None:
            ax.plot([prev[0], xs[0]], [prev[1], ys[0]], color="0.55", lw=1, ls=":")
        prev = (xs[-1], ys[-1])
    for lab, st, a, b in zip(labels, stressed, t0, t1):
        ax.text((a + b) / 2, -10.6, lab.upper() if st else lab, ha="center", va="top", fontsize=9,
                fontweight="bold" if st else "normal")
        ax.axvline(a, color="0.92", lw=0.6, zorder=0)
    ax.set_ylim(-10, 10)
    ax.set_yticks(range(-8, 9, 4))
    ax.set_ylabel("st vs median", fontsize=8)
    ax.set_xlim(t0[0] - 0.03, t1[-1] + 0.03)
    ax.set_xticks([])
    ax.set_title(title, fontsize=9, loc="left")


WAV_DIR = Path.home() / ".cache/lektor-bench/corpora/nEMO/wav"


def _spec_panel(ax, title, labels, stressed, t0, t1, st0, st1, db=None, wav=None):
    """Spectrogram 0-5 kHz of the recording (grey scale) with the pitch line (st, right axis) and syllable labels."""
    import wave
    with wave.open(str(wav)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
    n, hop = 512, 120
    win = np.hanning(n)
    fr = np.array([np.abs(np.fft.rfft(win * x[i:i + n])) for i in range(0, len(x) - n, hop)]).T
    f = np.fft.rfftfreq(n, 1 / sr)
    S = 20 * np.log10(fr[f <= 5000] + 1e-3)
    S = np.clip(S, S.max() - 70, None)
    ax.imshow(S, origin="lower", aspect="auto", cmap="Greys", extent=[0, len(x) / sr, 0, 5000])
    ax.set_ylabel("Hz", fontsize=8)
    ax.set_yticks([0, 2500, 5000])
    ax.set_xlim(t0[0] - 0.03, t1[-1] + 0.03)
    ax.set_xticks([])
    ax.set_title(title, fontsize=9, loc="left")
    a2 = ax.twinx()
    prev = None
    for a, b, p, q in zip(t0, t1, st0, st1):
        if p is None or q is None:
            prev = None
            continue
        xs, ys = (a + 0.2 * (b - a), a + 0.8 * (b - a)), (p, q)
        a2.plot(xs, ys, color="#d62020", lw=3)
        if prev is not None:
            a2.plot([prev[0], xs[0]], [prev[1], ys[0]], color="#d62020", lw=1, ls=":")
        prev = (xs[-1], ys[-1])
    a2.axhline(0, color="#d62020", lw=0.6, alpha=0.5)
    a2.set_ylim(-10, 10)
    a2.set_yticks(range(-8, 9, 4))
    a2.set_ylabel("pitch st vs median (red)", fontsize=8)
    for lab, st, a, b in zip(labels, stressed, t0, t1):
        ax.text((a + b) / 2, -150, lab.upper() if st else lab, ha="center", va="top", fontsize=9,
                fontweight="bold" if st else "normal")
        ax.axvline(a, color="#3070ff", lw=0.6, alpha=0.6)


def render_png(path, panels):
    """panels: [(title, labels, stressed, t0, t1, st0, st1, db)] stacked vertically into one PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(panels), 1, figsize=(7.5, 1.9 * len(panels)), squeeze=False)
    for ax, pn in zip(axs[:, 0], panels):
        if len(pn) > 8:
            _spec_panel(ax, *pn)
        else:
            _panel(ax, *pn)
    fig.tight_layout(h_pad=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def panel_u(e, title):
    sy = e["syl"]
    return (title, [s["syl"] for s in sy], [s["stressed"] for s in sy], [s["t0"] for s in sy], [s["t1"] for s in sy],
            [s["st0"] for s in sy], [s["st1"] for s in sy], [s.get("db") for s in sy])


def panel_score(sy, score, title, syl_s=0.15):
    t, t0, t1 = 0.0, [], []
    for p in score:
        t0.append(t)
        t += p[2] * syl_s
        t1.append(t)
    return (title, [s["syl"] for s in sy], [s["stressed"] for s in sy], t0, t1, [p[0] for p in score],
            [p[1] for p in score], None)


def ex_header(e):
    return f'"{e["text"]}" ({e["emotion"]}, {e.get("gender", "?")}, {len(e["syl"])} syllables)'


# ------------------------------------------------------------------------------------------------------ prompts

INTRO = """You write the MELODY SCORE for Polish lines to be spoken by a speech synthesizer. For every syllable of each
line give [start pitch, end pitch, length factor]: pitch in semitones against the line's median pitch (0 = the
speaker's middle for this line), length factor against the line's average syllable (1 = average, 1.5 = drawn out,
0.6 = short). Syllables are listed in order; CAPITALS mark the stressed syllable of each word."""

RULES = """Polish intonation (from published phonetics and measured Polish emotional speech):
- Stress is on the penultimate syllable; Polish stress is mainly a pitch event (the stressed syllable is higher, or
  starts a fall), unstressed syllables after it step down.
- Statement: the tune falls on the last stressed syllable and ends below the preceding syllables (a gentle fall of
  ~2-5 st from the last stressed syllable to the end); the final syllable is often lengthened and low, sometimes
  creaky. A clause before a comma ends level or with a slight rise (continuation).
- The PEAK of the line is usually early, on the first or second word, then the line declines gradually (each later
  accent a little lower); the line ends 2-5 st below its median. Surprise (and some fear) is the exception: a high
  peak on the penultimate (stressed) syllable of the last word, then a steep drop (5-10 st) into the last syllable.
- Range: syllable levels typically span 4-12 st in a line (max - min); wider for anger, happiness, surprise, narrower
  and lower-ending for sadness.
- Length: syllables vary a lot (within-line spread ~30%); syllables with more letters are longer; the last syllable
  of the line is the longest (median x1.6 of a typical syllable); stressed syllables slightly longer; short function
  words (i, w, z, na, się) are short (x0.6-0.8). Sadness is slowest; anger, fear, surprise fastest."""

TASK_TAIL = """Reply with only JSON, one key per line id, one row per syllable in order, starting with the syllable
itself: {{"<id>": [["syl", s, e, f], ...], ...}}; exactly as many rows as the line has syllables."""


def item_block(u):
    sy = target_sy(u)
    return (f"LINE {u['file_id_anon']}: \"{u['text']}\"\n  emotion: {EMO_DESC[u['emotion']]}; type: "
            f"{sent_type(u['text'])}; {len(sy)} syllables: {syl_line(sy)}")


def examples_for(u, utts, k=K_EX):
    pool = pool_for(u, utts)
    return tr.retrieve(target_sy(u), u["emotion"], pool, k, u.get("gender"))


def prompt(cond, batch, utts):
    parts = [INTRO]
    if cond in ("rules", "fewrules", "vizrules", "draft", "imgF", "imgG", "imgH", "imgS"):
        parts.append(RULES)
    if cond == "imgS":
        parts.append("Images: open every image named [IMAGE path] with your Read tool before answering. Each shows "
                     "real recordings of OTHER Polish sentences by real speakers in the same emotion and of similar "
                     "length, as a spectrogram (0-5 kHz, darker = more energy; formants and voicing visible) with "
                     "the pitch line in red (semitones against the line median, right axis), each syllable under "
                     "its stretch (stressed ones in capitals; blue lines = syllable starts), its width = how long "
                     "the syllable lasted. Use them as the model of how such a line moves; map them onto the line's "
                     "own syllables, aligning the ends (the last stress and the final syllable).")
    if cond in ("imgF", "imgG", "imgH"):
        parts.append("Images: open every image named [IMAGE path] with your Read tool before answering. Each shows "
                     "real recordings of OTHER Polish sentences by real speakers in the same emotion and of similar "
                     "length: pitch (semitones against the line median, grey line = 0) over time, darker = louder, "
                     "each syllable under its stretch of the line (stressed ones in capitals), and its width is how "
                     "long the syllable lasted. Use them as the model of how such a line moves; map them onto the "
                     "line's own syllables, aligning the ends (the last stress and the final syllable).")
    if cond in ("fewnum", "fewviz", "fewrules", "vizrules"):
        parts.append("For each line you get recordings of OTHER Polish sentences spoken by real speakers in the same "
                     "emotion and of similar length, measured the same way. Real Polish speech: use them as the "
                     "model of how such a line moves (levels, range, where it falls, which syllables are long); map "
                     "them onto the line's own syllables, aligning the ends (the last stress and the final syllable).")
    for u in batch:
        b = item_block(u)
        if cond in ("fewnum", "fewrules"):
            exs = examples_for(u, utts)
            b += "\n  examples (syllable, start st, end st, length factor):\n" + "\n".join(
                "  " + ex_header(e) + "\n" + indent(table(e), 4) for e in exs)
        elif cond in ("fewviz", "vizrules"):
            exs = examples_for(u, utts)
            b += "\n  examples (pitch sketch: rows = semitones, each syllable a run of # as long as it lasts):\n" + \
                "\n".join("  " + ex_header(e) + "\n" + indent(sketch_u(e), 4) for e in exs)
        elif cond == "imgS":
            exs = examples_for(u, utts)[:3]
            panels = [panel_u(e, f"example {j + 1}: " + ex_header(e)) + (WAV_DIR / f"{e['file_id']}.wav",)
                      for j, e in enumerate(exs)]
            png = OUT / "img" / f"{cond}-{u['file_id_anon']}.png"
            render_png(png, panels)
            b += f"\n  [IMAGE {png}]"
        elif cond in ("imgF", "imgG", "imgH"):
            exs = examples_for(u, utts)[:3]
            panels = []
            if cond == "imgG":
                pool = pool_for(u, utts)
                sy = target_sy(u)
                d = tr.predict(sy, u["emotion"], pool, tr.fit_dur(pool), k=5, gender=u.get("gender"), mode="blend")
                exs = [e for e in pool if e["file_id"] in d["examples"]][:3]
                panels.append(panel_score(sy, d["score"], f"DRAFT for line {u['file_id_anon']} (from code)"))
                b += "\n  DRAFT score from code (top panel of the image; usually right in shape):\n" + "\n".join(
                    f"    {i + 1}:{x['syl']} {json.dumps(p_[:2])} len {p_[2]}" for i, (x, p_) in enumerate(zip(sy, d["score"])))
            panels += [panel_u(e, f"example {j + 1}: " + ex_header(e)) for j, e in enumerate(exs)]
            png = OUT / "img" / f"{cond}-{u['file_id_anon']}.png"
            render_png(png, panels)
            b += f"\n  [IMAGE {png}]"
            if cond == "imgH":
                b += "\n  the same examples as tables (syllable, start st, end st, length factor):\n" + "\n".join(
                    "  " + ex_header(e) + "\n" + indent(table(e), 4) for e in exs)
        elif cond == "draft":
            pool = pool_for(u, utts)
            sy = target_sy(u)
            d = tr.predict(sy, u["emotion"], pool, tr.fit_dur(pool), k=5, gender=u.get("gender"), mode="blend")
            exs = [e for e in pool if e["file_id"] in d["examples"]][:3]
            b += ("\n  DRAFT score from code (corpus examples mapped onto this line + rules; usually right in shape):\n"
                  + "\n".join(f"    {i + 1}:{x['syl']} {json.dumps(p_)}" for i, (x, p_) in enumerate(zip(sy, d["score"])))
                  + "\n  examples used (syllable, start st, end st, length factor):\n"
                  + "\n".join("  " + ex_header(e) + "\n" + indent(table(e), 4) for e in exs))
        elif cond == "pick":
            exs = examples_for(u, utts)
            pool = pool_for(u, utts)
            coef = tr.fit_dur(pool)
            sy = target_sy(u)
            b += "\n  candidate scores (real recordings of other sentences, mapped onto THIS line's syllables):"
            for j, e in enumerate(exs):
                sc = tr.transplant(sy, e, u["emotion"], coef)
                b += f"\n  [{j}] from {ex_header(e)}\n" + indent(sketch_score(sy, sc), 4) + "\n    " + json.dumps(sc)
        parts.append(b)
    if cond in ("draft", "imgG"):
        parts.append("Keep the draft unless the line's words or emotion call for a change (e.g. which word carries the "
                     "main accent, how deep the end falls, how wide the range is for this emotion); change pitch only, "
                     "keep the length factors.")
    if cond == "pick":
        parts.append("""For each line pick the candidate that best fits the line's words and emotion (natural Polish), and
copy it; you may change at most 2 numbers (e.g. lift a word that deserves emphasis). Reply with only JSON:
{"<id>": {"pick": j, "score": [["syl", s, e, f], ...]}, ...} (one row per syllable, starting with the syllable)""")
    else:
        parts.append(TASK_TAIL.replace("{{", "{").replace("}}", "}"))
    return "\n\n".join(parts)


def indent(s, n):
    return "\n".join(" " * n + x for x in s.split("\n"))


# ------------------------------------------------------------------------------------------------------ LLM


def call_llm(model, text, key):
    raw = OUT / "raw" / f"{key}.txt"
    if raw.exists():
        return raw.read_text()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if "[IMAGE " in text:  # image conditions: the CLI opens PNGs with its Read tool, confined to the image dir
        tools = ["--tools", "Read", "--allowedTools", "Read", "--add-dir", str(OUT / "img")]
    else:
        tools = ["--tools", ""]
    r = subprocess.run(["nice", "-n", "19", "timeout", "900", "claude", "-p", "--model", model, *tools,
                        "--no-session-persistence"], input=text, capture_output=True, text=True, cwd=SCRATCH)
    if r.returncode != 0:
        raise RuntimeError(f"{key}: rc {r.returncode} {r.stderr[-300:]}")
    raw.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "raw" / f"{key}.prompt.txt").write_text(text)
    raw.write_text(r.stdout)
    return r.stdout


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m[0]) if m else {}


def fit_rows(v, sy):
    """LLM rows -> exactly one [s, e, f] per target syllable. Exact length: as is. Otherwise, when the rows carry
    their syllable text, align them to the target's syllables (difflib on the texts; the LLM often splits or joins a
    syllable differently) and interpolate the unmatched ones; None when under 70% match."""
    r3 = rows3(v)
    if r3 is None:
        return None, False
    if len(r3) == len(sy):
        return r3, False
    import difflib
    txt = [str(t[0]).lower().strip() if isinstance(t, list) and t and isinstance(t[0], str) else "?" for t in v]
    tgt = [x["syl"].lower() for x in sy]
    sm = difflib.SequenceMatcher(a=tgt, b=txt, autojunk=False)
    got = {}
    for blk in sm.get_matching_blocks():
        for q in range(blk.size):
            got[blk.a + q] = r3[blk.b + q]
    if len(got) < 0.7 * len(sy):
        return None, False
    idx = sorted(got)
    out = []
    for i in range(len(sy)):
        out.append([float(np.interp(i, idx, [got[j][c] for j in idx])) for c in range(3)])
    return out, True


def rows3(v):
    """[[syl?, s, e, f], ...] -> [[s, e, f], ...] (None when malformed)."""
    if not isinstance(v, list):
        return None
    out = []
    for t in v:
        if not isinstance(t, list):
            return None
        t = [x for x in t if not isinstance(x, str)]
        if len(t) != 3:
            return None
        try:
            out.append([float(x) for x in t])
        except (TypeError, ValueError):
            return None
    return out


def anon(utts, test):
    for j, u in enumerate(test):
        u["file_id_anon"] = f"L{j:02d}"


# ------------------------------------------------------------------------------------------------------ split


def do_split(utts, n_per_emo=10, seed=7):
    by_id = {u["file_id"]: u for u in utts}
    focus = [i for i in json.load(open(FOCUS)) if i in by_id]
    test = list(focus)
    rng = random.Random(seed)
    for emo in tr.EMOTIONS:
        have = [i for i in test if by_id[i]["emotion"] == emo]
        cand = [u for u in utts if u["emotion"] == emo and u["file_id"] not in test]
        # spread over speakers and sentence lengths (short/medium/long by syllable count)
        rng.shuffle(cand)
        cand.sort(key=lambda u: Counter(by_id[i]["speaker_id"] for i in test)[u["speaker_id"]])
        lens = Counter(min(2, len(by_id[i]["syl"]) // 10) for i in have)
        for u in cand:
            if len(have) >= n_per_emo:
                break
            b = min(2, len(u["syl"]) // 10)
            if lens[b] > len(have) / 3 + 1 or any(by_id[i]["text"] == u["text"] for i in test):
                continue
            have.append(u["file_id"])
            test.append(u["file_id"])
            lens[b] += 1
    json.dump({"test": test, "focus": focus, "n_bank": len(utts)}, open(OUT / "split.json", "w"), indent=1)
    print(len(test), "test utterances;", Counter(by_id[i]["emotion"] for i in test), file=sys.stderr)


def get_test(utts):
    by_id = {u["file_id"]: u for u in utts}
    ids = json.load(open(OUT / "split.json"))["test"]
    test = [by_id[i] for i in ids if i in by_id]
    anon(utts, test)
    return test


# ------------------------------------------------------------------------------------------------------ run


def baseline(cond, u, utts):
    sy = target_sy(u)
    n = len(sy)
    pool = pool_for(u, utts)
    if cond in ("nn", "knn", "knn3"):
        coef = tr.fit_dur(pool)
        k = {"nn": 1, "knn": 5, "knn3": 3}[cond]
        return tr.predict(sy, u["emotion"], pool, coef, k=k, gender=u.get("gender"),
                          mode="nn" if k == 1 else "mean")["score"]
    if cond == "blend":
        return tr.predict(sy, u["emotion"], pool, tr.fit_dur(pool), k=5, gender=u.get("gender"), mode="blend")["score"]
    if cond == "ceil":
        # leaky ceiling: the SAME sentence, same emotion, another speaker, transplanted (shows what the transplant
        # loses on its own, apart from choosing the example)
        same = [v for v in utts if v["text"] == u["text"] and v["emotion"] == u["emotion"]
                and v["speaker_id"] != u["speaker_id"] and len(v["syl"]) == n]
        if not same:
            return None
        coef = tr.fit_dur(pool)
        return tr.predict(sy, u["emotion"], same, coef, k=len(same), mode="mean")["score"]
    if cond == "flat":
        return [[0.0, 0.0, 1.0]] * n
    if cond == "durlet":
        f = np.array([max(1, s["letters"]) for s in sy], float)
        f /= f.mean()
        return [[0.0, 0.0, float(x)] for x in f]
    if cond == "ruletpl":
        return tr.rule_template(sy)
    raise ValueError(cond)


BASELINES = ("blend", "ceil", "flat", "ruletpl", "nn", "knn", "knn3", "durlet")


def do_run(cond, model, utts, reps=1):
    test = get_test(utts)
    out = {}
    if cond in BASELINES:
        for u in test:
            out[u["file_id"]] = baseline(cond, u, utts)
        json.dump(out, open(OUT / f"pred-{cond}-none.json", "w"))
        return
    batches = [test[i:i + BATCH] for i in range(0, len(test), BATCH)]
    n_rep = [0]

    def one(bi):
        b = batches[bi]
        txt = call_llm(model, prompt(cond, b, utts), f"{cond}-{model}-b{bi}")
        try:
            js = parse(txt)
        except json.JSONDecodeError:
            js = {}
        res = {}
        for u in b:
            v = js.get(u["file_id_anon"])
            if isinstance(v, dict):
                v = v.get("score")
            v, rep = fit_rows(v, u["syl"])
            if v:
                res[u["file_id"]] = v
                n_rep[0] += rep
            else:
                res[u["file_id"]] = None
        return res

    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(one, range(len(batches))):
            out.update(r)
    bad = sum(v is None for v in out.values())
    print(f"{cond}/{model}: {len(out) - bad} ok ({n_rep[0]} realigned by syllable text), {bad} unusable",
          file=sys.stderr)
    json.dump(out, open(OUT / f"pred-{cond}-{model}.json", "w"))


def do_feedback(cond, model, utts):
    """One revision round: the LLM sees its own contour next to the 3 nearest corpus contours (transplanted onto the
    line, so they are directly comparable) and may revise once."""
    test = get_test(utts)
    prev = json.load(open(OUT / f"pred-{cond}-{model}.json"))
    batches = [test[i:i + BATCH] for i in range(0, len(test), BATCH)]

    def one(bi):
        b = [u for u in batches[bi] if prev.get(u["file_id"])]
        parts = [INTRO, "Earlier you wrote the scores below. Next to each are real Polish recordings of other sentences in "
                 "the same emotion, mapped onto the same syllables. Compare: is your line's range, where it peaks, how "
                 "it ends and which syllables are long like real speech? Revise your score once to sound like natural "
                 "Polish (you need not copy the recordings)."]
        for u in b:
            sy = target_sy(u)
            pool = pool_for(u, utts)
            coef = tr.fit_dur(pool)
            exs = tr.retrieve(sy, u["emotion"], pool, 3, u.get("gender"))
            blk = item_block(u) + "\n  YOUR score:\n" + indent(sketch_score(sy, prev[u["file_id"]]), 4) + "\n    " + \
                json.dumps(prev[u["file_id"]])
            for j, e in enumerate(exs):
                blk += f"\n  real [{j}] {ex_header(e)}:\n" + indent(sketch_score(sy, tr.transplant(sy, e, u["emotion"], coef)), 4)
            parts.append(blk)
        parts.append(TASK_TAIL.replace("{{", "{").replace("}}", "}"))
        txt = call_llm(model, "\n\n".join(parts), f"fb-{cond}-{model}-b{bi}")
        try:
            js = parse(txt)
        except json.JSONDecodeError:
            js = {}
        res = {}
        for u in batches[bi]:
            v = js.get(u["file_id_anon"])
            v, _ = fit_rows(v, u["syl"])
            res[u["file_id"]] = v if v else prev.get(u["file_id"])
        return res

    out = {}
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(one, range(len(batches))):
            out.update(r)
    json.dump(out, open(OUT / f"pred-fb_{cond}-{model}.json", "w"))


# ------------------------------------------------------------------------------------------------------ metrics


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def direction(x, dz=1.5):
    return "rise" if x > dz else "fall" if x < -dz else "level"


def metrics_one(u, score):
    sy = u["syl"]
    pred = np.array([(p[0] + p[1]) / 2 for p in score])
    real = np.array([np.nan if s["st"] is None else s["st"] for s in sy])
    ok = ~np.isnan(real)
    p_c = pred - np.median(pred)
    r_c = real - np.nanmedian(real)
    m = {"r": pearson(p_c[ok], r_c[ok]), "rmse": float(np.sqrt(np.mean((p_c[ok] - r_c[ok]) ** 2))),
         "sd_ratio": float(p_c[ok].std() / max(1e-6, r_c[ok].std()))}
    stress = [i for i, s in enumerate(sy) if s["stressed"]]
    ls = stress[-1] if stress else len(sy) - 1
    if sy[-1]["st1"] is not None and sy[-1].get("voiced", 1) >= 0.5 and sy[ls]["st"] is not None:
        end_r = sy[-1]["st1"] - sy[ls]["st"]
        end_p = score[-1][1] - (score[ls][0] + score[ls][1]) / 2
        m.update(end_real=end_r, end_pred=end_p, end_ae=abs(end_r - end_p),
                 end_dir_ok=float(direction(end_r) == direction(end_p)))
    f = np.array([max(0.05, p[2]) for p in score])
    rel = np.array([s["rel"] for s in sy])
    m["dur_r"] = pearson(np.log(f / f.mean()), np.log(rel))
    return m


def shape_feats(sy, st, st1_last, rel):
    """Line-level shape features of a contour (per-syllable st list, the last syllable's end st, relative lengths)."""
    st = np.asarray(st, float)
    ok = ~np.isnan(st)
    if ok.sum() < 3:
        return None
    x = np.arange(len(st))[ok] / max(1, len(st) - 1)
    v = st[ok] - np.median(st[ok])
    stress = [i for i, s in enumerate(sy) if s["stressed"]]
    ls = stress[-1] if stress else len(sy) - 1
    rel = np.asarray(rel, float)
    rel = rel / rel.mean()
    f = {"range": float(np.percentile(v, 90) - np.percentile(v, 10)),
         "peak_pos": float(x[int(np.argmax(v))]),
         "slope": float(np.polyfit(x, v, 1)[0]) if len(x) >= 3 else 0.0,
         "final_len": float(rel[-1]), "dur_cv": float(rel.std())}
    if st1_last is not None and not np.isnan(st[ls]):
        f["end"] = float(st1_last - st[ls])
    return f


SHAPE_KEYS = ("range", "peak_pos", "slope", "end", "final_len", "dur_cv")


def real_shape(u):
    sy = u["syl"]
    st = [np.nan if s["st"] is None else s["st"] for s in sy]
    last = sy[-1]["st1"] if (sy[-1]["st1"] is not None and sy[-1].get("voiced", 1) >= 0.5) else None
    return shape_feats(sy, st, last, [s["rel"] for s in sy])


def pred_shape(u, score):
    return shape_feats(u["syl"], [(p[0] + p[1]) / 2 for p in score], score[-1][1], [max(0.05, p[2]) for p in score])


def norms(utts, exclude_texts):
    """Per emotion: median and robust sd (IQR/1.35) of each shape feature over the corpus (test sentences out)."""
    acc = defaultdict(lambda: defaultdict(list))
    for u in utts:
        if u["text"] in exclude_texts:
            continue
        f = real_shape(u)
        if f:
            for k, v in f.items():
                acc[u["emotion"]][k].append(v)
    out = {}
    for e, d in acc.items():
        out[e] = {k: (float(np.median(v)), float(max(1e-3, (np.percentile(v, 75) - np.percentile(v, 25)) / 1.35)))
                  for k, v in d.items() if len(v) >= 10}
    return out


def pz(f, nm):
    """Plausibility distance: RMS robust z of the shape features against the emotion's corpus norm (lower = more
    corpus-like; a real held-out recording scores about 1)."""
    zs = [(f[k] - nm[k][0]) / nm[k][1] for k in SHAPE_KEYS if k in f and k in nm]
    return float(np.sqrt(np.mean(np.square(zs)))) if zs else float("nan")


def consensus(u, utts):
    """Mean st per syllable over OTHER speakers' recordings of the same sentence (same emotion first; any emotion when
    fewer than 2), each centred on its median: a more stable target than one recording."""
    n = len(u["syl"])
    same = [v for v in utts if v["text"] == u["text"] and v["speaker_id"] != u["speaker_id"] and len(v["syl"]) == n]
    pick = [v for v in same if v["emotion"] == u["emotion"]]
    if len(pick) < 2:
        pick = same
    if len(pick) < 2:
        return None, 0
    m = []
    for v in pick:
        a = np.array([np.nan if s["st"] is None else s["st"] for s in v["syl"]])
        m.append(a - np.nanmedian(a))
    return np.nanmean(np.array(m), 0), len(pick)


def summarise(rows):
    out = {"n": len(rows)}
    for k in ("r", "rmse", "sd_ratio", "end_ae", "end_dir_ok", "dur_r", "r_cons", "pz"):
        v = np.array([r[k] for r in rows if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))])
        out[k] = round(float(v.mean()), 3) if len(v) else None
        out[k + "_se"] = round(float(v.std(ddof=1) / math.sqrt(len(v))), 3) if len(v) > 1 else None
        out[k + "_n"] = int(len(v))
    return out


def do_score(utts):
    test = get_test(utts)
    by = {u["file_id"]: u for u in test}
    focus = set(json.load(open(OUT / "split.json"))["focus"])
    res = {}
    per_utt = {}
    nm = norms(utts, {u["text"] for u in test})
    cons = {u["file_id"]: consensus(u, utts) for u in test}

    def extra(u, sc, m):
        c, k = cons[u["file_id"]]
        if c is not None:
            pr = np.array([(p[0] + p[1]) / 2 for p in sc])
            ok = ~np.isnan(c)
            m["r_cons"] = pearson(pr[ok], c[ok])
        f = pred_shape(u, sc)
        if f and u["emotion"] in nm:
            m["pz"] = pz(f, nm[u["emotion"]])
        return m
    # the real recordings themselves, as a reference row
    rows_real = []
    for u in test:
        m = {}
        f = real_shape(u)
        if f and u["emotion"] in nm:
            m["pz"] = pz(f, nm[u["emotion"]])
        c, k = cons[u["file_id"]]
        if c is not None:
            a = np.array([np.nan if s["st"] is None else s["st"] for s in u["syl"]])
            ok = ~np.isnan(c) & ~np.isnan(a)
            m["r_cons"] = pearson(a[ok], c[ok])
        rows_real.append(m)
    res["REAL(recording itself)"] = {"all": summarise(rows_real), "focus": summarise(rows_real), "unusable": 0,
                                     "by_emotion": {}}
    for p in sorted(OUT.glob("pred-*.json")):
        name = p.stem[5:]
        pred = json.load(open(p))
        rows, rows_f, by_emo = [], [], defaultdict(list)
        for fid, sc in pred.items():
            if fid not in by or not sc:
                continue
            m = extra(by[fid], sc, metrics_one(by[fid], sc))
            rows.append(m)
            by_emo[by[fid]["emotion"]].append(m)
            per_utt.setdefault(fid, {})[name] = m
            if fid in focus:
                rows_f.append(m)
        res[name] = {"all": summarise(rows), "focus": summarise(rows_f), "unusable": len(test) - len(rows),
                     "by_emotion": {e: summarise(v) for e, v in by_emo.items()}}
    # what the real end movement looks like (for the notes)
    ends = [metrics_one(u, [[0, 0, 1]] * len(u["syl"])).get("end_real") for u in test]
    ends = [e for e in ends if e is not None]
    res["_real_end_dirs"] = dict(Counter(direction(e) for e in ends))
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    json.dump(per_utt, open(OUT / "per_utt.json", "w"))
    print(f"{'condition':22s} {'n':>3s} {'r':>6s} {'rmse':>6s} {'sd_rt':>6s} {'endMAE':>7s} {'endDir':>6s} {'dur_r':>6s}"
          f" {'r_cons':>6s} {'pz':>5s}  | focus24 r / endDir")
    for name, v in res.items():
        if name.startswith("_"):
            continue
        a, f = v["all"], v["focus"]
        nanify = lambda d: {k: (float('nan') if x is None else x) for k, x in d.items()}  # noqa: E731
        a, f = nanify(a), nanify(f)
        print(f"{name:22s} {a['n']:3d} {a['r']:6.3f} {a['rmse']:6.2f} "
              f"{a['sd_ratio']:6.2f} {a['end_ae']:7.2f} "
              f"{a['end_dir_ok']:6.2f} {a['dur_r']:6.3f} "
              f"{a['r_cons']:6.3f} {a['pz']:5.2f}  | "
              f"{f['r']:.3f} / {f['end_dir_ok']:.2f}")
    print("real end directions:", res["_real_end_dirs"])
    # paired view: the lines every condition could score (unusable LLM answers make subsets differ)
    cs = [c for c in res if not c.startswith(("_", "REAL", "ceil")) and res[c]["all"]["n"] >= 0.7 * len(test) and res[c]["all"]["r"] is not None]
    com = [k for k, v in per_utt.items() if all(c in v and not math.isnan(v[c]["r"]) for c in cs)]
    ref = "blend-none" if "blend-none" in cs else cs[0]
    pair = {"n": len(com), "ref": ref, "rows": {}}
    print(f"\ncommon subset n={len(com)}; diff vs {ref} as mean ± SE (paired)")
    for c in cs:
        row = {}
        for m in ("r", "r_cons", "pz", "end_ae", "end_dir_ok", "dur_r"):
            a = np.array([per_utt[k][c].get(m, np.nan) for k in com], float)
            b = np.array([per_utt[k][ref].get(m, np.nan) for k in com], float)
            ok = ~np.isnan(a) & ~np.isnan(b)
            dd = a[ok] - b[ok]
            row[m] = [round(float(np.nanmean(a)), 3), round(float(dd.mean()), 3) if ok.any() else None,
                      round(float(dd.std(ddof=1) / math.sqrt(ok.sum())), 3) if ok.sum() > 1 else None]
        pair["rows"][c] = row
        print(f"{c:22s} " + " ".join(f"{m} {v[0]:.3f} ({v[1]:+.3f}±{v[2]:.3f})" if v[1] is not None else f"{m} -"
                                     for m, v in row.items()))
    res["_paired"] = pair
    json.dump(res, open(OUT / "results.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("cond", nargs="?")
    p.add_argument("--model", default="haiku")
    p.add_argument("--show", action="store_true", help="print the first batch's prompt and exit")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    utts = load_all()
    if a.cmd == "split":
        do_split(utts)
    elif a.cmd == "run" and a.show:
        test = get_test(utts)
        print(prompt(a.cond, test[:BATCH], utts))
    elif a.cmd == "run":
        do_run(a.cond, a.model, utts)
    elif a.cmd == "feedback":
        do_feedback(a.cond, a.model, utts)
    elif a.cmd == "codedur":
        # the LLM's pitch with the code's length factors (bank duration model + transplant residuals, as knn)
        test = get_test(utts)
        pred = json.load(open(OUT / f"pred-{a.cond}-{a.model}.json"))
        out = {}
        for u in test:
            sc = pred.get(u["file_id"])
            if sc:
                d = baseline("knn", u, utts)
                out[u["file_id"]] = [[p_[0], p_[1], q[2]] for p_, q in zip(sc, d)]
        json.dump(out, open(OUT / f"pred-{a.cond}+codedur-{a.model}.json", "w"))
    elif a.cmd == "score":
        do_score(utts)


if __name__ == "__main__":
    main()
