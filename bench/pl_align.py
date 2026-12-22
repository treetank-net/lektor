"""Polish melody bank from a corpus (nEMO): forced alignment of every utterance to its text, then the pitch and timing
of every syllable. The bank is what the intonation agent will draw examples from (owner, 22:01: "dawać mu próbki ...
na podstawie korpusu"). Corpus-derived data stays in ~/.cache (nEMO is CC BY-NC-SA).

  (venv/od + praat-parselmouth) pl_align.py NEMO_DIR [N]   reads NEMO_DIR/meta.jsonl + wav/, appends NEMO_DIR/bank.jsonl
                                                            (first N if given; utterances already in the bank are skipped)

Alignment: torchaudio MMS_FA (multilingual wav2vec2 CTC on romanized letters; Polish letters map 1:1 to a-z, so every
letter keeps its own time). CTC gives each letter a 1-3 frame spike (20 ms frames), not a segment, so:
  - a boundary between two letters of a word, or between two words with no silence between them, is the midpoint of
    the blank gap between their spikes;
  - a word's outer edge (next to a pause or the utterance edge) is grown from its spike outwards while the audio is
    still speech (loudness over the utterance's speech threshold), at most up to that midpoint and 0.35 s.
Syllables: pl_syl.pl_syllables_nuc (digraphs and the C+i glide kept whole, onset maximisation). Other languages: set
SYL=<module> (in bench/) exporting VOWELS and pl_syllables_nuc(word) -> [(syllable, nucleus offset)], and ROMAN below
to the language's letter -> a-z map; nothing else here is Polish except the WH word list for question types.
Pitch: pitch_track.track, the tracker the actor's melody and the page sketches use.

Bank line (format v2), per utterance:
  file_id emotion raw_text speaker_id gender dur  (from meta)
  v = 2, med_hz = the utterance's median pitch (st values are against it)
  type = "statement" | "yn_question" | "wh_question" | "exclamation" | "other" (from raw_text's final punctuation and
         the first word); clauses = word indices after which raw_text has , ; : or a dash (clause boundary)
  pauses = [[after_word_index, seconds]] for silences over 0.15 s between words
  n_syl, rate = syllables / s from the first word's start to the last word's end (pauses included),
  art_rate = the same without pauses; score = mean alignment probability of the letters (0-1, higher = surer)
  flags = alignment warnings: "short_syl" (a syllable < 40 ms), "gap_in_syl" (a silent stretch >= 0.15 s inside a
          syllable; mostly stop closures), "pitch_outlier" (a syllable's st beyond +-12 st: usually a tracker error on
          a nearly unvoiced syllable, check voiced), "low_score" (score < 0.3), "skipped_words" (text words with no letters the aligner knows)
  words = [{w, t0, t1, p (mean letter probability), syl: [...]}], per syllable:
    syl text, t0/t1 (s), n0/n1 = nucleus vowel span, from_end = 0 for the word's last syllable (Polish stress: 1, or 0
    in a one-syllable word), voiced = share of voiced 10 ms frames, db = median loudness under the loudest frame,
    st = median pitch in semitones over med_hz (null when < 3 voiced frames), st0/st1 = pitch of the first/last
    voiced third.
"""
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import parselmouth
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).parent))
from pitch_track import track  # noqa: E402
_syl = importlib.import_module(os.environ.get("SYL", "pl_syl"))
VOWELS, pl_syllables_nuc = _syl.VOWELS, _syl.pl_syllables_nuc

ROMAN = str.maketrans("ąćęłńóśźż", "acelnoszz")
WH = {"kto", "kogo", "komu", "kim", "co", "czego", "czemu", "czym", "gdzie", "kiedy", "dlaczego", "jak", "jaki",
      "jaka", "jakie", "jakiego", "jakiej", "jakim", "jakich", "który", "która", "które", "którego", "której", "ile",
      "ilu", "czyj", "czyja", "czyje", "skąd", "dokąd", "dokad", "skad", "po", "wtedy"}  # "po co", handled below
PAUSE = 0.15
MAX_GROW = 0.35


def sentence_info(raw, n_words):
    """Sentence type from punctuation, clause boundaries as word indices (raw tokens ~ normalized words)."""
    s = raw.strip().rstrip("”\"'»)")
    end = s[-1:] if s else ""
    first = re.sub(r"[^\wąćęłńóśźż]", "", (s.split() or [""])[0].lower())
    second = re.sub(r"[^\wąćęłńóśźż]", "", (s.split() + ["", ""])[1].lower())
    if "?" in s[-3:]:
        wh = first in WH and not (first == "po" and second != "co") and first != "wtedy"
        typ = "wh_question" if wh else "yn_question"
    elif "!" in s[-3:]:
        typ = "exclamation"
    elif end in ".…" or end.isalnum():
        typ = "statement"
    else:
        typ = "other"
    toks = [t for t in raw.split() if re.search(r"[\wąćęłńóśźż]", t)]
    clauses = [k for k, t in enumerate(toks[:-1]) if re.search(r"[,;:–—]$|[,;:]\W*$", t)] if len(toks) == n_words else []
    return typ, clauses


SHARD = tuple(map(int, os.environ["SHARD"].split("/"))) if os.environ.get("SHARD") else None  # "k/n"


def main():
    root = Path(sys.argv[1])
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    bundle = torchaudio.pipelines.MMS_FA
    model = None if os.environ.get("FA_CACHE") else bundle.get_model(with_star=False).eval()
    tok, aligner, dic = bundle.get_tokenizer(), bundle.get_aligner(), bundle.get_dict()
    meta = [json.loads(x) for x in open(root / "meta.jsonl")][:lim]
    done = set()
    bank_p = root / os.environ.get("BANK_OUT", "bank.jsonl")
    if os.environ.get("BANK_DONE"):  # also skip ids already in another bank file
        done |= {json.loads(x)["file_id"] for x in open(os.environ["BANK_DONE"])}
    if bank_p.exists():
        done |= {json.loads(x)["file_id"] for x in open(bank_p)}
    t_start, n_new = time.time(), 0
    with open(bank_p, "a") as bank:
        for n, m in enumerate(meta):
            if m["file_id"] in done or (SHARD and n % SHARD[1] != SHARD[0]):
                continue
            try:
                rec = align_one(root, m, model, tok, aligner, dic, bundle.sample_rate)
            except Exception as e:  # one bad file must not stop the bank
                print(f"ERR {m['file_id']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            if rec is None:
                print(f"SKIP {m['file_id']}", file=sys.stderr, flush=True)
                continue
            bank.write(json.dumps(rec, ensure_ascii=False) + "\n")
            bank.flush()
            n_new += 1
            if n_new % 100 == 0:
                print(f"{n + 1}/{len(meta)} {time.time() - t_start:.0f}s", file=sys.stderr, flush=True)
    print(f"done: {n_new} new lines, {time.time() - t_start:.0f}s", file=sys.stderr, flush=True)


class _Span:
    def __init__(self, a, b, sc):
        self.start, self.end, self.score = a, b, sc


FA_CACHE = {}  # file_id -> fa_spans.py record (FA_CACHE=path.jsonl: alignment done elsewhere, e.g. on a GPU)
if os.environ.get("FA_CACHE"):
    FA_CACHE = {r["file_id"]: r for r in map(json.loads, open(os.environ["FA_CACHE"]))}


def align_one(root, m, model, tok, aligner, dic, fs):
    wav_p = root / "wav" / f"{m['file_id']}.wav"
    words = m["normalized_text"].lower().split()
    clean = ["".join(c for c in w if c.translate(ROMAN) in dic) for w in words]
    skipped = sum(1 for w in clean if not w)
    keep = [k for k, w in enumerate(clean) if w]
    clean = [clean[k] for k in keep]
    if not clean:
        return None
    fa = FA_CACHE.get(m["file_id"])
    if fa and fa["words"] == clean:
        spans = [[_Span(*x) for x in sp] for sp in fa["spans"]]
        fr = fa["fr"]
    else:
        if model is None:
            return None
        wav, sr = torchaudio.load(str(wav_p))
        wav = torchaudio.functional.resample(wav.mean(0, keepdim=True), sr, fs)
        with torch.inference_mode():
            em, _ = model(wav)
            spans = aligner(em[0], tok([w.translate(ROMAN) for w in clean]))
        fr = wav.size(1) / em.size(1) / fs
    snd = parselmouth.Sound(str(wav_p))
    t, hz, db = track(snd)
    vo = hz > 0
    if vo.sum() < 5:
        return None
    med = float(np.median(hz[vo]))
    st = np.where(vo, 12 * np.log2(np.maximum(hz, 1) / med), np.nan)
    # speech threshold: between the noise floor and the loud speech level
    floor, top = np.percentile(db, 10), np.percentile(db, 90)
    thr = floor + 0.3 * (top - floor)
    speech = db > thr
    dur = snd.get_total_duration()

    def is_speech(x):
        k = int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))
        return bool(speech[k])

    # letter spikes -> [(start, end)] in s, flat over all words
    flat = [[(s.start * fr, s.end * fr, s.score) for s in sp] for sp in spans]
    # boundaries between consecutive spikes: midpoints; word outer edges grown into speech
    w_t0, w_t1 = [], []
    for i, sp in enumerate(flat):
        lo = (flat[i - 1][-1][1] + sp[0][0]) / 2 if i else 0.0
        hi = (sp[-1][1] + flat[i + 1][0][0]) / 2 if i + 1 < len(flat) else dur
        a = sp[0][0]
        while a - 0.01 > max(lo, sp[0][0] - MAX_GROW) and is_speech(a - 0.01):
            a -= 0.01
        b = sp[-1][1]
        while b + 0.01 < min(hi, sp[-1][1] + MAX_GROW) and is_speech(b + 0.01):
            b += 0.01
        w_t0.append(max(a, lo))
        w_t1.append(min(b, hi))
    out_w, flags, n_syl, probs = [], set(), 0, []
    if skipped:
        flags.add("skipped_words")
    for i, (w, sp) in enumerate(zip(clean, flat)):
        # letter k spans [L[k], L[k+1]) with inner boundaries at midpoints
        L = [w_t0[i]] + [(sp[k][1] + sp[k + 1][0]) / 2 for k in range(len(sp) - 1)] + [w_t1[i]]
        sy = pl_syllables_nuc(w)
        if "".join(s for s, _ in sy) != w:  # pl_syl cleaned something the aligner kept: fall back to one syllable
            sy = [(w, next((k for k, c in enumerate(w) if c in VOWELS), 0))]
        syl, k0 = [], 0
        for j, (s, off) in enumerate(sy):
            a, b = L[k0], L[k0 + len(s)]
            n0, n1 = L[k0 + off], L[k0 + off + 1]
            k0 += len(s)
            kk = (t >= a) & (t < b)
            v = kk & vo
            rec = {"syl": s, "t0": round(a, 3), "t1": round(b, 3), "n0": round(n0, 3), "n1": round(n1, 3),
                   "from_end": len(sy) - 1 - j, "voiced": round(float(v.sum() / max(kk.sum(), 1)), 2),
                   "db": round(float(np.median(db[kk])), 1) if kk.any() else None, "st": None, "st0": None, "st1": None}
            if v.sum() >= 3:
                vs = st[v]
                th = max(1, len(vs) // 3)
                rec.update(st=round(float(np.median(vs)), 1), st0=round(float(np.median(vs[:th])), 1),
                           st1=round(float(np.median(vs[-th:])), 1))
                if abs(rec["st"]) > 12:
                    flags.add("pitch_outlier")
            if b - a < 0.04:
                flags.add("short_syl")
            sil = ~speech[kk]
            if sil.any():
                run = max(len(x) for x in "".join("1" if q else "0" for q in sil).split("0"))
                if run * 0.01 >= PAUSE:
                    flags.add("gap_in_syl")
            syl.append(rec)
        n_syl += len(syl)
        p = float(np.mean([x[2] for x in sp]))
        probs += [x[2] for x in sp]
        out_w.append({"w": w, "t0": round(w_t0[i], 3), "t1": round(w_t1[i], 3), "p": round(p, 2), "syl": syl})
    pauses = []
    for i in range(len(out_w) - 1):
        g = out_w[i + 1]["t0"] - out_w[i]["t1"]
        if g > PAUSE:
            pauses.append([i, round(g, 2)])
    span = out_w[-1]["t1"] - out_w[0]["t0"]
    score = float(np.mean(probs))
    if score < 0.3:
        flags.add("low_score")
    typ, clauses = sentence_info(m["raw_text"], len(words))
    if skipped:  # map clause indices onto the kept words
        clauses = [keep.index(c) for c in clauses if c in keep]
    rec = {k: m[k] for k in ("file_id", "emotion", "raw_text", "speaker_id", "gender", "dur")}
    rec.update(v=2, med_hz=round(med, 1), type=typ, clauses=clauses, pauses=pauses, n_syl=n_syl,
               rate=round(n_syl / max(span, 1e-3), 2),
               art_rate=round(n_syl / max(span - sum(p for _, p in pauses), 1e-3), 2),
               score=round(score, 3), flags=sorted(flags), words=out_w)
    return rec


if __name__ == "__main__":
    main()
