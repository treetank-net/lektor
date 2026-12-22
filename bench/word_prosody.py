"""Word-aligned intonation transfer (owner, 2026-12-22: "if the English stress is on Johnny, the Polish stress should
be on Dżoni"; an LLM tags which Polish word renders which English word).

  en     (venv/fw)   VOCALS PLAN IDS OUT   English word timings of the actor's line (faster-whisper, words)
  build  (venv/edge) VOCALS PLAN OUT       Edge with word boundaries, LLM word alignment PL->EN, then PSOLA:
                                           every Polish word gets the pitch level (relative to the line) and the
                                           loudness of its English word; Edge's own movement inside a word is kept

PLAN = dub_profile.py plan.json (line ids, start/end in VOCALS, "say", speaker, target pitch level).
Output OUT/NNNN-words.wav (+ NNNN-level.wav: the same line with only the line-level shift, as dub_profile does).
"""
import argparse
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ALIGN_PROMPT = """For each line below, an English film line (numbered words) and its Polish dubbing (numbered words).
For every Polish word give the number of the English word it renders (the one carrying the same meaning or role:
a name for a name, a verb for its verb), or null when it has no English counterpart.
{items}
Reply with only a JSON object {{"<line id>": [en index or null for each Polish word, in order], ...}}."""


VOWELS = "aeiouyąęó"


def stress_pos(word):
    """Where in a Polish word (0..1, by letters) the stressed syllable's vowel sits: the penultimate syllable, or the
    only one. "i" before a vowel is a glide (ciebie = cie-bie)."""
    w = re.sub(r"[^\wąćęłńóśźż]", "", word.lower())
    nuc = [k for k, c in enumerate(w) if c in VOWELS and not (c == "i" and k + 1 < len(w) and w[k + 1] in VOWELS)]
    if not nuc:
        return 0.5
    k = nuc[-2] if len(nuc) >= 2 else nuc[0]
    return (k + 0.5) / len(w)


def resynth_full(snd, f0_fn, dur_points):
    """PSOLA with a new pitch tier and a duration tier [(t, factor)] (both in the input's time)."""
    from parselmouth.praat import call
    m = call(snd, "To Manipulation", 0.01, 70, 500)
    old = call(m, "Extract pitch tier")
    n = call(old, "Get number of points")
    new = call("Create PitchTier", "new", snd.xmin, snd.xmax)
    for k in range(1, n + 1):
        t = call(old, "Get time from index", k)
        call(new, "Add point", t, float(f0_fn(t, call(old, "Get value at index", k))))
    call([m, new], "Replace pitch tier")
    if dur_points:
        dt = call("Create DurationTier", "dur", snd.xmin, snd.xmax)
        for t, f in dur_points:
            call(dt, "Add point", float(t), float(f))
        call([m, dt], "Replace duration tier")
    return call(m, "Get resynthesis (overlap-add)")


def en(a):
    from faster_whisper import WhisperModel
    m = WhisperModel("medium", device="cpu", compute_type="int8")
    plan = {ln["id"]: ln for ln in json.load(open(a.plan))["lines"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for i in [int(x) for x in a.ids.split(",")]:
        ln = plan[i]
        s0 = max(0.0, ln["start"] - 0.3)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(s0), "-t", str(ln["end"] - s0 + 0.3), "-i",
                              a.vocals, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        segs, _ = m.transcribe(np.frombuffer(raw, np.float32), language="en", word_timestamps=True,
                               initial_prompt=ln.get("text") or None, beam_size=5)
        res[i] = [(w.word.strip(), round(s0 + w.start, 3), round(s0 + w.end, 3)) for s in segs for w in s.words]
        print(i, " ".join(w for w, _, _ in res[i]), flush=True)
    (out / "en_words.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


async def edge_words(text, voice, mp3):
    import edge_tts
    c = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    audio, wb = bytearray(), []
    async for ch in c.stream():
        if ch["type"] == "audio":
            audio += ch["data"]
        elif ch["type"] == "WordBoundary":
            wb.append((ch["text"], ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7))
    mp3.write_bytes(bytes(audio))
    return wb


def word_levels(snd, words, f0_track, db_of):
    """Median pitch (semitones) and loudness (dB) of every word span; None when unvoiced."""
    t, f = f0_track(snd)
    lv = []
    for _, s, e in words:
        v = f[(t >= s) & (t <= e) & (f > 0)]
        seg = snd.values[0][int(s * snd.sampling_frequency):int(e * snd.sampling_frequency)]
        lv.append((float(np.median(12 * np.log2(v))) if len(v) >= 3 else None, db_of(seg)))
    return lv


def build(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prosody_transfer import load, stats, f0_track, resynth, save
    import parselmouth
    out = Path(a.out)
    plan = json.load(open(a.plan))
    prof, lines = plan["profiles"], {str(ln["id"]): ln for ln in plan["lines"]}
    enw = json.load(open(out / "en_words.json"))
    db_of = lambda x: float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -90.0

    plw = {}
    for i in enw:
        ln = lines[i]
        mp3 = out / f"{int(i):04d}-edge.mp3"
        wb = out / f"{int(i):04d}-edge.json"
        if not wb.exists():
            wb.write_text(json.dumps(asyncio.run(edge_words(ln["say"], ln["voice"], mp3)), ensure_ascii=False))
        plw[i] = json.loads(wb.read_text())

    cache = out / "align.json"
    if cache.exists():
        align = json.loads(cache.read_text())
    else:
        items = "\n".join(f"line {i}\n EN: " + " ".join(f"{k}:{w}" for k, (w, _, _) in enumerate(enw[i])) +
                          "\n PL: " + " ".join(f"{k}:{w}" for k, (w, _, _) in enumerate(plw[i])) for i in enw)
        r = subprocess.run(a.llm.split() , input=ALIGN_PROMPT.format(items=items), capture_output=True, text=True,
                           check=True).stdout
        align = json.loads(re.search(r"\{.*\}", r, re.S)[0])
        cache.write_text(json.dumps(align, indent=1))
    align = {re.sub(r"\D", "", k): v for k, v in align.items()}  # the model may answer "line 5" for "5"

    report = []
    for i in enw:
        ln, p = lines[i], prof[lines[i]["spk"]]
        orig = load(a.vocals, ln["start"] - 0.3, ln["end"] - ln["start"] + 0.6)
        orig_words = [(w, s - (ln["start"] - 0.3), e - (ln["start"] - 0.3)) for w, s, e in enw[i]]
        tts = load(out / f"{int(i):04d}-edge.mp3")
        so, stt = stats(orig), stats(tts)
        lev_o = word_levels(orig, orig_words, f0_track, db_of)
        lev_t = word_levels(tts, plw[i], f0_track, db_of)
        dev = float(np.clip(so["med"] - p["med_st"], -4, 6)) if so["voiced"] > 5 else 0.0
        shift = float(np.clip(p["med_st"] + dev - stt["med"], -7, 7))
        gain = float(np.clip(so["db"] - p["db"], -10, 8))
        # per Polish word: pitch/loudness offset that moves Edge's word level to its English word's level
        # (both relative to their own line); words without a counterpart or unvoiced get no offset
        al = align.get(i) or []
        cent, dst, ddb = [], [], []
        for k, (w, s, e) in enumerate(plw[i]):
            j = al[k] if k < len(al) else None
            if j is None or j >= len(lev_o) or lev_o[j][0] is None or lev_t[k][0] is None:
                continue
            cent.append((s + e) / 2)
            dst.append(np.clip((lev_o[j][0] - so["med"]) - (lev_t[k][0] - stt["med"]), -6, 6))
            ddb.append(np.clip((lev_o[j][1] - so["db"]) - (lev_t[k][1] - stt["db"]), -6, 6))
        off = (lambda t: float(np.interp(t, cent, dst))) if cent else (lambda t: 0.0)

        def level(t, hz):
            return 2 ** ((12 * np.log2(hz) + shift) / 12)

        def words(t, hz):
            return 2 ** ((12 * np.log2(hz) + shift + a.amount * off(t)) / 12)
        save(resynth(tts, level), out / f"{int(i):04d}-level.wav", gain)
        snd = resynth(tts, words)
        if cent:  # loudness per word, interpolated between word centres
            tt = np.arange(len(snd.values[0])) / snd.sampling_frequency
            env = 10 ** (a.amount * np.interp(tt, cent, ddb) / 20)
            snd = parselmouth.Sound(snd.values[0] * env, snd.sampling_frequency)
        save(snd, out / f"{int(i):04d}-words.wav", gain)

        # "shape" (owner: the sing-song "They're coming to get you, Barbara" was lost by word averages): inside a
        # paired word the English word's own pitch movement (time-normalised over the word) replaces Edge's, and
        # 30 % of Edge's movement stays for the Polish syllables; unpaired words keep the word-level offsets
        to, fo = f0_track(orig)
        shapes = []
        for j, (w, s, e) in enumerate(orig_words):
            nxt = orig_words[j + 1][1] if j + 1 < len(orig_words) else orig.xmax
            e = e if nxt - e > 0.5 else nxt  # Whisper ends words early; the voice runs until the next word
            m = (to >= s) & (to <= e) & (fo > 0)
            if m.sum() >= 4:
                v = np.convolve(12 * np.log2(fo[m]) - so["med"], np.ones(3) / 3, mode="same")
                shapes.append(((to[m] - s) / max(e - s, 1e-3), np.clip(v, -8, 10)))
            else:
                shapes.append(None)
        spans = []
        for k, (w, s, e) in enumerate(plw[i]):
            j = al[k] if k < len(al) else None
            if j is not None and j < len(shapes) and shapes[j] is not None and lev_t[k][0] is not None:
                spans.append((s, e, shapes[j], lev_t[k][0]))

        def shape(t, hz):
            st = 12 * np.log2(hz)
            for s, e, (pos, val), wmed in spans:
                if s <= t <= e:
                    en_rel = float(np.interp((t - s) / max(e - s, 1e-3), pos, val))
                    return 2 ** ((stt["med"] + shift + a.amount * en_rel + 0.3 * (st - wmed)) / 12)
            return 2 ** ((st + shift + a.amount * off(t)) / 12)
        snd = resynth(tts, shape)
        if cent:
            tt = np.arange(len(snd.values[0])) / snd.sampling_frequency
            snd = parselmouth.Sound(snd.values[0] * 10 ** (a.amount * np.interp(tt, cent, ddb) / 20),
                                    snd.sampling_frequency)
        save(snd, out / f"{int(i):04d}-shape.wav", gain)

        # "stress" (idea 1): as "shape", but the English word's pitch peak lands on the Polish stressed syllable
        # (time warp through [0, peak] -> [0, stressed vowel]) instead of a linear stretch over the word
        peaks = [float(pos[int(np.argmax(val))]) if val.max() - val.min() >= 2 else None
                 for pos, val in (sh if sh is not None else (np.zeros(1), np.zeros(1)) for sh in shapes)]

        def make_spans(words_pl):
            sp = []
            for k, (w, s_, e_) in enumerate(words_pl):
                j = al[k] if k < len(al) else None
                if j is not None and j < len(shapes) and shapes[j] is not None and lev_t[k][0] is not None:
                    sp.append((s_, e_, shapes[j], lev_t[k][0], peaks[j], stress_pos(w)))
            return sp

        def stress_fn(sp, offset_fn):
            def f(t, hz):
                st = 12 * np.log2(hz)
                for s_, e_, (pos, val), wmed, pk, q in sp:
                    if s_ <= t <= e_:
                        x = (t - s_) / max(e_ - s_, 1e-3)
                        if pk is not None and 0.05 < q < 0.95:
                            x = float(np.interp(x, [0, q, 1], [0, pk, 1]))
                        en_rel = float(np.interp(x, pos, val))
                        return 2 ** ((stt["med"] + shift + a.amount * en_rel + 0.3 * (st - wmed)) / 12)
                return 2 ** ((st + shift + a.amount * offset_fn(t)) / 12)
            return f

        def loud(snd_, cent_):
            if not cent_:
                return snd_
            tt = np.arange(len(snd_.values[0])) / snd_.sampling_frequency
            return parselmouth.Sound(snd_.values[0] * 10 ** (a.amount * np.interp(tt, cent_, ddb) / 20),
                                     snd_.sampling_frequency)
        save(loud(resynth(tts, stress_fn(make_spans(plw[i]), off)), cent), out / f"{int(i):04d}-stress.wav", gain)

        # "timing" (idea 2): pauses between words as long as the actor's silences between their English words, and
        # words the actor stretches (relative to the line) stretched too, half-way, 0.8-1.3x; then "stress" on top
        sr = tts.sampling_frequency
        x = tts.values[0].copy()
        thr = so["db"] - 25
        hop = int(0.01 * orig.sampling_frequency)
        ox = orig.values[0]

        def silence(t0, t1):  # seconds of near-silence in the original between t0 and t1
            if t1 <= t0:
                return 0.0
            seg = ox[int(t0 * orig.sampling_frequency):int(t1 * orig.sampling_frequency)]
            fr = [seg[k:k + hop] for k in range(0, len(seg) - hop, hop)]
            return 0.01 * sum(1 for f_ in fr if db_of(f_) < thr)
        words2, shift_t, pieces, last = [], 0.0, [], 0
        for k, (w, s_, e_) in enumerate(plw[i]):
            if k:
                pe = plw[i][k - 1][2]
                g_pl = max(s_ - pe, 0.0)
                jp, jc = (al[k - 1] if k - 1 < len(al) else None), (al[k] if k < len(al) else None)
                if jp is not None and jc is not None and jc > jp and jc < len(orig_words):
                    target = min(silence(orig_words[jp][2], orig_words[jc][1]), 0.8)
                    cut = int((pe + g_pl / 2) * sr)
                    if target > g_pl + 0.08:
                        pieces += [x[last:cut], np.zeros(int((target - g_pl) * sr))]
                        last = cut
                        shift_t += target - g_pl
                    elif target < g_pl - 0.1 and g_pl > 0.15:
                        rm = g_pl - max(target, 0.05)
                        pieces.append(x[last:cut - int(rm * sr / 2)])
                        last = cut + int(rm * sr / 2)
                        shift_t -= rm
            words2.append((w, s_ + shift_t, e_ + shift_t))
        pieces.append(x[last:])
        tts2 = parselmouth.Sound(np.concatenate(pieces), sr)
        en_speech = sum(e_ - s_ for _, s_, e_ in orig_words) or 1.0
        pl_speech = sum(e_ - s_ for _, s_, e_ in words2) or 1.0
        durs = []
        for k, (w, s_, e_) in enumerate(words2):
            j = al[k] if k < len(al) else None
            if j is None or j >= len(orig_words) or e_ - s_ < 0.05:
                continue
            ratio = ((orig_words[j][2] - orig_words[j][1]) / en_speech) / ((e_ - s_) / pl_speech)
            f_ = float(np.clip(ratio ** 0.5, 0.8, 1.3))
            durs += [(s_ + 0.005, f_), (e_ - 0.005, f_)]
        cent2 = [c + (words2[k][1] - plw[i][k][1]) for c, k in zip(cent, [k for k in range(len(plw[i]))
                 if (al[k] if k < len(al) else None) is not None and al[k] < len(lev_o) and lev_o[al[k]][0]
                 is not None and lev_t[k][0] is not None])]
        off2 = (lambda t: float(np.interp(t, cent2, dst))) if cent2 else (lambda t: 0.0)
        snd = resynth_full(tts2, stress_fn(make_spans(words2), off2), durs)
        save(loud(snd, cent2), out / f"{int(i):04d}-timing.wav", gain)

        # "phrase" (owner: the sing-song of "They're coming to get you, Barbara" still lost): the whole line follows
        # the actor's pitch over time; paired words are only anchors of a monotonic time map (words reordered by the
        # translation are skipped), so unpaired words take the melody of the place they stand in instead of Edge's.
        # Actor contour smoothed over 150 ms; Edge keeps only its syllable-level wiggle (its contour minus its own
        # smoothed contour), at 50 %. Rhythm as in "timing".
        def smooth_contour(tt_, ff_, med_):
            v = ff_ > 0
            if v.sum() < 5:
                return None
            y = np.interp(tt_, tt_[v], 12 * np.log2(ff_[v])) - med_
            return np.convolve(np.pad(y, 7, mode="edge"), np.ones(15) / 15, mode="valid")
        to_, fo_ = f0_track(orig)
        en_c = smooth_contour(to_, fo_, so["med"])
        tp_, fp_ = f0_track(tts2)
        pl_c = smooth_contour(tp_, fp_, 0.0)
        anchors, last_j = [], -1
        for k, (w, s_, e_) in enumerate(words2):
            j = al[k] if k < len(al) else None
            if j is not None and j < len(orig_words) and j > last_j:
                nxt = orig_words[j + 1][1] if j + 1 < len(orig_words) else orig.xmax
                ej = orig_words[j][2] if nxt - orig_words[j][2] > 0.5 else nxt
                anchors += [(s_, orig_words[j][1]), (e_, ej)]
                last_j = j
        if en_c is not None and pl_c is not None and len(anchors) >= 2:
            pa = [0.0] + [x for x, _ in anchors] + [tts2.xmax]
            ea = [max(anchors[0][1] - anchors[0][0], 0.0)] + [y for _, y in anchors] + \
                 [min(anchors[-1][1] + (tts2.xmax - anchors[-1][0]), orig.xmax)]
            ea = list(np.maximum.accumulate(ea))

            def phrase(t, hz):
                st = 12 * np.log2(hz)
                en_rel = float(np.interp(np.interp(t, pa, ea), to_, en_c))
                wiggle = st - float(np.interp(t, tp_, pl_c))
                return 2 ** ((stt["med"] + shift + a.amount * float(np.clip(en_rel, -8, 10)) + 0.5 * wiggle) / 12)
            # rhythm: per-segment stretching to the actor's word timings made speed jump inside a line (owner,
            # 10:03: "nie da rady" very slow, "tu przyjechać" very fast; Whisper word edges are loose and reordered
            # words break the map). Now: the gentle per-word factors of "timing" times ONE factor for the whole line,
            # so its voiced span approaches the actor's (0.85-1.25x)
            # actor's span = the subtitle cue (voiced frames in the stem also catch breaths and the other actor);
            # stretching is capped low: a slower line is the riskier error
            pl_span = words2[-1][2] - words2[0][1] if words2 else tts2.xmax
            g = float(np.clip((ln["end"] - ln["start"]) / max(pl_span, 0.1), 0.85, 1.0))
            # piecewise constant: one factor per word (the "timing" factor narrowed to 0.9-1.15, times g), g in the
            # gaps; a ramp between unequal points made the speed slide inside a word
            pdur, prev_e = [], 0.0
            for (t0_, f_), (t1_, _) in zip(durs[::2], durs[1::2]):
                if t0_ - prev_e > 0.04:
                    pdur += [(prev_e + 0.01, g), (t0_ - 0.01, g)]
                fw = float(np.clip(f_, 0.9, 1.15)) * g
                pdur += [(t0_, fw), (t1_, fw)]
                prev_e = t1_
            pdur += [(prev_e + 0.01, g), (tts2.xmax, g)]
            pdur.sort()
            if __import__("os").environ.get("WP_DEBUG"):
                print("DBG", i, round(g, 2), [(round(t_, 2), round(f_, 2)) for t_, f_ in pdur], file=sys.stderr)
            save(loud(resynth_full(tts2, phrase, pdur), cent2), out / f"{int(i):04d}-phrase.wav", gain)
        pairs = [(plw[i][k][0], enw[i][al[k]][0] if k < len(al) and al[k] is not None and al[k] < len(enw[i])
                  else None) for k in range(len(plw[i]))]
        report.append({"id": int(i), "say": ln["say"], "pairs": pairs, "pitch_offsets_st": [round(float(x), 1)
                       for x in dst], "words_moved": len(cent)})
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for r in report:
        print(r["id"], r["words_moved"], r["pairs"], r["pitch_offsets_st"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("en")
    p.add_argument("vocals"), p.add_argument("plan"), p.add_argument("ids"), p.add_argument("out")
    p = sub.add_parser("build")
    p.add_argument("vocals"), p.add_argument("plan"), p.add_argument("out")
    p.add_argument("--llm", default="claude -p --model haiku")
    p.add_argument("--amount", type=float, default=1.0, help="share of the English word pattern to impose")
    a = ap.parse_args()
    {"en": en, "build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
