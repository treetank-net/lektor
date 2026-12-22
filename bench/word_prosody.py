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
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pl_syl as plsyl_mod  # noqa: E402

ALIGN_PROMPT = """For each line below, an English film line (numbered words) and its Polish dubbing (numbered words).
For every Polish word give the number of the English word it renders (the one carrying the same meaning or role:
a name for a name, a verb for its verb), or null when it has no English counterpart.
{items}
Reply with only a JSON object {{"<line id>": [en index or null for each Polish word, in order], ...}}."""


DIRECTOR_PROMPT = """You are a Polish dubbing director deciding the INTONATION of each Polish line (the text is fixed).
Polish rules: statements fall at the end; yes/no questions (also one-word ones like "Dobra?", "Tak?", "No i?") RISE on
the last stressed syllable to the end; wh-questions (co, gdzie, kto, dlaczego, jak...) fall; rhetorical questions and
reproaches fall or stay level, never rise; a clause before a comma that continues the sentence ends level or slightly
rising; an exclamation or command falls sharply after a high accent; a vocative or name at the end ("..., Barbaro")
continues the tone of what precedes it at low level. Pauses: between phrases the pause is part of the tune; a name or
vocative after a phrase ("Idą po ciebie, Barbaro") follows with a SHORT pause, as do tight run-on clauses; a full stop
or a change of thought takes a normal or long pause; the actor's own pauses (shown as |0.4s|) are a hint, not a rule:
Polish words differ. Melody: normally use the actor's English delivery (pitch of each word relative to
his line in semitones, length against a neutral reading, final movement) only for WHICH word carries the main accent
and how intense the line is, not for the end tones: English tune is not Polish tune. BUT when the actor's melody is
itself a deliberate effect (a taunting sing-song, mocking, a chant, a spooky drawl, imitating someone, steps climbing
word by word), set "melody": "adapt": the actor's tune is then ADAPTED onto the Polish words (its shape over each
phrase, step by step per syllable), so choose phrases and end tones that keep that shape where Polish allows it (a
climb to a peak then a drop onto a drawn-out name stays; a yes/no question still rises). Otherwise "melody": "own".
{items}
For each line reply with phrases (split the Polish words at clause boundaries; indexes refer to the numbered Polish
words), for each phrase the index of its nucleus (main accent) word and its end tone: "fall", "rise", "level" or
"cont" (slight rise, continuation), and "pause_after": the pause before the next phrase, "none" (<0.05 s),
"short" (~0.04 s, a link without a breath), "normal" (~0.3 s) or "long" (~0.6 s) (omit it on the line's last phrase); plus "type" (statement / yesno / wh / rhetorical / exclamation / call) and
"melody" ("own" / "adapt"), "emph" (indexes of other clearly stressed words, maybe empty), "why" (a few words, Polish).
Reply with only JSON: {{"<line id>": {{"type": "...", "melody": "...", "phrases": [{{"words": [first, last], "nucleus": i, "end": "...", "pause_after": "..."}}],
"emph": [...], "why": "..."}}, ...}}"""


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


def pl_vowel_pos(word):
    """Letter positions (0..1) of the syllable nuclei of a Polish word ("i" before a vowel is a glide)."""
    w = re.sub(r"[^\wąćęłńóśźż]", "", word.lower())
    nuc = [k for k, c in enumerate(w) if c in VOWELS and not (c == "i" and k + 1 < len(w) and w[k + 1] in VOWELS)]
    return [(k + 0.5) / len(w) for k in nuc] or [0.5]


def f0_sensitive(snd):
    """Pitch for the ACTOR's track, from bench/pitch_track.py, the same tracker the melody sketches on the listening
    page use (owner, 16:59: the LLM infers the target melody from these numbers, so they must match what he sees)."""
    from pitch_track import track
    t, hz, _ = track(snd)
    return t, hz


def clip_span(ln, words):
    """The actor's audio for a line: the cue widened to the forced-aligned words, 0.3 s either side (owner, 17:29: 9 of
    14 ASR cues started after the first word; line 54 lost "They're" and read as "coming for you" = "I'm coming")."""
    if not words:
        return max(0.0, ln["start"] - 0.3), ln["end"] + 0.3
    # the words only (owner, 18:46: line 42's cue end held a sound effect and the next line)
    return max(0.0, words[0][1] - 0.3), words[-1][2] + 0.3


NEIGHBOURS = {}  # id -> (previous cue text, next cue text), filled by the callers from the plan


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def neighbour_free(ln, words):
    """Words the recogniser took from the next or previous cue (line 42 ended in "It was from", the start of line 43;
    its window runs 0.3 s past the cue): trailing words that spell the next cue's beginning, leading words that spell
    the previous cue's end, are dropped."""
    prev_t, next_t = NEIGHBOURS.get(str(ln["id"]), ("", ""))
    nx, pv = [_norm(x) for x in next_t.split()], [_norm(x) for x in prev_t.split()]
    w = list(words)
    for k in range(len(w) - 1, 0, -1):
        tail = [_norm(x[0]) for x in w[k:]]
        if nx and tail == nx[:len(tail)]:
            w = w[:k]
            break
    for k in range(len(w) - 1, 0, -1):
        head = [_norm(x[0]) for x in w[:k]]
        if pv and head == pv[-len(head):]:
            w = w[k:]
            break
    return w


def own_words(vocals, ln, words, med_hz):
    """The line's words without another speaker's voice at its edges (owner, 17:49: line 59 ended in Barbra's
    "John!", a cue the ASR never had; forced alignment stretched Johnny's "here." over it, so the actor's melody got
    her +20 st). Voiced frames more than 12 st above the speaker's median, after the last word's start or
    before the first word's end, are another voice: the words are cut there. Pitch only, so a lower voice after a
    higher one is not caught (a speaker-embedding check would be the full fix)."""
    from prosody_transfer import load
    from pitch_track import track
    if not words:
        return words
    words = neighbour_free(ln, words)
    s0, s1 = clip_span(ln, words)
    t, hz, _ = track(load(vocals, s0, s1 - s0))
    hi = (hz > 0) & (12 * np.log2(np.where(hz > 0, hz, 1.0) / med_hz) > 12)
    runs, k = [], 0
    while k < len(hi):
        if hi[k]:
            e = k
            while e < len(hi) and hi[e]:
                e += 1
            runs.append((s0 + t[k], s0 + t[e - 1]))  # even one frame (59: a lone 381 Hz frame led "John!")
            k = e
        else:
            k += 1
    w = [list(x) for x in words]
    tail = [a_ for a_, b_ in runs if a_ > w[-1][1] + 0.05]
    if tail:
        cut = min(tail) - 0.03
        w = [x for x in w if x[1] < cut]
        w[-1][2] = min(w[-1][2], cut)
    # the last word ends with its voice (line 38: alignment stretched "huh?" over 0.8 s of silence and a noise)
    vt_ = [s0 + t[k] for k in np.where(hz > 0)[0] if s0 + t[k] <= w[-1][2] and not hi[k]]
    if vt_:
        w[-1][2] = max(min(w[-1][2], max(vt_) + 0.08), w[-1][1] + 0.05)
    head = [b_ for a_, b_ in runs if b_ < w[0][2] - 0.05]
    if head:
        cut = max(head) + 0.03
        w = [x for x in w if x[2] > cut]
        w[0][1] = max(w[0][1], cut)
    return [tuple(x) for x in w]


def pl_syllables(word):
    """A Polish word split into written syllables, one per vowel nucleus (as pl_vowel_pos): a single consonant goes
    to the next syllable, of a cluster the first stays ("Bar-ba-ro", "cie-bie")."""
    w = re.sub(r"[^\wąćęłńóśźż]", "", word.lower())
    nuc = [k for k, c in enumerate(w) if c in VOWELS and not (c == "i" and k + 1 < len(w) and w[k + 1] in VOWELS)]
    if len(nuc) <= 1:
        return [w or word]
    cuts = []
    for a_, b_ in zip(nuc, nuc[1:]):
        gap = b_ - a_ - 1
        cuts.append(a_ + 1 + (1 if gap >= 2 else 0))
    pts = [0] + cuts + [len(w)]
    return [w[x:y] for x, y in zip(pts, pts[1:])]


SCORE_PROMPT = """You are a dubbing director adapting an actor's MELODY from English onto the Polish line. Below: the actor's melody simplified to straight segments (time, pitch in semitones against his median,
the word being said), his words with how much he drew each out against a neutral reading, then the Polish syllables
(Edge's neutral reading, its length in seconds) with the director's phrases.
{item}
First write the GUIDELINES of the actor's melody as 3-5 short points about its shape and pace (where it is low, how
slowly or steeply it climbs, where the peak sits, how it drops, what stays level or drawn out), independent of the
English words. Then write the SCORE that applies those guidelines to the Polish syllables: for every Polish syllable
in order [start pitch, end pitch, length factor] - pitch in semitones against the line median (same scale as the
actor), the length factor against Edge's syllable (1 = as Edge, 1.6 = drawn out); each phrase is then scaled to
last as long as the actor's phrase, so the factors only say which syllables take more of that time. Keep the gesture, not the English
timing: a slow climb over the first words climbs slowly over the Polish words that stand there, the peak lands on the
Polish syllable that carries that moment, a drawn-out name is drawn out (its last vowel included: it must stay
audible). Polish stress is on the penultimate syllable.
The director's "melody" says what kind of line it is. "adapt": the actor's tune is a deliberate effect (a taunting
sing-song, a chant, a spooky drawl): follow its shape closely. "own": an ordinary line: keep the actor's energy (where
he peaks, how wide he moves, which word he lifts, where he slows down) but it must sound like natural Polish: the end
tones of the director's phrases win over the English ones (a yes/no question rises at the very end, a statement or a
rhetorical question falls or stays level), and each phrase's nucleus carries its accent. Reply only JSON:
{{"guidelines": ["..."], "score": [[s, e, f], ...]}}"""


def intensity(snd):
    it = snd.to_intensity(minimum_pitch=100, time_step=0.01)
    v = it.values[0]
    return it.xs(), np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def nuclei(ti, iv, t0, t1, voiced, floor, min_prom=2.0, min_gap=0.09):
    """Syllable nuclei (de Jong & Wempe style): voiced intensity peaks above floor, separated by a dip >= min_prom dB."""
    idx = np.where((ti >= t0) & (ti <= t1))[0]
    kept = []
    for k in idx[1:-1]:
        if not (iv[k] >= iv[k - 1] and iv[k] > iv[k + 1] and iv[k] > floor and voiced(ti[k])):
            continue
        if kept:
            dip = iv[kept[-1]:k + 1].min()
            if ti[k] - ti[kept[-1]] < min_gap or min(iv[kept[-1]], iv[k]) - dip < min_prom:
                if iv[k] > iv[kept[-1]]:
                    kept[-1] = k
                continue
        kept.append(k)
    return kept


def syll_spans(ti, iv, peaks, t0, t1):
    """[(start, end, nucleus time)] with boundaries at the intensity minimum between neighbouring nuclei."""
    if not peaks:
        return []
    # outer edges: where the intensity falls 15 dB below the first/last nucleus (not the padded window's edge)
    k0, k1 = peaks[0], peaks[-1]
    while k0 > 0 and ti[k0] > t0 and iv[k0] > iv[peaks[0]] - 15:
        k0 -= 1
    while k1 < len(ti) - 1 and ti[k1] < t1 and iv[k1] > iv[peaks[-1]] - 15:
        k1 += 1
    b = [float(ti[k0])] + [float(ti[a + int(np.argmin(iv[a:c + 1]))]) for a, c in zip(peaks, peaks[1:])] + \
        [float(ti[k1])]
    return [(b[k], b[k + 1], float(ti[p])) for k, p in enumerate(peaks)]


def en_intervals(n, sp, m, se):
    """For n Polish syllables (stressed sp) rendering an English word of m syllables (most prominent se): an interval
    in English syllable coordinates ([k, k+1) = syllable k) per Polish syllable. Stressed lands on stressed; syllables
    before/after share what lies before/after it; with nothing there they share the stressed syllable's edge."""
    iv = [None] * n
    pre, post = sp, n - sp - 1
    a = se + 0.35 if pre and se == 0 else (0.0 if not pre else float(se))
    b = se + 0.65 if post and se == m - 1 else (float(m) if not post else se + 1.0)
    iv[sp] = (a, b)
    lo, hi = (0.0, float(se)) if se else (float(se), a)
    for q in range(pre):
        iv[q] = (lo + (hi - lo) * q / pre, lo + (hi - lo) * (q + 1) / pre)
    lo, hi = (se + 1.0, float(m)) if se < m - 1 else (b, se + 1.0)
    for q in range(post):
        iv[sp + 1 + q] = (lo + (hi - lo) * q / post, lo + (hi - lo) * (q + 1) / post)
    return iv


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


def en_fa(a):
    """(venv/od) Whisper's word edges are off by 0.2-0.3 s (line 52: "Barbara" starts at "bra", the long "BAR" falls
    into "you"); CTC forced alignment of the same words (wav2vec2 base 960h, characters) gives the edges again."""
    import torch
    import torchaudio
    from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H as BUNDLE
    torch.set_num_threads(4)
    model, labels = BUNDLE.get_model().eval(), BUNDLE.get_labels()
    idx = {c: k for k, c in enumerate(labels)}
    plan = {str(ln["id"]): ln for ln in json.load(open(a.plan))["lines"]}
    out = Path(a.out)
    enw = json.load(open(out / "en_words.json"))
    # the neighbours' words are aligned too and then dropped (owner, 21:57: line 5's clip began with "drive back",
    # the end of line 4, and the alignment stretched "We're" over it: 0.6 s, "x4.8", which the agent then
    # carried onto "W domu"); the window reaches 1.2 s into the neighbours so their words have audio to sit on
    order = sorted(plan.values(), key=lambda l_: l_["start"])
    nb = {str(l_["id"]): ((order[k - 1].get("text") or "").split()[-3:] if k else [],
                          (order[k + 1].get("text") or "").split()[:3] if k + 1 < len(order) else [])
          for k, l_ in enumerate(order)}
    res = {}
    for i, words in enw.items():
        ln = plan[i]
        pre, post = nb.get(i, ([], []))
        n_pre = len(pre)
        s0 = max(0.0, ln["start"] - 0.3)
        s0 = max(0.0, (min(s0, words[0][1] - 0.2) if words else s0) - 1.2)
        dur = max(ln["end"] + 0.3, words[-1][2] + 0.4) + 1.2 - s0
        words = [(w, None, None) for w in pre] + list(words) + [(w, None, None) for w in post]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(s0), "-t", str(dur), "-i", a.vocals, "-ac", "1",
                              "-ar", str(BUNDLE.sample_rate), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        wav = torch.from_numpy(np.frombuffer(raw, np.float32).copy())[None]
        with torch.inference_mode():
            em, _ = model(wav)
            em = torch.log_softmax(em, -1)
        clean = [re.sub(r"[^A-Z']", "", w.upper()) for w, _, _ in words]
        keep = [k for k, c in enumerate(clean) if c]
        toks = [idx[c] for k in keep for c in clean[k]]
        ali, sc = torchaudio.functional.forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=0)
        ali, sc = ali[0].tolist(), sc[0].exp().tolist()
        fr = wav.shape[1] / BUNDLE.sample_rate / len(ali)
        # token k of the transcript -> frames: walk the path, a new token starts on a label change from blank/other
        spans, prev = [], 0
        for f_, lab in enumerate(ali):
            if lab != 0 and lab != prev:  # a repeated letter is split by a blank, so prev is 0 there
                spans.append([f_, f_])
            elif lab != 0:
                spans[-1][1] = f_
            prev = lab
        out_w, c = [], 0
        for k, (w, ws, we) in enumerate(words):
            if k not in keep:
                out_w.append((w, ws, we))
                continue
            n = len(clean[k])
            seg = spans[c:c + n]
            c += n
            if len(seg) == n:
                out_w.append((w, round(s0 + seg[0][0] * fr, 3), round(s0 + (seg[-1][1] + 1) * fr, 3)))
            else:
                out_w.append((w, ws, we))
        out_w = out_w[n_pre:len(out_w) - len(post)]
        res[i] = out_w
        print(i, [(w, round(ws_ - s0, 2), round(we_ - s0, 2)) for w, ws_, we_ in out_w], flush=True)
    (out / "en_words_fa.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def final_move(snd, f0_track, tail=0.12):
    """End tone of a line in semitones: median pitch of its last `tail` s of voicing minus the median of the
    preceding 0.35 s (positive = rising end)."""
    t, f = f0_track(snd)
    v = f > 0
    if v.sum() < 8:
        return None
    tv, sv = t[v], 12 * np.log2(f[v])
    ok = np.abs(sv - np.median(sv)) <= 9  # quiet hiss/squeak after the last word (VC) tracked an octave or two up
    tv, sv = tv[ok], sv[ok]
    e = tv[-1]
    a, b = sv[tv > e - tail], sv[(tv <= e - tail) & (tv > e - tail - 0.35)]
    return round(float(np.median(a) - np.median(b)), 1) if len(a) and len(b) else None


def direct(a):
    """(venv/edge) Director pass: per line the Polish intonation plan (sentence type, phrases, nucleus, end tones)
    from an LLM given Polish rules and the actor's measured delivery -> OUT/director.json (editable by hand)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prosody_transfer import load, stats, f0_track
    out = Path(a.out)
    plan = json.load(open(a.plan))
    _ord = sorted(plan["lines"], key=lambda l_: l_["start"])
    NEIGHBOURS.update({str(l_["id"]): ((_ord[k - 1].get("text") or "") if k else "",
                                       (_ord[k + 1].get("text") or "") if k + 1 < len(_ord) else "")
                       for k, l_ in enumerate(_ord)})
    lines = {str(ln["id"]): ln for ln in plan["lines"]}
    enw = json.load(open(out / "en_words_fa.json"))
    items = []
    for i, words in enw.items():
        ln = lines[i]
        words = own_words(a.vocals, ln, words, plan["profiles"][ln["spk"]]["hz"])
        o0, o1 = clip_span(ln, words)
        orig = load(a.vocals, o0, o1 - o0)
        so = stats(orig)
        t, f = f0_track(orig)
        ne = json.loads((out / f"{int(i):04d}-edge-en.json").read_text())
        pl = json.loads((out / f"{int(i):04d}-edge.json").read_text())
        desc = []
        for k, (w, s_, e_) in enumerate(words):
            m = (t >= s_ - o0) & (t <= e_ - o0) & (f > 0)
            p_ = f"{float(np.median(12 * np.log2(f[m])) - so['med']):+.1f}st" if m.sum() >= 3 else "unvoiced"
            r_ = f" x{(e_ - s_) / max(ne[k][2] - ne[k][1], 0.05):.1f}" if len(ne) == len(words) else ""
            desc.append(f"{w}({p_}{r_})")
            if k + 1 < len(words) and words[k + 1][1] - e_ > 0.12:
                desc.append(f"|{words[k + 1][1] - e_:.1f}s|")
        items.append(f"line {i}\n EN: {ln.get('text', '')}\n actor: {' '.join(desc)}; final movement "
                     f"{final_move(orig, f0_track)} st\n PL: " + " ".join(f"{k}:{w}" for k, (w, _, _) in enumerate(pl)))
    r = subprocess.run(a.llm.split(), input=DIRECTOR_PROMPT.format(items="\n".join(items)), capture_output=True,
                       text=True, check=True).stdout
    d = json.loads(re.search(r"\{.*\}", r, re.S)[0])
    d = {re.sub(r"\D", "", k): v for k, v in d.items()}
    if a.melody_merge and (out / "director.json").exists():
        # keep the existing (hand-corrected) plan; lines the new answer marks "melody": "adapt" take the whole new
        # plan (its phrases and end tones are chosen to fit the adapted tune), the rest only get "melody": "own"
        old = json.load(open(out / "director.json"))
        for i, x in old.items():
            if (d.get(i) or {}).get("melody") == "adapt":
                old[i] = d[i]
            else:
                x["melody"] = "own"
        d = old
    elif a.pauses_only and (out / "director.json").exists():
        # keep the existing (hand-corrected) plan, take only the new pauses for phrases with the same words
        old = json.load(open(out / "director.json"))
        for i, x in old.items():
            new = {tuple(ph["words"]): ph.get("pause_after") for ph in (d.get(i) or {}).get("phrases", [])}
            for ph in x["phrases"]:
                if new.get(tuple(ph["words"])):
                    ph["pause_after"] = new[tuple(ph["words"])]
        d = old
    (out / "director.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
    for i in d:
        print(i, d[i].get("type"), [(ph.get("nucleus"), ph.get("end")) for ph in d[i].get("phrases", [])],
              d[i].get("why"))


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


# the scene's emotion per line for corpus retrieval, set by hand from the scene (coordinator's reading, 2026-12-22):
# Johnny bored and sarcastic, Barbra irritated, then mock-spooky teasing, then fear
LINE_EMOTION = {"5": "neutral", "6": "anger", "7": "anger", "10": "sadness", "20": "neutral", "27": "anger",
                "32": "surprised", "38": "happiness", "42": "happiness", "48": "happiness", "52": "happiness",
                "54": "happiness", "57": "fear", "59": "fear"}


def load_edge(out, i):
    """The line's Edge audio, cut before the trailing word when it was spoken with one, with a 90 ms fade-out: the
    vowel runs at full level into the "t" closure, and a 15 ms fade sounded cut off after VC (22:30: fit lines 5, 7,
    20, 27 fell from -17 to -45 dB within 40 ms; a spoken line's end decays over ~0.1 s)."""
    import parselmouth
    from prosody_transfer import load
    snd = load(out / f"{int(i):04d}-edge.mp3")
    cf = out / f"{int(i):04d}-edge.cut"
    if cf.exists():
        # Edge's boundary of the trailing "tak" lies inside the last vowel ("Dobr(a)?" was cut, owner 21:26): cut in
        # the quietest 10 ms within 0.03 s before to 0.12 s after it, the closure of its "t"
        sr_, v_ = snd.sampling_frequency, snd.values[0]
        c0 = float(cf.read_text())
        hop = int(0.005 * sr_)
        cand = [k for k in range(int((c0 - 0.03) * sr_), int((c0 + 0.12) * sr_), hop) if 0 <= k and k + 2 * hop < len(v_)]
        if cand:
            c0 = min(cand, key=lambda k: float(np.mean(v_[k:k + 2 * hop] ** 2))) / sr_ + 0.005
        x = v_[:int(c0 * sr_)].copy()
        n = min(len(x) // 3, int(0.09 * snd.sampling_frequency))
        x[len(x) - n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
        snd = parselmouth.Sound(x, snd.sampling_frequency)
    return snd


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
    _ord = sorted(plan["lines"], key=lambda l_: l_["start"])
    NEIGHBOURS.update({str(l_["id"]): ((_ord[k - 1].get("text") or "") if k else "",
                                       (_ord[k + 1].get("text") or "") if k + 1 < len(_ord) else "")
                       for k, l_ in enumerate(_ord)})
    prof, lines = plan["profiles"], {str(ln["id"]): ln for ln in plan["lines"]}
    enw = json.load(open(out / "en_words.json"))
    enw_fa = json.load(open(out / "en_words_fa.json")) if (out / "en_words_fa.json").exists() else {}
    director = json.load(open(out / "director.json")) if (out / "director.json").exists() else {}
    db_of = lambda x: float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -90.0

    plw = {}
    if os.environ.get("LINES"):  # debugging: rebuild only these lines
        enw = {k: v for k, v in enw.items() if k in os.environ["LINES"].split(",")}
    for i in enw:
        ln = lines[i]
        mp3 = out / f"{int(i):04d}-edge.mp3"
        wb = out / f"{int(i):04d}-edge.json"
        if not wb.exists():
            # Edge ends a sentence in creak and then whispers the last vowel ("północ(y)", "Barbar(o)": loud, but
            # with no pitch to re-tune, so the director's end tone had nothing to sit on); spoken with a trailing
            # " i" the last word stays fully voiced, and the "tak" is cut off at its word boundary (load_edge)
            # (" i" at first: a final "y" glides into it, "północ(y) i" lost the "y" at the cut; "tak" starts with
            # a stop, a clean edge)
            ws = asyncio.run(edge_words(ln["say"].rstrip(" .!?") + " tak", ln["voice"], mp3))
            if len(ws) >= 2 and ws[-1][0].strip(".,") == "tak":
                cut = ws[-1][1]
                ws = ws[:-1]
                ws[-1] = (ws[-1][0], ws[-1][1], min(ws[-1][2], cut))
                (out / f"{int(i):04d}-edge.cut").write_text(f"{cut:.3f}")
            wb.write_text(json.dumps(ws, ensure_ascii=False))
        plw[i] = json.loads(wb.read_text())

    ene = {}  # neutral English Edge rendering of the actor's words: the baseline "acting" is measured against
    for i in enw:
        mp3 = out / f"{int(i):04d}-edge-en.mp3"
        wb = out / f"{int(i):04d}-edge-en.json"
        if not wb.exists():
            v = "en-US-JennyNeural" if "Zofia" in lines[i]["voice"] else "en-US-GuyNeural"
            wb.write_text(json.dumps(asyncio.run(edge_words(" ".join(w for w, _, _ in enw[i]), v, mp3)),
                                     ensure_ascii=False))
        ene[i] = json.loads(wb.read_text())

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
        words_i = own_words(a.vocals, ln, enw_fa.get(i) or enw[i], p["hz"])
        o0, o1 = clip_span(ln, words_i)
        orig = load(a.vocals, o0, o1 - o0)
        # forced-aligned edges when there (Whisper's are off by 0.2-0.3 s); same words, same indices
        orig_words = [(w, s - o0, e - o0) for w, s, e in words_i]
        tts = load_edge(out, i)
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
        tx_hop = int(0.01 * sr)
        tthr = stt["db"] - 25

        def tts_silence(pe, s_):
            """The silent stretch (10 ms frames under Edge's level - 25 dB) around a word boundary: [start, end] s."""
            fr = lambda t: db_of(x[int(t * sr):int(t * sr) + tx_hop]) < tthr
            c = (pe + s_) / 2
            if not fr(c):
                for d_ in np.arange(0.01, 0.2, 0.01):
                    if fr(c + d_):
                        c += d_
                        break
                    if c - d_ > 0 and fr(c - d_):
                        c -= d_
                        break
                else:
                    return c, c
            q0 = q1 = c
            while q0 > 0.01 and fr(q0 - 0.01):
                q0 -= 0.01
            while q1 < len(x) / sr - 0.02 and fr(q1 + 0.01):
                q1 += 0.01
            return q0, q1 + 0.01
        words2, shift_t, pieces, last = [], 0.0, [], 0
        # the director's pause between phrases (owner, 15:11: "Idą po ciebie, Barbaro" wants a shorter pause before
        # the name) overrides the actor's silence there
        PAUSE = {"none": 0.0, "short": 0.04, "normal": 0.3, "long": 0.6}  # silence, s (short: was 0.12, ~ what Edge had)
        dpause = {int(ph["words"][1]): PAUSE[ph["pause_after"]] for ph in (director.get(i) or {}).get("phrases", [])
                  if ph.get("pause_after") in PAUSE}
        for k, (w, s_, e_) in enumerate(plw[i]):
            if k:
                pe = plw[i][k - 1][2]
                g_pl = max(s_ - pe, 0.0)
                jp, jc = (al[k - 1] if k - 1 < len(al) else None), (al[k] if k < len(al) else None)
                paired = jp is not None and jc is not None and jc > jp and jc < len(orig_words)
                if (k - 1) in dpause:
                    # the director's pause is set on the REAL silence in Edge's audio around the boundary (Edge's
                    # word boundaries hold part of it: "short" first came out longer than before)
                    q0, q1 = tts_silence(pe, s_)
                    target, have = dpause[k - 1], q1 - q0
                    cut = int(((q0 + q1) / 2) * sr)
                    if target > have + 0.03:
                        pieces += [x[last:cut], np.zeros(int((target - have) * sr))]
                        last = cut
                        shift_t += target - have
                    elif target < have - 0.03:
                        rm = have - target
                        pieces.append(x[last:cut - int(rm * sr / 2)])
                        last = cut + int(rm * sr / 2)
                        shift_t -= rm
                elif paired:
                    # the actor's pause, set on the REAL silence in Edge's audio (owner, 18:46, line 7: Edge's 0.25 s
                    # comma pause after "Myślisz," stayed although the actor pauses 0.08 s: Edge's word edges said
                    # 0.2 s and the old rule only cut gaps over 0.15 s down to the actor's +0.1)
                    target = min(silence(orig_words[jp][2], orig_words[jc][1]), 0.8)
                    q0, q1 = tts_silence(pe, s_)
                    have = q1 - q0
                    cut = int(((q0 + q1) / 2) * sr) if have > 0 else int((pe + g_pl / 2) * sr)
                    if target > have + 0.08:
                        pieces += [x[last:cut], np.zeros(int((target - have) * sr))]
                        last = cut
                        shift_t += target - have
                    elif target < have - 0.05:
                        rm = have - max(target, 0.03)
                        pieces.append(x[last:cut - int(rm * sr / 2)])
                        last = cut + int(rm * sr / 2)
                        shift_t -= rm
                else:
                    # no director pause and no actor counterpart (line 7: "że" has no English word, so Edge's comma
                    # pause after "Myślisz," stayed 0.25 s): no pause nobody asked for, at most 0.04 s
                    q0, q1 = tts_silence(pe, s_)
                    have = q1 - q0
                    if have > 0.09:
                        cut = int(((q0 + q1) / 2) * sr)
                        rm = have - 0.04
                        pieces.append(x[last:cut - int(rm * sr / 2)])
                        last = cut + int(rm * sr / 2)
                        shift_t -= rm
            words2.append((w, s_ + shift_t, e_ + shift_t))
        pieces.append(x[last:])
        tts2 = parselmouth.Sound(np.concatenate(pieces), sr)
        if os.environ.get("DIRM_DEBUG"):
            tts2.save(str(out / f"{int(i):04d}-tts2.wav"), "WAV")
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
        to_, fo_ = f0_sensitive(orig)
        # nothing outside the line's own words (another speaker's voice in the margins, line 59)
        fo_ = np.where((to_ > words_i[-1][2] - o0 + 0.03) | (to_ < words_i[0][1] - o0 - 0.03), 0.0, fo_)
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

        # "syll" (owner, 11:33: carry the KIND of intonation, not the time course: which words the actor stresses and
        # how the melody moves on them; "Barbaro" must be longer than two-syllable "Barbra" in the same style).
        # Syllables on both sides (intensity nuclei); per paired word the actor's most prominent syllable maps onto the
        # Polish stressed (penultimate) one, the syllables around it onto those around it. Each Polish syllable takes
        # the pitch movement of its English part and the English syllable's length relative to the actor's line
        # (so three long syllables last longer than two), one tempo factor per syllable; the line is then fitted
        # towards the cue length (0.8-1.1x).
        if en_c is not None and pl_c is not None:
            if i in enw_fa:  # forced-aligned word edges (Whisper's are off by 0.2-0.3 s)
                orig_words = [(w, s_ - o0, e_ - o0) for w, s_, e_ in words_i]
            ti_o, iv_o = intensity(orig)
            vo = lambda t: bool(np.interp(t, to_, (fo_ > 0).astype(float)) > 0.5)
            t_end = min(orig_words[-1][2] + 0.4, orig.xmax)
            pk = nuclei(ti_o, iv_o, orig_words[0][1] - 0.1, t_end, vo, float(np.percentile(iv_o, 90)) - 25)
            en_syl = syll_spans(ti_o, iv_o, pk, max(orig_words[0][1] - 0.1, 0), t_end)
            starts = [s_ for _, s_, _ in orig_words]
            by_w = [[] for _ in orig_words]
            for sy in en_syl:
                by_w[max(0, int(np.searchsorted(starts, sy[2] + 0.02)) - 1)].append(sy)
            for j, (w, s_, e_) in enumerate(orig_words):
                if not by_w[j]:
                    by_w[j] = [(s_, max(e_, s_ + 0.08), (s_ + e_) / 2)]
            p_of = lambda t: float(np.interp(t, to_, en_c))
            i_of = lambda t: float(np.interp(t, ti_o, iv_o))
            all_d = np.array([e_ - s_ for ws in by_w for s_, e_, _ in ws])
            all_p = np.array([p_of(n_) for ws in by_w for _, _, n_ in ws])
            all_i = np.array([i_of(n_) for ws in by_w for _, _, n_ in ws])
            z = lambda x, arr: (x - arr.mean()) / (arr.std() + 1e-6)
            # neutral English: word durations and pitch (relative to its line) at relative positions in each word
            tne = load(out / f"{int(i):04d}-edge-en.mp3")
            tn_, fn_ = f0_track(tne)
            ne_c = smooth_contour(tn_, fn_, stats(tne)["med"])
            nw = ene[i] if len(ene[i]) == len(orig_words) else None
            # actor's word length = forced-aligned span (tight on both ends), the last word ends with its last syllable
            act_d = [e_ - s_ for _, s_, e_ in orig_words]
            act_d[-1] = min(act_d[-1], by_w[-1][-1][1] - orig_words[-1][1])
            if nw:
                rho = np.array([max(ad, 0.03) / max(e_ - s_, 0.05) for ad, (_, s_, e_) in zip(act_d, nw)])
                # short function words carry little and their edges are least reliable: pulled towards 1
                wts = np.array([min(1.0, (e_ - s_) / 0.2) for _, s_, e_ in nw])
                rho = rho ** wts
                print("RHO", i, [(w, round(float(r_), 2)) for (w, _, _), r_ in zip(orig_words, rho)], file=sys.stderr)
                slow = float(np.median(rho))  # the actor's tempo against a neutral reading
                rho = rho / slow
            else:
                rho, slow = np.ones(len(orig_words)), 1.0
            n_of = lambda j, q: (float(np.interp(nw[j][1] + q * (nw[j][2] - nw[j][1]), tn_, ne_c))
                                 if nw and ne_c is not None else 0.0)

            ti_p, iv_p = intensity(tts2)
            vp = lambda t: bool(np.interp(t, tp_, (fp_ > 0).astype(float)) > 0.5)
            fl_p = float(np.percentile(iv_p, 90)) - 25
            pl_syl = []  # per Polish word: [(s, e)]
            for w, s_, e_ in words2:
                want = pl_vowel_pos(w)
                pkp = nuclei(ti_p, iv_p, s_, e_, vp, fl_p, min_prom=1.5, min_gap=0.07)
                nt = [float(ti_p[k]) for k in pkp] if len(pkp) == len(want) else [s_ + (e_ - s_) * q for q in want]
                b = [s_] + [(x + y) / 2 for x, y in zip(nt, nt[1:])] + [e_]
                pl_syl.append([(b[k], b[k + 1]) for k in range(len(nt))])

            # groups: consecutive Polish words rendering the same English word ("po ciebie" <- "you") act as one word
            groups, k = [], 0
            while k < len(words2):
                j = al[k] if k < len(al) and al[k] is not None and al[k] < len(orig_words) else None
                k2 = k + 1
                while j is not None and k2 < len(words2) and k2 < len(al) and al[k2] == j:
                    k2 += 1
                groups.append((list(range(k, k2)), j))
                k = k2
            targets, dtargets, fac, dbt, dbg = [], [], [], [], []
            for ks, j in groups:
                P = [sy for k in ks for sy in pl_syl[k]]
                if j is None:
                    fac += [(s_, e_, 1.0) for s_, e_ in P]
                    continue
                E = by_w[j]
                prom = [z(e_ - s_, all_d) + z(p_of(n_), all_p) + z(i_of(n_), all_i) for s_, e_, n_ in E]
                se, sp = int(np.argmax(prom)), (len(P) - 2 if len(P) >= 2 else 0)
                # syllable rate: the English word's mean syllable length relative to the actor's line, given to the
                # Polish word relative to Edge's line ("Barbra" drawn out -> "Barbaro" drawn out, three syllables long)
                # how much longer than a neutral reading the actor made the word (relative to the line), given to
                # the Polish word on top of Edge's neutral Polish reading
                d_en_w, d_pl_w = E[-1][1] - E[0][0], P[-1][1] - P[0][0]
                f_word = float(np.clip(rho[j], 0.75, 1.7))
                to_t = lambda x: E[min(int(x), len(E) - 1)][0] + (x - min(int(x), len(E) - 1)) * \
                    (E[min(int(x), len(E) - 1)][1] - E[min(int(x), len(E) - 1)][0])
                for (ps, pe), (xa, xb) in zip(P, en_intervals(len(P), sp, len(E), se)):
                    for q in (0.2, 0.5, 0.8):
                        x_ = xa + q * (xb - xa)
                        ta = to_t(x_)
                        targets.append((ps + q * (pe - ps), p_of(ta)))
                        # acting = actor minus neutral English at the same place of the word; Edge Polish's own pitch
                        # at the Polish place is the base it is added to
                        dtargets.append((ps + q * (pe - ps), p_of(ta) - n_of(j, x_ / len(E))))
                    ke = min(int((xa + xb) / 2), len(E) - 1)
                    f_ = f_word
                    if (ps, pe) == P[sp] and len(E) > 1 and len(P) > 1:  # the actor drew out the stressed syllable
                        f_ *= float(np.clip(((E[se][1] - E[se][0]) / (d_en_w / len(E))) /
                                            max((pe - ps) / (d_pl_w / len(P)), 0.2), 0.8, 1.35))
                    fac.append((ps, pe, f_))
                    dbt.append(((ps + pe) / 2, (i_of(E[ke][2]) - float(np.median(all_i))) -
                                (float(np.interp((ps + pe) / 2, ti_p, iv_p)) - float(np.median(iv_p)))))
                dbg.append((" ".join(words2[k][0] for k in ks), orig_words[j][0], len(P), sp, len(E), se,
                            [round(f_, 2) for _, _, f_ in fac[-len(P):]]))
            fac.sort()
            speech = sum((e_ - s_) * f_ for s_, e_, f_ in fac)
            gaps = (words2[-1][2] - words2[0][1]) - sum(e_ - s_ for s_, e_, _ in fac)
            # whole line: the actor's tempo against neutral (slow taunting stays slow), but no longer than the room
            # until the next line starts (or the cue + 0.5 s for the last one)
            nxt = [l_["start"] for l_ in plan["lines"] if l_["start"] > ln["start"] + 0.05]
            room = (min(nxt) - ln["start"]) if nxt else (ln["end"] - ln["start"] + 0.5)
            g = float(np.clip(slow, 0.8, 1.4))
            g = float(np.clip(min(g, (room - 0.1) / max(speech + gaps, 0.1)), 0.75, 1.4))
            sdur, prev_e = [], 0.0
            for s_, e_, f_ in fac:
                if s_ - prev_e > 0.03:
                    sdur += [(prev_e + 0.005, min(g, 1.0)), (s_ - 0.005, min(g, 1.0))]
                F = float(np.clip(f_ * g, 0.6, 1.8))
                sdur += [(s_ + 0.004, F), (e_ - 0.004, F)]
                prev_e = e_
            sdur += [(prev_e + 0.005, min(g, 1.0)), (tts2.xmax, min(g, 1.0))]
            sdur.sort()
            targets.sort()
            TT, TV = [t_ for t_, _ in targets], [v_ for _, v_ in targets]

            def syll_fn(t, hz):
                st = 12 * np.log2(hz)
                en_rel = float(np.interp(t, TT, TV)) if TT else 0.0
                wiggle = st - float(np.interp(t, tp_, pl_c))
                return 2 ** ((stt["med"] + shift + a.amount * float(np.clip(en_rel, -8, 10)) + 0.4 * wiggle) / 12)
            dtargets.sort()
            DT, DV = [t_ for t_, _ in dtargets], [v_ for _, v_ in dtargets]

            def delta_fn(t, hz):
                d_ = float(np.clip(np.interp(t, DT, DV), -6, 8)) if DT else 0.0
                return 2 ** ((12 * np.log2(hz) + shift + a.amount * d_) / 12)
            for name, fn in (("syll", syll_fn), ("sylld", delta_fn)):
                snd = resynth_full(tts2, fn, sdur)
                if dbt:  # loudness per syllable at half strength, moved into the output's time by the duration tier
                    grid = np.arange(0, tts2.xmax, 0.001)
                    tmap = np.concatenate([[0], np.cumsum(np.interp(grid, [t_ for t_, _ in sdur],
                                                                     [f_ for _, f_ in sdur]) * 0.001)])[:-1]
                    ct = np.interp([c for c, _ in sorted(dbt)], grid, tmap)
                    cv = [0.5 * float(np.clip(v_, -6, 6)) for _, v_ in sorted(dbt)]
                    tt = np.arange(len(snd.values[0])) / snd.sampling_frequency
                    snd = parselmouth.Sound(snd.values[0] * 10 ** (np.interp(tt, ct, cv) / 20), snd.sampling_frequency)
                save(snd, out / f"{int(i):04d}-{name}.wav", gain)
            print("SYL", i, round(g, 2), dbg, file=sys.stderr)

        # "mono" variants (owner, 11:59: syllable stretching overdid speed and drawl; "Barbaro" kept Edge's falling end
        # while the actor's "Barbra" is level; wants a flat "reportage" reading with the original intonation added
        # where it belongs, and intonation that follows reordered words). Base: Edge flattened to a monotone (only its
        # jitter under ~40 ms kept, 50 %). Rhythm: the "timing" rhythm (actor's pauses, per-word 0.9-1.2x, constant
        # inside a word), the line squeezed at most to 0.92x of Edge's, never slowed.
        if en_c is not None and pl_c is not None:
            def jitter(tt_, ff_):
                v = ff_ > 0
                if v.sum() < 5:
                    return lambda t, st: 0.0
                y = np.interp(tt_, tt_[v], 12 * np.log2(ff_[v]))
                sm = np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")
                return lambda t, st: st - float(np.interp(t, tt_, sm))
            jit = jitter(tp_, fp_)
            pl_span = words2[-1][2] - words2[0][1] if words2 else tts2.xmax
            g = float(np.clip((ln["end"] - ln["start"]) / max(pl_span, 0.1), 0.92, 1.0))
            mdur, prev_e = [], 0.0
            for (t0_, f_), (t1_, _) in zip(durs[::2], durs[1::2]):
                if t0_ - prev_e > 0.04:
                    mdur += [(prev_e + 0.01, g), (t0_ - 0.01, g)]
                fw = float(np.clip(f_, 0.9, 1.2)) * g
                mdur += [(t0_, fw), (t1_, fw)]
                prev_e = t1_
            mdur += [(prev_e + 0.01, g), (tts2.xmax, g)]
            mdur.sort()
            base = stt["med"] + shift

            # "mword": every Polish word carries its English word's own pitch movement (actor, relative to the line),
            # the English peak on the Polish stressed syllable; so a reordered word takes its melody with it. Words
            # without a pair are interpolated from their neighbours.
            wt = []
            for k, (w, s_, e_) in enumerate(words2):
                j = al[k] if k < len(al) else None
                if j is None or j >= len(orig_words):
                    continue
                a0, a1 = orig_words[j][1], orig_words[j][2]
                xs = np.linspace(0, 1, 21)
                ev = np.interp(a0 + xs * (a1 - a0), to_, en_c)
                vo_ = np.interp(a0 + xs * (a1 - a0), to_, (fo_ > 0).astype(float)) > 0.5
                if vo_.sum() < 2:
                    continue
                pkx = float(xs[int(np.argmax(np.where(vo_, ev, -99)))]) if np.ptp(ev[vo_]) >= 1.5 else None
                q = stress_pos(w)
                for x_ in np.linspace(0.05, 0.95, 10):
                    xe = float(np.interp(x_, [0, q, 1], [0, pkx, 1])) if pkx is not None and 0.05 < q < 0.95 else x_
                    wt.append((s_ + x_ * (e_ - s_), float(np.interp(a0 + xe * (a1 - a0), to_, en_c))))
            wt.sort()
            if wt:
                WT = np.array([t_ for t_, _ in wt])
                WV = np.convolve(np.pad([v_ for _, v_ in wt], 2, mode="edge"), np.ones(5) / 5, mode="valid")

                def mword(t, hz):
                    return 2 ** ((base + a.amount * float(np.clip(np.interp(t, WT, WV), -8, 10)) +
                                  0.5 * jit(t, 12 * np.log2(hz))) / 12)
                save(resynth_full(tts2, mword, mdur), out / f"{int(i):04d}-mword.wav", gain)


            # "dir" / "dira" (owner, 13:24: the copied English contour gives Polish lines wrong tunes: "Dobra?" without
            # the rising question, "...nie robiłbyś tego" with a question-like end; wants a director's control over
            # intonation). The director plan (director.json, LLM with Polish rules, editable by hand) gives per phrase
            # the nucleus word and the end tone; rendered as a template on the monotone base: mild declination, an
            # accent on the nucleus' stressed syllable (+3 st, +2 for other stressed words), the end tone from the
            # last word's stressed syllable: fall to -3, rise from -1 to +5, level low (-1), cont up to +2.
            # "dira": + the actor's per-word melody (as "mword") at 50 %, faded out on each phrase's last word, where
            # the director decides.
            dplan = director.get(i)
            if dplan and words2:
                tg = np.arange(0, tts2.xmax, 0.005)
                tmpl = np.zeros_like(tg)
                own = np.zeros_like(tg)  # 1 where the director's end tone owns the pitch
                sty = lambda k: words2[k][1] + stress_pos(words2[k][0]) * (words2[k][2] - words2[k][1])
                amp = 1.5 if dplan.get("type") == "exclamation" else 1.0
                for k in dplan.get("emph") or []:
                    if 0 <= k < len(words2):
                        tmpl += 2 * amp * np.exp(-0.5 * ((tg - sty(k)) / 0.08) ** 2)
                for ph in dplan.get("phrases") or []:
                    k0, k1 = [min(max(int(x), 0), len(words2) - 1) for x in ph["words"]]
                    t0, t1 = words2[k0][1], words2[k1][2]
                    m = (tg >= t0) & (tg <= t1 + 0.05)
                    tmpl[m] += np.interp(tg[m], [t0, t1], [1.0, -1.0])
                    nk = min(max(int(ph.get("nucleus", k1)), k0), k1)
                    end = ph.get("end", "fall")
                    # the end tone runs to the last VOICED moment of the phrase (Edge's word boundary includes the
                    # silence after it: the movement fell into silence), from the last word's stressed syllable (from
                    # its start in a one-syllable word)
                    # (voicing may also run past Edge's boundary: search up to the next word)
                    nx_ = words2[k1 + 1][1] if k1 + 1 < len(words2) else tts2.xmax
                    vm = (tp_ >= words2[k1][1]) & (tp_ <= nx_) & (fp_ > 0)
                    t1 = float(tp_[vm][-1]) if vm.any() else t1
                    ts = sty(k1) if len(pl_vowel_pos(words2[k1][0])) > 1 else words2[k1][1]
                    ts = min(ts, t1 - 0.08)
                    if not (nk == k1 and end in ("rise", "level")):
                        tmpl += 3 * amp * np.exp(-0.5 * ((tg - sty(nk)) / 0.09) ** 2)
                    e_ = (tg >= ts) & (tg <= t1 + 0.05)
                    tgt = {"fall": (None, -3.0), "rise": (-1.0, 5.0), "level": (-1.0, -1.0), "cont": (None, 2.0)}[end]
                    if e_.any():
                        v0 = tgt[0] if tgt[0] is not None else float(tmpl[e_][0])
                        tmpl[e_] = np.interp(tg[e_], [ts, t1], [v0, tgt[1]])
                        tmpl[(tg > t1 + 0.05) & (tg < nx_)] = tgt[1]  # hold the end tone into the silence after it
                    own[(tg >= words2[k1][1]) & (tg < nx_)] = 1.0
                tmpl = np.convolve(np.pad(tmpl, 6, mode="edge"), np.ones(13) / 13, mode="valid")
                act = np.interp(tg, WT, WV) if wt else np.zeros_like(tg)
                act = (act - float(np.median(act))) * (1 - np.convolve(np.pad(own, 10, mode="edge"),
                                                                        np.ones(21) / 21, mode="valid"))
                for name, curve in (("dir", tmpl), ("dira", tmpl + 0.5 * act)):
                    def dfn(t, hz, c=curve):
                        return 2 ** ((base + float(np.clip(np.interp(t, tg, c), -8, 10)) +
                                      0.5 * jit(t, 12 * np.log2(hz))) / 12)
                    save(resynth_full(tts2, dfn, mdur), out / f"{int(i):04d}-{name}.wav", gain)

            # "neu" / "dirn" (owner, 14:05: the truly flat mono sounds robotic, "like a Mii"; it removed the life inside
            # syllables too). Neutral base: only Edge's SLOW trend (declination, its final fall/rise; ~0.4 s window) is
            # removed, the movement within and between syllables stays whole. "dirn": the director's template on it.
            vv_ = fp_ > 0
            if vv_.sum() > 10:
                yv = np.interp(tp_, tp_[vv_], 12 * np.log2(fp_[vv_]))
                # slow trend = a straight line per stretch of speech between pauses (> 0.15 s): removes declination
                # and the overall level of each stretch only; a 0.4 s moving average also ate half of the movement
                # inside syllables (prosogram: glides 12 % -> 6 %)
                slow_ = np.empty_like(yv)
                idx_v = np.where(vv_)[0]
                cuts = np.where(np.diff(tp_[idx_v]) > 0.15)[0]
                bounds = [0] + list(idx_v[cuts + 1]) + [len(tp_)]
                for a_, b_ in zip(bounds, bounds[1:]):
                    m_ = vv_[a_:b_]
                    if m_.sum() >= 3:
                        c_ = np.polyfit(tp_[a_:b_][m_], yv[a_:b_][m_], 1)
                        slow_[a_:b_] = np.polyval(c_, tp_[a_:b_])
                    else:
                        slow_[a_:b_] = float(np.median(yv[vv_]))
                neu = lambda t, st: st - float(np.interp(t, tp_, slow_))
                save(resynth_full(tts2, lambda t, hz: 2 ** ((base + neu(t, 12 * np.log2(hz))) / 12), mdur),
                     out / f"{int(i):04d}-neu.wav", gain)
                if dplan and words2:
                    # on each phrase's last word (where the director sets the end tone) Edge's own syllable movement
                    # (its statement-final drop on the last syllable) is kept at 30 % only
                    own_s = np.convolve(np.pad(own, 10, mode="edge"), np.ones(21) / 21, mode="valid")

                    def dn(t, hz):
                        k_ = 1 - 0.7 * float(np.interp(t, tg, own_s))
                        return 2 ** ((base + float(np.clip(np.interp(t, tg, tmpl), -8, 10)) +
                                      k_ * neu(t, 12 * np.log2(hz))) / 12)
                    save(resynth_full(tts2, dn, mdur), out / f"{int(i):04d}-dirn.wav", gain)

                # (owner, 14:48: "neu" is not neutral enough.) Split what is left after the phrase trend into the
                # syllable LEVEL (0.15 s moving average: high/low steps, the statement-final drop) and the movement
                # INSIDE syllables (the rest, the life of the voice); the levels are squeezed to 50 % / 25 %, the
                # inside movement stays whole. "dirn25": the director's template on the 25 % base.
                res_ = yv - slow_
                # level = the mean over each syllable nucleus (prosogram spans), constant inside the nucleus and
                # bridged linearly across consonants (a 0.15 s moving average also ate the glides: 12 % -> 4 %)
                from prosogram import stylize as _sty
                sy_ = _sty(tts2)[0]
                lvl_ = np.zeros_like(res_)
                if sy_:
                    kt, kv = [], []
                    for x0_, x1_, *_ in sy_:
                        mm = (tp_ >= x0_) & (tp_ <= x1_) & vv_
                        if mm.any():
                            mv = float(np.mean(res_[mm]))
                            kt += [x0_, x1_ + 1e-3]
                            kv += [mv, mv]
                    if kt:
                        lvl_ = np.interp(tp_, kt, kv)
                        lvl_ = np.convolve(np.pad(lvl_, 2, mode="edge"), np.ones(5) / 5, mode="valid")
                # ... except on the last syllable before a pause (> 0.15 s) or the end: Edge's statement-final drop
                # lives INSIDE that syllable (pre-VC end tone still -4 st at 25 %), so there it is squeezed to 30 % too
                fin_ = np.ones_like(res_)
                if sy_:
                    for q_, (x0_, x1_, *_) in enumerate(sy_):
                        nxt_ = sy_[q_ + 1][0] if q_ + 1 < len(sy_) else tts2.xmax
                        gap_ = (tp_ > x1_) & (tp_ < nxt_) & vv_
                        if nxt_ - x1_ > 0.15 and not (gap_.sum() * 0.01 > nxt_ - x1_ - 0.15):
                            fin_[(tp_ >= x0_ - 0.03) & (tp_ <= nxt_)] = 0.3
                    fin_ = np.convolve(np.pad(fin_, 3, mode="edge"), np.ones(7) / 7, mode="valid")
                for kk in (50, 25):
                    def nk_(t, hz, kk=kk):
                        r_ = 12 * np.log2(hz) - float(np.interp(t, tp_, slow_))
                        l_ = float(np.interp(t, tp_, lvl_))
                        return float(np.interp(t, tp_, fin_)) * (r_ - l_) + kk / 100 * l_
                    save(resynth_full(tts2, lambda t, hz, f=nk_: 2 ** ((base + f(t, hz)) / 12), mdur),
                         out / f"{int(i):04d}-neu{kk}.wav", gain)
                    if kk == 25 and dplan and words2:
                        def dn25(t, hz, f=nk_):
                            return 2 ** ((base + float(np.clip(np.interp(t, tg, tmpl), -8, 10)) + f(t, hz)) / 12)
                        save(resynth_full(tts2, dn25, mdur), out / f"{int(i):04d}-dirn25.wav", gain)
                        # "dir25x" (owner, 15:09: the director sounds stiff, little modulation next to "rytm +
                        # wzorzec"): the same with the template's accents and end tones 1.8x stronger
                        def dx25(t, hz, f=nk_):
                            return 2 ** ((base + float(np.clip(1.8 * np.interp(t, tg, tmpl), -10, 12)) + f(t, hz)) / 12)
                        save(resynth_full(tts2, dx25, mdur), out / f"{int(i):04d}-dir25x.wav", gain)

                # "dirm25" (owner, 15:30: "not reproduce, ADAPT to the target language"): where the director marks
                # the actor's melody as a deliberate effect ("melody": "adapt", e.g. the taunting "They're coming to
                # get you, Barbara"), the actor's tune is adapted onto the Polish syllables: per director phrase, the
                # n-th of N Polish syllables takes the actor's (150 ms smoothed) pitch at (n + 0.5) / N of the
                # matching English words' span, as one level per syllable (a staircase, not a time-warped curve),
                # at 80 %; the director's accents are dropped there (the tune carries them), its end tones stay
                # (from the level the tune reaches). Words may be longer as the actor drew them out (up to 1.5x).
                # Other lines: identical to "dirn25".
                if dplan and words2 and dplan.get("melody") == "adapt" and en_c is not None:
                    # v2 (owner, 15:48, drawing: the actor climbs SLOWLY over "They're coming to get you" and speeds
                    # up, peak at "you", Barbra level; ours was flat with a spike on "ciebie", even tempo and a gap
                    # inside "Barbaro"). Polish syllables from the spelling (intensity nuclei found 3 of 5 in "Idą po
                    # ciebie"); the n-th of N maps onto the actor's syllables of the phrase at the same ordinal place
                    # (forced-aligned words, intensity nuclei); pitch is interpolated LINEARLY between syllable
                    # centres (a ramp, not steps); each syllable's length follows the actor's syllable there
                    # (relative to his mean in the phrase), stretching only voiced audio (a stretched stop closure
                    # was the gap in "Barbaro").
                    pc_, pv_, sd_ = [], [], []  # Polish syllable centre, pitch, (start, end, factor)
                    for ph in dplan.get("phrases") or []:
                        k0, k1 = [min(max(int(x), 0), len(words2) - 1) for x in ph["words"]]
                        js = [al[k] for k in range(k0, k1 + 1) if k < len(al) and al[k] is not None
                              and al[k] < len(orig_words)]
                        if not js:
                            continue
                        ea_, eb_ = orig_words[min(js)][1], orig_words[max(js)][2]
                        es_ = [sy for sy in en_syl if ea_ - 0.05 <= sy[2] <= eb_ + 0.05] or [(ea_, eb_, (ea_ + eb_) / 2)]
                        md_ = float(np.mean([e - s for s, e, _ in es_]))
                        pls = []
                        for k in range(k0, k1 + 1):
                            w, s_, e_ = words2[k]
                            ps_ = pl_vowel_pos(w)
                            cs = [s_ + q * (e_ - s_) for q in ps_]
                            bd = [s_] + [(x + y) / 2 for x, y in zip(cs, cs[1:])] + [e_]
                            pls += [(c, bd[q], bd[q + 1]) for q, c in enumerate(cs)]
                        N_, M_ = len(pls), len(es_)
                        mp_ = float(np.mean([e - s for _, s, e in pls]))
                        for n_, (c, s0_, s1_) in enumerate(pls):
                            u = (n_ + 0.5) / N_ * M_ - 0.5
                            q0 = int(np.clip(np.floor(u), 0, M_ - 1))
                            q1 = min(q0 + 1, M_ - 1)
                            fr = float(np.clip(u - q0, 0, 1))
                            ptc = lambda sy: float(np.median(en_c[(to_ >= sy[2] - 0.04) & (to_ <= sy[2] + 0.04)])) \
                                if ((to_ >= sy[2] - 0.04) & (to_ <= sy[2] + 0.04)).any() else float(np.interp(sy[2], to_, en_c))
                            pc_.append(c)
                            pv_.append(0.8 * ((1 - fr) * ptc(es_[q0]) + fr * ptc(es_[q1])))
                            d_en = (1 - fr) * (es_[q0][1] - es_[q0][0]) + fr * (es_[q1][1] - es_[q1][0])
                            sd_.append((s0_, s1_, float(np.clip(((d_en / md_) / ((s1_ - s0_) / mp_)) ** 0.7,
                                                                0.75, 1.6))))
                    if pc_:
                        mel = np.interp(tg, pc_, pv_)
                        mel -= float(np.median(mel))
                        curve = mel.copy()
                        k_ = 0
                        while k_ < len(own):  # each phrase-final word: the director's end movement added
                            if own[k_] > 0.5:
                                e2 = k_
                                while e2 < len(own) and own[e2] > 0.5:
                                    e2 += 1
                                # (owner, 16:13: the actor's "Barbra" stays level, ours fell: in an adapted tune the
                                # actor's end stays; the director's end only where Polish grammar needs it, the rise of
                                # a yes/no question)
                                if dplan.get("type") == "yesno":
                                    curve[k_:e2] = mel[k_:e2] + tmpl[k_:e2] - tmpl[k_]
                                k_ = e2
                            else:
                                k_ += 1
                        curve = np.convolve(np.pad(curve, 3, mode="edge"), np.ones(7) / 7, mode="valid")
                        if os.environ.get("DIRM_DEBUG"):
                            print("DIRM", i, [round(v, 1) for v in pv_], [round(f, 2) for *_, f in sd_],
                                  file=sys.stderr)
                        # the actor's own tempo for the line (he says it in 2.35 s, Edge Polish in 1.65 s: the same
                        # climb crammed into less time sounded "medium tempo"), up to 1.4x; pauses not stretched
                        sp_en = orig_words[-1][2] - orig_words[0][1]
                        sp_pl = words2[-1][2] - words2[0][1]
                        vf_ = [ff * (sl - s0) for s0, sl, ff in sd_]
                        cur = sum(vf_) / max(sum(sl - s0 for s0, sl, _ in sd_), 0.1)
                        g_a = 1.0  # the actor-tempo stretch (up to 1.4x) weakened the ramp after VC (peak +4.7 -> +2.3); off
                        _g_a_actor = float(np.clip(sp_en / max(sp_pl * cur, 0.1), 0.9, 1.4))
                        # duration tier every 10 ms: the syllable's factor on voiced frames, at most 1 elsewhere
                        mdur_a = []
                        for t in np.arange(0.005, tts2.xmax, 0.01):
                            f_ = 1.0
                            for s0_, s1_, ff in sd_:
                                if s0_ <= t < s1_:
                                    f_ = ff
                                    break
                            if not bool(np.interp(t, tp_, vv_.astype(float)) > 0.5):
                                mdur_a.append((float(t), min(f_, 1.0) * g))
                            else:
                                mdur_a.append((float(t), f_ * g_a))

                        def dm25(t, hz, f=nk_, c=curve):
                            return 2 ** ((base + float(np.clip(np.interp(t, tg, c), -10, 12)) + f(t, hz)) / 12)
                        save(resynth_full(tts2, dm25, mdur_a), out / f"{int(i):04d}-dirm25.wav", gain)
                # "dirm5" (owner, 16:23, drawing: the actor's line is ONE straight ramp up, a drop, then level; ours
                # jerks per word, a hump on each, the words barked instead of drawn out). On adapted lines: the
                # actor's melody SIMPLIFIED to a few straight segments (Ramer-Douglas-Peucker, 1.5 st tolerance on
                # the 150 ms smoothed voiced contour), mapped onto the Polish line through the phrase edges, and it
                # REPLACES Edge's melody (no per-word movement left); legato: voiced audio stretched towards the
                # actor's length of the line (up to 1.6x), silences inside a phrase squeezed to a third.
                # (owner, 17:29: melody correction on every clip) segments and "dirg" for every line, "dirm5" adapted only
                if dplan and words2 and en_c is not None:
                    import shutil  # fallback when a step below cannot run (too few voiced frames, score mismatch)
                    shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirm5.wav")
                    shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirg.wav")
                    vo_ = fo_ > 0
                    e0_, e1_ = orig_words[0][1], orig_words[-1][2]
                    mk = vo_ & (to_ >= e0_ - 0.05) & (to_ <= e1_ + 0.1)
                    px, py = to_[mk], en_c[mk]
                    # a voice break is not acting (owner, 21:05, line 7: "You" cracked +15 st for 0.1 s, the agent
                    # copied the leap and lost the rest): a run >= 8 st over the line's median, <= 0.2 s long, with
                    # the voice >= 6 st lower within 0.3 s after it (and before it, if anything is voiced there);
                    # never in the line's last 0.3 s, where a short high "huh?" is the end tone
                    if len(py) >= 4:
                        rp_ = py  # the smoothed contour hides the snap: detect on the raw pitch
                        py = 12 * np.log2(np.maximum(fo_[mk], 1.0)) - so["med"]
                        med_c, keep_ = float(np.median(py)), np.ones(len(py), bool)
                        k_ = 0
                        while k_ < len(py):
                            if py[k_] < med_c + 8:
                                k_ += 1
                                continue
                            k2_ = k_
                            while k2_ + 1 < len(py) and py[k2_ + 1] >= med_c + 8 and px[k2_ + 1] - px[k2_] < 0.05:
                                k2_ += 1
                            top_ = float(np.max(py[k_:k2_ + 1]))
                            aft_ = py[(px > px[k2_]) & (px <= px[k2_] + 0.3)]
                            bef_ = py[(px < px[k_]) & (px >= px[k_] - 0.3)]
                            # ... and left or entered by a leap of >= 6 st between neighbouring frames (a crack
                            # snaps; a raised "Hey!" or a climbing "Do you" glides or stops at a consonant)
                            snap_ = any(0 <= a_ and b_ < len(py) and px[b_] - px[a_] <= 0.03
                                        and abs(py[b_] - py[a_]) >= 6 for a_, b_ in ((k2_, k2_ + 1), (k_ - 1, k_)))
                            if (snap_ and px[k2_] - px[k_] <= 0.2 and px[k2_] < px[-1] - 0.3 and len(aft_)
                                    and top_ - float(np.min(aft_)) >= 6
                                    and (not len(bef_) or top_ - float(np.min(bef_)) >= 6)):
                                keep_[k_:k2_ + 1] = False
                                if os.environ.get("DIRM_DEBUG"):
                                    print("CRACK", i, round(float(px[k_]), 2), round(float(px[k2_]), 2),
                                          round(top_, 1), file=sys.stderr)
                            k_ = k2_ + 1
                        px, py = px[keep_], rp_[keep_]

                    def rdp(ix):
                        a_, b_ = ix[0], ix[-1]
                        if b_ - a_ < 2:
                            return [a_, b_]
                        line = py[a_] + (py[b_] - py[a_]) * (px[a_:b_ + 1] - px[a_]) / max(px[b_] - px[a_], 1e-3)
                        dv = np.abs(py[a_:b_ + 1] - line)
                        k = int(np.argmax(dv))
                        if dv[k] < 1.5:
                            return [a_, b_]
                        return rdp(list(range(a_, a_ + k + 1)))[:-1] + rdp(list(range(a_ + k, b_ + 1)))
                    if len(px) >= 4:
                        kp = sorted(set(rdp(list(range(len(px))))))
                        sx, sy = px[kp], py[kp]
                        # Polish time -> English time through the phrase edges
                        mp = []
                        for ph in dplan.get("phrases") or []:
                            k0, k1 = [min(max(int(x), 0), len(words2) - 1) for x in ph["words"]]
                            js = [al[k] for k in range(k0, k1 + 1) if k < len(al) and al[k] is not None
                                  and al[k] < len(orig_words)]
                            if js:
                                mp += [(words2[k0][1], orig_words[min(js)][1]), (words2[k1][2], orig_words[max(js)][2])]
                        mp.sort()
                        if len(mp) >= 2:
                            mpx, mpy = np.array([a for a, _ in mp]), np.maximum.accumulate(np.array([b for _, b in mp]))
                            tgt = lambda t: 0.85 * float(np.interp(np.interp(t, mpx, mpy), sx, sy))
                            ti_p, iv_p = intensity(tts2)
                            sil = lambda t: float(np.interp(t, ti_p, iv_p)) < float(np.max(iv_p)) - 25
                            vv5 = lambda t: bool(np.interp(t, tp_, vv_.astype(float)) > 0.5)
                            sp_pl = words2[-1][2] - words2[0][1]
                            g5 = float(np.clip((e1_ - e0_) / max(sp_pl, 0.1), 1.0, 1.6))
                            ends_ = [words2[min(max(int(ph["words"][1]), 0), len(words2) - 1)][2]
                                     for ph in dplan.get("phrases") or []]
                            d5 = []
                            for t in np.arange(0.005, tts2.xmax, 0.01):
                                inside = words2[0][1] < t < words2[-1][2] and not any(e - 0.02 < t < e + 0.25
                                                                                     for e in ends_)
                                if vv5(t):
                                    d5.append((float(t), g5))
                                elif sil(t) and inside:
                                    d5.append((float(t), 0.35))
                                else:
                                    d5.append((float(t), 1.0))
                            if os.environ.get("DIRM_DEBUG"):
                                print("DIRM5", i, [(round(float(a), 2), round(float(b), 1)) for a, b in zip(sx, sy)],
                                      "g5", round(g5, 2), file=sys.stderr)
                            if dplan.get("melody") == "adapt":
                                save(resynth_full(tts2, lambda t, hz: 2 ** ((base + tgt(t)) / 12), d5),
                                     out / f"{int(i):04d}-dirm5.wav", gain)
                            else:
                                import shutil
                                shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirm5.wav")
                            # "dirg" (owner, 16:36: "maybe guidelines, and the agent's hints to recreate them on the
                            # Polish text"): an LLM writes the guidelines of the actor's simplified melody, then a
                            # score per Polish syllable [start, end pitch, length]; rendered exactly (lines within each
                            # syllable, joined across consonants), replacing Edge's melody, legato as "dirm5"; the last
                            # syllable's vowel lifted to the word's loudness (Edge fades a final "o": "Barbar(o)")
                            # a vowel-less preposition ("w", "z") is no syllable of its own: it joins the next
                            # word's first one (owner, 21:03: "W domu" got the actor's drawn-out "We're...", 0.15 s
                            # x 1.6 x 1.6 of a buzzing "w" and a pause before "domu")
                            sylls, carry = [], None
                            for k, (w, s_, e_) in enumerate(words2):
                                if not re.search(r"[aeiouyąęó]", w.lower()) and k + 1 < len(words2):
                                    carry = (carry or (w, s_))[0] + (" " + w if carry else ""), (carry or (w, s_))[1]
                                    continue
                                cs = [s_ + q * (e_ - s_) for q in pl_vowel_pos(w)]
                                bd = [s_] + [(x + y) / 2 for x, y in zip(cs, cs[1:])] + [e_]
                                txt = plsyl_mod.pl_syllables(w)  # digraphs and C+i glides kept together (bank agent)
                                if len(txt) != len(cs):
                                    txt = [w] + [""] * (len(cs) - 1)
                                if carry:
                                    txt[0], bd[0], carry = carry[0].lower() + " " + txt[0], carry[1], None
                                sylls += [(k, txt[q], bd[q], bd[q + 1]) for q in range(len(cs))]
                            cache = out / f"score-{int(i):04d}.json"
                            if not cache.exists() and os.environ.get("SCORE_SRC") == "corpus":
                                # the score from the corpus instead of the LLM (notes/learning/teach.md: retrieval +
                                # rule-template blend r 0.51 vs the best LLM prompt 0.53, syllable lengths 0.78 vs
                                # <= 0.59): the k=5 nearest nEMO lines by syllables, stress, clauses and emotion, each
                                # warped onto ours (anchored at the director's nucleus word), averaged with a template
                                import teach_retrieve as tr_
                                if "_pool" not in globals():
                                    globals()["_pool"] = tr_.load_bank()
                                sy_ = tr_.syllabify(ln["say"])
                                nuc_w = next((ph.get("nucleus") for ph in reversed(dplan.get("phrases") or [])
                                              if ph.get("nucleus") is not None), None)
                                acc_ = next((n_ for n_, x_ in enumerate(sy_) if x_["wi"] == nuc_w and x_["stressed"]),
                                            None) if nuc_w is not None else None
                                emo_ = LINE_EMOTION.get(str(i), "neutral")
                                pr_ = tr_.predict(sy_, emo_, globals()["_pool"], k=5, accent=acc_, mode="blend",
                                                  gender="female" if "Zofia" in ln["voice"] else "male")
                                # nEMO has no questions: where the director wants the line to end rising (yes/no
                                # questions, "Dobra?", tag "nie?"), its end comes from the rule instead: the last
                                # stressed syllable level, then a rise of 5 st to the end
                                end_ = next((ph.get("end") for ph in reversed(dplan.get("phrases") or [])), None)
                                if end_ == "rise" and len(pr_["score"]) >= 2:
                                    sc0 = pr_["score"]
                                    lv_ = sc0[-2][0]
                                    sc0[-2] = [lv_, lv_, sc0[-2][2]]
                                    sc0[-1] = [lv_ + 1, lv_ + 5, sc0[-1][2]]
                                cache.write_text(json.dumps({
                                    "item": f"corpus blend, emotion {emo_}, accent syllable {acc_}, end {end_}",
                                    "guidelines": [f"partytura z korpusu nEMO (5 najbliższych zdań + szablon), emocja "
                                                   f"{emo_}, akcent na sylabie {acc_}"],
                                    "score": pr_["score"], "examples": pr_["examples"]}, ensure_ascii=False, indent=1))
                            if not cache.exists():
                                segs_t = []
                                for a_, b_ in zip(sx, sy):
                                    wd = next((w for w, s_, e_ in orig_words if s_ - 0.05 <= a_ <= e_ + 0.1), "-")
                                    segs_t.append(f"{a_:.2f}s {b_:+.1f}st ({wd})")
                                item = (f"EN: {ln.get('text', '')}\nactor melody: " + "; ".join(segs_t) + "\nactor words: "
                                        + " ".join(f"{w}({s_:.2f}-{e_:.2f}s x{float(rho[j]):.2f})"
                                                   for j, (w, s_, e_) in enumerate(orig_words))
                                        + "\nPL: " + ln["say"] + "\nPL syllables: "
                                        + " ".join(f"{n_}:{t_}[{words2[k][0]}] {b1 - b0:.2f}s"
                                                   for n_, (k, t_, b0, b1) in enumerate(sylls))
                                        + "\ndirector: melody " + str(dplan.get("melody") or "own") + ", type "
                                        + str(dplan.get("type")) + ", phrases "
                                        + json.dumps(dplan.get("phrases"), ensure_ascii=False))
                                r_ = subprocess.run(a.score_llm.split(), input=SCORE_PROMPT.format(item=item),
                                                    capture_output=True, text=True, check=True).stdout
                                cache.write_text(json.dumps({"item": item, **json.loads(re.search(r"\{.*\}", r_, re.S)[0])},
                                                            ensure_ascii=False, indent=1))
                            sc_ = json.loads(cache.read_text())
                            score = sc_["score"]
                            if len(score) == len(sylls):
                                pts = []
                                for (k, t_, b0, b1), (st0, st1, ff) in zip(sylls, score):
                                    pts += [(b0 + 0.2 * (b1 - b0), float(st0)), (b1 - 0.2 * (b1 - b0), float(st1))]
                                # limits (owner, 18:46: line 20's "Dobra?" went "absurdly high": the score's -7 .. +8
                                # was then re-centred on its median, -2, so the end landed near +10; PSOLA and the
                                # voice conversion also degrade past ~10 st): the score stays on the actor's scale (no
                                # re-centring), within +-10 st, and the last two syllables at most 5 st over the
                                # score's median (a Polish question rise, not a squeal). (Clipping to the actor's own
                                # range flattened the ends: 38 "nie?" stayed level, 6 of 14 ends right.)
                                med_s = float(np.median([v_ for p_ in score for v_ in p_[:2]]))
                                # the last syllable's movement on Edge's real voice in it, not its word edges (6 of 14
                                # ends right after the 18:55 build)
                                # and spread over the whole voiced part of that syllable (a drawn-out "nieee?" rose
                                # early, then held high 0.5 s: the end sounded and measured level)
                                _, _, lb0, lb1 = sylls[-1]
                                vl_ = [t_ for t_ in np.arange(lb0 - 0.05, tts2.xmax, 0.01) if vv5(t_)]  # Edge's word end can be early
                                if len(vl_) >= 3 and len(pts) >= 2:
                                    pts[-2] = (vl_[0] + 0.02, pts[-2][1])
                                    pts[-1] = (vl_[-1] - 0.02, pts[-1][1])
                                gx = [p_[0] for p_ in pts]
                                if os.environ.get("DIRM_DEBUG"):
                                    print("DIRGPTS", i, round(tts2.xmax, 2), [(t_, round(b0, 2), round(b1, 2))
                                          for (k, t_, b0, b1) in sylls][-4:], [(round(a_, 2), b_) for a_, b_ in pts][-8:],
                                          [(round(w_[1], 2), round(w_[2], 2)) for w_ in words2][-3:], file=sys.stderr)
                                gy = [float(np.clip(p_[1], -10, min(10.0, med_s + 5) if k_ >= len(pts) - 4 else 10.0))
                                      for k_, p_ in enumerate(pts)]  # 2 points per syllable: the last 4 = 2 syllables
                                # syllable lengths: no longer the LLM's factors (owner, 21:57: "some syllables drawn
                                # out, some cut short, I don't get it": "niedzieeele"); Polish rhythm instead (below);
                                # the phrase as a whole is then scaled to the actor's length below
                                pe_ = {min(max(int(ph["words"][1]), 0), len(words2) - 1) for ph in dplan.get("phrases") or []}
                                pe_.add(len(words2) - 1)
                                sf_ = []
                                for n_, (k, t_, b0, b1) in enumerate(sylls):
                                    last_ = n_ + 1 == len(sylls) or sylls[n_ + 1][0] != k
                                    pen_ = n_ + 1 < len(sylls) and sylls[n_ + 1][0] == k and (
                                        n_ + 2 == len(sylls) or sylls[n_ + 2][0] != k)
                                    # nEMO (4252 lines, notes/learning/patterns.md): Edge already lengthens by
                                    # sound count and stress, so the x1.1 doubled it (abs: syllable-length error 0.40
                                    # vs Edge alone 0.26); only the line end (x1.34), the last word's penultimate
                                    # (x1.21) and a phrase end before a comma/pause (x1.32) are lengthened
                                    sf_.append(1.34 if n_ + 1 == len(sylls) else 1.32 if last_ and k in pe_
                                               else 1.21 if pen_ and k == sylls[-1][0] else 1.0)
                                fac0 = lambda t: next((f_ for (k, t_, b0, b1), f_ in zip(sylls, sf_) if b0 <= t < b1), 1.0)
                                # each phrase as long as the actor's (owner, 17:11: "Idą po ciebie" too quick: the
                                # actor's "They're coming to get you" 1.45 s, ours 0.90 s; the LLM had read it as
                                # "fast and light"); the LLM's factors only share the time out inside the phrase:
                                # voiced frames scaled so the phrase lasts the actor's span, 1.0-2.0x
                                ph_s, phs_ = [], []
                                for ph in dplan.get("phrases") or []:
                                    k0, k1 = [min(max(int(x), 0), len(words2) - 1) for x in ph["words"]]
                                    js = [al[k] for k in range(k0, k1 + 1) if k < len(al) and al[k] is not None
                                          and al[k] < len(orig_words)]
                                    if js:
                                        phs_.append([k0, k1, min(js), max(js)])
                                # English spans cover every word (line 52: "Idą" aligned to "coming", "They're"
                                # was left out): the first phrase from the first word, each next one from after the
                                # previous phrase, the last to the last word
                                for q, x in enumerate(phs_):
                                    x[2] = 0 if q == 0 else phs_[q - 1][3] + 1
                                    if q == len(phs_) - 1:
                                        x[3] = len(orig_words) - 1
                                for k0, k1, j0, j1 in phs_:
                                    ph = {"words": [k0, k1]}
                                    p0, p1 = words2[k0][1], words2[k1][2]
                                    # spoken time: the actor's words plus his gaps, each gap counted up to 0.15 s
                                    # (line 42: a 3.5 s span with long pauses stretched the Polish 2x)
                                    ws_ = orig_words[min(j0, j1):max(j0, j1) + 1]
                                    want = sum(e_ - s_ for _, s_, e_ in ws_) + sum(
                                        min(max(b[1] - a_[2], 0.0), 0.15) for a_, b in zip(ws_, ws_[1:]))
                                    fv = fu = 0.0
                                    for t in np.arange(p0, p1, 0.01):
                                        if vv5(t):
                                            fv += 0.01 * fac0(t)
                                        else:
                                            fu += 0.01 * min(fac0(t), 1.0)
                                    sc = float(np.clip((want - fu) / max(fv, 0.05), 1.0, 1.6))  # never shorter than the score
                                    ph_s.append((p0, p1, sc))
                                    if os.environ.get("DIRM_DEBUG"):
                                        print("DIRG", i, ph["words"], "pl", round(p1 - p0, 2), "actor", round(want, 2),
                                              "x", round(sc, 2), file=sys.stderr)
                                fac1 = lambda t: fac0(t) * next((sc for p0, p1, sc in ph_s if p0 <= t < p1), 1.0)
                                # final lengthening: Edge, now spoken with a word after the line's last one, no
                                # longer draws it out, and the end tone was squeezed into 0.06-0.1 s of voice (21:16);
                                # its voiced part lasts >= 0.18 s
                                lv0, lv1 = (vl_[0], vl_[-1] + 0.01) if len(vl_) >= 2 else (1e9, 1e9)
                                have_ = sum(fac1(t_) * 0.01 for t_ in np.arange(lv0, lv1, 0.01)) if lv1 < 1e9 else 1
                                fl_ = float(np.clip(0.18 / max(have_, 1e-3), 1.0, 3.0))
                                fac = lambda t: fac1(t) * (fl_ if lv0 <= t < lv1 else 1.0)
                                dg = []
                                for t in np.arange(0.005, tts2.xmax, 0.01):
                                    inside = words2[0][1] < t < words2[-1][2] and not any(e - 0.02 < t < e + 0.25
                                                                                         for e in ends_)
                                    if vv5(t):
                                        dg.append((float(t), fac(t)))
                                    elif sil(t) and inside:
                                        dg.append((float(t), 0.35))
                                    else:
                                        dg.append((float(t), min(fac0(t), 1.0)))
                                sg = resynth_full(tts2, lambda t, hz: 2 ** ((base + float(np.interp(t, gx, gy))) / 12), dg)
                                # lift the fading final vowel: frames in the last 0.35 s of voicing raised towards
                                # (loudest - 6 dB), at most +12 dB, smoothly
                                tq, iq = intensity(sg)
                                pq = sg.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500)
                                vq = np.array([(pq.get_value_at_time(t) or 0) > 0 for t in tq])
                                if vq.any():
                                    tl = tq[np.where(vq)[0][-1]] + 0.04
                                    top = float(np.max(iq)) - 6
                                    gq = np.where((tq > tl - 0.35) & (tq <= tl), np.clip(top - iq, 0, 12), 0.0)
                                    gq = np.convolve(gq, np.ones(5) / 5, mode="same")
                                    xs = np.arange(sg.values.shape[1]) / sg.sampling_frequency + sg.xmin
                                    sg = parselmouth.Sound(sg.values * 10 ** (np.interp(xs, tq, gq) / 20),
                                                           sg.sampling_frequency)
                                save(sg, out / f"{int(i):04d}-dirg.wav", gain)
                elif dplan and words2:
                    import shutil
                    shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirm5.wav")
                    shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirg.wav")
                if dplan and words2 and dplan.get("melody") != "adapt":  # "dirm25" = "dirn25" off adapted lines
                    import shutil
                    shutil.copy(out / f"{int(i):04d}-dirn25.wav", out / f"{int(i):04d}-dirm25.wav")

                # "timdir" (owner, 15:09): keep "rytm + wzorzec" (= "timing": Edge's melody, the actor's word
                # accents and rhythm) everywhere except each phrase's last word, where the director's end tone takes
                # over: from the pitch "timing" has just before that word, the template's movement (relative to its
                # value at the word's start), plus 30 % of Edge's movement inside the syllables
                if dplan and words2:
                    tf_ = stress_fn(make_spans(words2), off2)
                    hz_ = lambda t: float(np.interp(t, tp_[vv_], fp_[vv_]))
                    own_b = own > 0.5
                    segs_, k_ = [], 0
                    while k_ < len(own_b):
                        if own_b[k_]:
                            e2 = k_
                            while e2 < len(own_b) and own_b[e2]:
                                e2 += 1
                            segs_.append((tg[k_], tg[e2 - 1]))
                            k_ = e2
                        else:
                            k_ += 1
                    refs_ = []
                    for a2, b2 in segs_:
                        ts_ = [t for t in tp_[vv_] if a2 - 0.3 <= t <= a2]
                        ref = (float(np.median([12 * np.log2(tf_(t, hz_(t))) for t in ts_])) if ts_
                               else 12 * np.log2(tf_(a2, hz_(a2))))
                        refs_.append((a2, b2, ref, float(np.interp(a2, tg, tmpl))))

                    def tdir(t, hz):
                        st_t = 12 * np.log2(tf_(t, hz))
                        w_ = float(np.interp(t, tg, own_s))
                        for a2, b2, ref, t0v in refs_:
                            if a2 - 0.1 <= t <= b2 + 0.1:
                                ins = float(np.interp(t, tp_, res_ - lvl_))
                                st_d = ref + float(np.interp(t, tg, tmpl)) - t0v + 0.3 * ins
                                return 2 ** ((w_ * st_d + (1 - w_) * st_t) / 12)
                        return 2 ** (st_t / 12)
                    save(loud(resynth_full(tts2, tdir, durs), cent2), out / f"{int(i):04d}-timdir.wav", gain)

            # "mono": the flattened base alone, the reference for the claim that the base is flat
            save(resynth_full(tts2, lambda t, hz: 2 ** ((base + 0.5 * jit(t, 12 * np.log2(hz))) / 12), mdur),
                 out / f"{int(i):04d}-mono.wav", gain)
            # "mphrase": phrase v1's melody over time (anchors now forced-aligned), on the monotone base
            if len(anchors) >= 2:
                def mphrase(t, hz):
                    en_rel = float(np.interp(np.interp(t, pa, ea), to_, en_c))
                    return 2 ** ((base + a.amount * float(np.clip(en_rel, -8, 10)) + 0.5 * jit(t, 12 * np.log2(hz))) / 12)
                save(resynth_full(tts2, mphrase, mdur), out / f"{int(i):04d}-mphrase.wav", gain)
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
    p = sub.add_parser("en_fa")
    p.add_argument("vocals"), p.add_argument("plan"), p.add_argument("out")
    p = sub.add_parser("direct")
    p.add_argument("vocals"), p.add_argument("plan"), p.add_argument("out")
    p.add_argument("--llm", default="claude -p --model sonnet")
    p.add_argument("--pauses-only", action="store_true", help="keep director.json, add only the pauses")
    p.add_argument("--melody-merge", action="store_true", help="keep director.json except lines marked melody: adapt")
    p = sub.add_parser("build")
    p.add_argument("vocals"), p.add_argument("plan"), p.add_argument("out")
    p.add_argument("--llm", default="claude -p --model haiku")
    p.add_argument("--amount", type=float, default=1.0, help="share of the English word pattern to impose")
    p.add_argument("--score-llm", default="claude -p --model sonnet", help="writes the melody score of adapted lines")
    a = ap.parse_args()
    {"en": en, "en_fa": en_fa, "direct": direct, "build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
