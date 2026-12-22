"""Analysis by synthesis on the nEMO corpus (owner, 2026-12-22: "a practice loop on the corpus: the agent gets an audio
sample and its text, synthesises it and tries to reproduce it as faithfully as it can ... algorithmically, with the
spectrogram and the melody line, iterating to find the best parameters").

For one corpus utterance: Edge synthesis of its text (pl-PL-MarekNeural / ZofiaNeural by the speaker's gender, spoken
with a trailing " tak" that is cut off, as word_prosody.py does, so the last vowel stays voiced), forced alignment of
BOTH the human wav and the Edge audio with the bank's aligner (torchaudio MMS_FA, the same syllabifier), then a time
map (per-syllable duration ratio, word gaps too) and a pitch target (the human per-syllable melody in semitones over
the speaker's median, put into the Edge voice's register), rendered with PSOLA (word_prosody.resynth_full). The
result is measured with the same pitch tracker (pitch_track.track) and the same syllable spans (mapped through the
time map).

  (venv/od) abs_loop.py select [N_TRAIN N_TEST]     pick utterances -> LEARN/set.json
  (venv/od) abs_loop.py prep [--split train|test|all] [--rate 0|match]   Edge mp3s (cached) + alignments (cached)
  (venv/od) abs_loop.py run CONFIG_JSON [--split ..] [--tag NAME] [--keep]   transplant + measure -> LEARN/res/NAME.jsonl
  (venv/od) abs_loop.py grid [--split ..]           the parameter sweeps used in notes/learning/abs.md
  (venv/od) abs_loop.py summary [NAME ...]          aggregate table

Everything derived from the corpus (audio, text, per-utterance numbers) stays in LEARN (~/.cache, nEMO is
CC BY-NC-SA); only aggregate numbers go to notes/learning/abs.md.
"""
import asyncio
import hashlib
import json
import os
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).parent))
from pitch_track import track  # noqa: E402
from word_prosody import resynth_full, load_edge  # noqa: E402
try:
    from pl_syl import pl_syllables_nuc  # noqa: E402
except ImportError:  # pragma: no cover
    from word_prosody import pl_syllables as _ps

    def pl_syllables_nuc(w):
        out = []
        for s in _ps(w):
            k = next((j for j, c in enumerate(s) if c in "aeiouyąęó"), 0)
            out.append((s, k))
        return out

# ---- adapters: the loop is engine- and language-agnostic; nEMO + Edge pl-PL is the first instance.
# A TTS adapter: (text, gender, rate %) -> (parselmouth Sound, [(word, t0, t1)]), cached under a key.
# A language adapter: syllabifier word -> [(syllable, nucleus letter offset)], vowel letters, a romanisation of the
# letters onto the aligner's alphabet (MMS_FA: romanised a-z, one symbol per letter so letters keep their spans).
NEMO = Path.home() / ".cache/lektor-bench/corpora/nEMO"
LEARN = Path(os.environ.get("ABS_LEARN", Path.home() / ".cache/lektor-bench/learn/abs"))
VOICE = {"male": "pl-PL-MarekNeural", "female": "pl-PL-ZofiaNeural"}
ROMAN = str.maketrans("ąćęłńóśźż", "acelnoszz")
VOWELS = "aeiouyąęó"
SR = 24000


def meta():
    return {m["file_id"]: m for m in map(json.loads, open(NEMO / "meta.jsonl"))}


LANGS = {"pl": {"syl": pl_syllables_nuc, "vowels": "aeiouyąęó", "roman": ROMAN, "letters": r"[^\wąćęłńóśźż]"}}
LANG = LANGS[os.environ.get("ABS_LANG", "pl")]


def words_of(text):
    w = [re.sub(LANG["letters"], "", x.lower()) for x in text.split()]
    return [x for x in w if x and all(c.translate(LANG["roman"]).isalpha() for c in x)]


# ---------------------------------------------------------------- selection

def select(n_train=40, n_test=40, seed=7):
    """Train = the team's 24 focus clips (learn/focus.json) + stratified extras up to n_train; test = n_test clips of
    sentences that are not in train (the same sentence by another speaker would leak its melody into the parameter
    choice). Every speaker x emotion cell gets its turn; 1.4-5 s, 5-22 syllables."""
    M = meta()
    rnd = random.Random(seed)
    focus = json.loads((LEARN.parent / "focus.json").read_text())
    focus_s = {M[f]["raw_text"] for f in focus}
    sents = sorted({m["raw_text"] for m in M.values()} - focus_s)
    rnd.shuffle(sents)
    test_s = set(sents[: len(sents) // 2])
    ok = lambda m: 1.4 <= m["dur"] <= 5.0 and 5 <= sum(len(LANG["syl"](w)) for w in words_of(m["normalized_text"])) <= 22
    pick = {}
    for split, n, cond, got in (("train", n_train, lambda m: m["raw_text"] not in test_s, list(focus)),
                                ("test", n_test, lambda m: m["raw_text"] in test_s, [])):
        cells = {}
        for m in M.values():
            if ok(m) and cond(m) and m["file_id"] not in got:
                cells.setdefault((m["speaker_id"], m["emotion"]), []).append(m["file_id"])
        keys = sorted(cells)
        rnd.shuffle(keys)
        used_s = {M[f]["raw_text"] for f in got}
        while len(got) < n and keys:
            for k in list(keys):
                c = [f for f in cells[k] if M[f]["raw_text"] not in used_s] or cells[k]
                f = rnd.choice(c)
                got.append(f)
                used_s.add(M[f]["raw_text"])
                keys.remove(k)
                if len(got) >= n:
                    break
        pick[split] = got
    pick["focus"] = focus
    # a VC reference per utterance: another sentence by the same speaker (neutral if there is one)
    ref = {}
    for f in pick["train"] + pick["test"]:
        m = M[f]
        cand = [g for g, x in M.items() if x["speaker_id"] == m["speaker_id"] and x["raw_text"] != m["raw_text"]
                and 3.0 <= x["dur"] <= 6.0]
        cand.sort(key=lambda g: (M[g]["emotion"] != "neutral", hashlib.md5(g.encode()).hexdigest()))
        ref[f] = cand[0]
    pick["vc_ref"] = ref
    LEARN.mkdir(parents=True, exist_ok=True)
    (LEARN / "set.json").write_text(json.dumps(pick, indent=1))
    from collections import Counter
    for s in ("train", "test"):
        print(s, len(pick[s]), Counter(M[f]["speaker_id"] for f in pick[s]), Counter(M[f]["emotion"] for f in pick[s]))


def the_set(split):
    s = json.loads((LEARN / "set.json").read_text())
    return s["train"] + s["test"] if split == "all" else s[split]


# ---------------------------------------------------------------- Edge

def edge_dir(fid, rate):
    return LEARN / "edge" / f"{fid}_r{rate:+d}"


def edge_get(fid, text, gender, rate=0):
    """Edge audio of the utterance (cached), spoken with a trailing " tak" that load_edge cuts off."""
    d = edge_dir(fid, rate)
    wbp = d / "0000-edge.json"
    if not wbp.exists():
        # run in venv/edge (venv/od's older edge-tts gets HTTP 403 from the service)
        import subprocess
        d.mkdir(parents=True, exist_ok=True)
        mp3 = d / "0000-edge.mp3"
        py = Path.home() / ".cache/lektor-bench/venv/edge/bin/python"
        code = (f"import asyncio,json,sys; sys.path.insert(0,{str(Path(__file__).parent)!r}); import edge_tts\n"
                "async def go(text, voice, rate, mp3):\n"
                "    try: c = edge_tts.Communicate(text, voice, rate=rate, boundary='WordBoundary')\n"
                "    except TypeError: c = edge_tts.Communicate(text, voice, rate=rate)\n"
                "    audio, wb = bytearray(), []\n"
                "    async for ch in c.stream():\n"
                "        if ch['type'] == 'audio': audio += ch['data']\n"
                "        elif ch['type'] == 'WordBoundary': wb.append((ch['text'], ch['offset']/1e7, (ch['offset']+ch['duration'])/1e7))\n"
                "    open(mp3, 'wb').write(bytes(audio)); print(json.dumps(wb))\n"
                "asyncio.run(go(*sys.argv[1:]))")
        r = subprocess.run([str(py), "-c", code, text.rstrip(" .!?") + " tak", VOICE[gender], f"{rate:+d}%", str(mp3)],
                           capture_output=True, text=True, check=True, timeout=60)
        ws = [tuple(x) for x in json.loads(r.stdout)]
        if len(ws) >= 2 and ws[-1][0].strip(".,") == "tak":
            cut = ws[-1][1]
            ws = ws[:-1]
            ws[-1] = (ws[-1][0], ws[-1][1], min(ws[-1][2], cut))
            (d / "0000-edge.cut").write_text(f"{cut:.3f}")
        wbp.write_text(json.dumps(ws, ensure_ascii=False))
    return load_edge(d, 0), json.loads(wbp.read_text())


TTS = {"edge": edge_get}  # name -> fn(key, text, gender, rate) -> (Sound, words); others plug in here
ENGINE = TTS[os.environ.get("ABS_TTS", "edge")]


# ---------------------------------------------------------------- alignment + per-syllable analysis (bank format)

_FA = {}


def _fa():
    if not _FA:
        import torch  # noqa: F401
        import torchaudio
        b = torchaudio.pipelines.MMS_FA
        _FA.update(b=b, model=b.get_model(with_star=False).eval(), tok=b.get_tokenizer(), al=b.get_aligner(),
                   dic=b.get_dict())
    return _FA


def analyse(snd, text):
    """snd: parselmouth Sound. -> dict(med_hz, t, hz, db, syl=[{w, syl, t0, t1, n0, n1, st, st0, st1, voiced,
    from_end}], words=[(t0, t1)], dur). The bank's own aligner (pl_align.align_one, format v2: boundaries at midpoints
    between CTC spikes, word edges grown into speech), so human, TTS and output are cut the same way as the bank."""
    import pl_align
    F = _fa()
    root = LEARN / "tmpalign"
    (root / "wav").mkdir(parents=True, exist_ok=True)
    key = f"x{os.getpid()}"
    snd.save(str(root / "wav" / f"{key}.wav"), "WAV")
    m = {"file_id": key, "normalized_text": text, "raw_text": text, "emotion": "", "speaker_id": "", "gender": "",
         "dur": snd.xmax}
    rec = pl_align.align_one(root, m, F["model"], F["tok"], F["al"], F["dic"], F["b"].sample_rate)
    t, hz, db = track(snd)
    syl, wsp = [], []
    for wi, w in enumerate(rec["words"]):
        for x in w["syl"]:
            syl.append({**x, "w": wi})
        wsp.append((w["t0"], w["t1"]))
    return {"med_hz": rec["med_hz"], "t": t, "hz": hz, "db": db, "syl": syl, "words": wsp, "dur": snd.xmax,
            "flags": rec["flags"]}


def _fill(r, t, st):
    k = (t >= r["t0"]) & (t < r["t1"])
    v = k & np.isfinite(st)
    r["voiced"] = float(v.sum() / max(k.sum(), 1))
    r["st"] = r["st0"] = r["st1"] = None
    if v.sum() >= 3:
        vs = st[v]
        th = max(1, len(vs) // 3)
        r.update(st=float(np.median(vs)), st0=float(np.median(vs[:th])), st1=float(np.median(vs[-th:])))


def cached_analysis(key, snd_fn, text):
    p = LEARN / "ana" / f"{key}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    p.parent.mkdir(parents=True, exist_ok=True)
    a = analyse(snd_fn(), text)
    p.write_bytes(pickle.dumps(a))
    return a


def human(fid, M):
    m = M[fid]
    return cached_analysis(f"h_{fid}", lambda: parselmouth.Sound(str(NEMO / "wav" / f"{fid}.wav")), m["normalized_text"])


def rate_for(fid, M):
    """Edge rate (%) that makes Edge's speech time (first to last letter) the human's, in 5 % steps, -50..+100."""
    h = human(fid, M)
    e = edge(fid, M, 0)
    hs = h["words"][-1][1] - h["words"][0][0]
    es = e["words"][-1][1] - e["words"][0][0]
    return int(np.clip(round((es / hs - 1) * 100 / 5) * 5, -50, 100))


def edge(fid, M, rate):
    m = M[fid]
    if rate == "match":
        rate = rate_for(fid, M)
    snd, _ = ENGINE(fid, m["raw_text"], m["gender"], rate)
    a = cached_analysis(f"e_{fid}_r{rate:+d}", lambda: snd, m["normalized_text"])
    a["snd"] = snd
    a["rate"] = rate
    return a


# ---------------------------------------------------------------- the transplant

DEFAULT = {
    "dur": "human",        # human: every syllable/gap takes the human's length; none: Edge's own; rules: dirg rules
    "dur_rel": False,      # True: human syllable shares, total kept at Edge's own speech time
    "smin": 0.0, "smax": 99.0,  # limits on the per-segment stretch factor
    "gaps": True,          # word gaps follow the human's (False: kept as Edge's)
    "insert_pause": 0.0,   # a human pause longer than this (s) where Edge has none gets silence inserted (0 = off)
    "pitch": "slope",      # none | flat | slope | full | full_lin (full without nucleus alignment)
    "unvoiced": "interp",  # interp: human-unvoiced syllables get no points; edge: Edge's own (relative) pitch there
    "smooth": 0.0,         # moving average over the target (s)
    "gain": 1.0,           # scale on the human's semitone movement (VC compensation, register)
    "micro": 0.0,          # share of Edge's own movement around its syllable median kept on top of the target
    "register": "edge",    # edge: target centred on the Edge utterance's median; human: on the speaker's median Hz
    "rate": 0,             # Edge rate (int %, or "match")
    "slope_at": 0.17,
    "dmix": "even",        # what dgain blends the score's lengths with: even (equal syllables) or edge (Edge's own)
    "dgain": 1.0,          # strength of a score's length factors (f ** dgain)
    "score": "human",      # where the target comes from: human (the recording itself) or a dub-time source, see SCORES
    "mix_edge": 0.5,       # score "mix": weight of Edge's own melody
    "trust": True,         # human syllables with voiced < 0.5 or |st| > 12 (creak, tracker errors) give no target      # slope mode: st0/st1 placed at this share from the voiced part's ends
}


def time_map(E, H, P):
    """-> [(edge t0, edge t1, factor)] covering 0..Edge end."""
    es, hs = E["syl"], H["syl"]
    seg = []
    lead_e = es[0]["t0"]
    seg.append((0.0, lead_e, 1.0))
    for j, (a, b) in enumerate(zip(es, hs)):
        de, dh = max(a["t1"] - a["t0"], 0.01), max(b["t1"] - b["t0"], 0.01)
        f = dh / de if P["dur"] == "human" else 1.0
        seg.append((a["t0"], a["t1"], f, j))
        if j + 1 < len(es) and es[j + 1]["w"] != a["w"]:
            ge = es[j + 1]["t0"] - a["t1"]
            gh = hs[j + 1]["t0"] - b["t1"]
            if ge > 0.005:
                f = (max(gh, 0.0) / ge) if (P["dur"] == "human" and P["gaps"]) else 1.0
                seg.append((a["t1"], es[j + 1]["t0"], max(f, 0.05), None))
    seg.append((es[-1]["t1"], E["dur"], 1.0))
    if P["dur"] in ("rules", "score"):
        # word_prosody's dirg rhythm: even syllables, a word's penultimate x1.1, the utterance's last x1.25, the
        # whole speech then scaled to the human's speech time (the director's phrase length); gaps kept as Edge's
        n = len(es)
        mean_d = np.mean([a["t1"] - a["t0"] for a in es])
        tgt = []
        for j, a in enumerate(es):
            if P["dur"] == "score":  # a score's length factors (over the line's mean syllable), at strength dgain
                f = H["syl"][j].get("f") or 1.0
                if P["dmix"] == "edge":  # strength between Edge's own rhythm (0) and the score's (1)
                    fe = max(a["t1"] - a["t0"], 0.02) / mean_d
                    f = fe ** (1 - P["dgain"]) * f ** P["dgain"]
                else:  # between even syllables (0) and the score (1)
                    f = f ** P["dgain"]
            else:
                f = 1.25 if j == n - 1 else 1.1 if a["from_end"] == 1 else 1.0
            tgt.append(mean_d * f)
        sp_h = hs[-1]["t1"] - hs[0]["t0"]
        gap_e = sum(s[1] - s[0] for s in seg[1:-1] if s[3] is None)
        k = max(sp_h - gap_e, 0.2) / sum(tgt)
        seg = [s if len(s) == 3 or s[3] is None else (s[0], s[1], k * tgt[s[3]] / max(s[1] - s[0], 0.01), s[3])
               for s in seg]
    if P["dur_rel"] and P["dur"] == "human":
        sp_e = sum((s[1] - s[0]) for s in seg[1:-1])
        sp_n = sum((s[1] - s[0]) * s[2] for s in seg[1:-1])
        seg = [s if len(s) == 3 else (s[0], s[1], s[2] * sp_e / sp_n, s[3]) for s in seg]
    return [(s[0], s[1], float(np.clip(s[2], P["smin"], P["smax"])) if len(s) == 4 else s[2]) for s in seg if s[1] > s[0]]


def dur_points(segs, eps=0.004):
    pts = []
    for a, b, f in segs:
        pts += [(a + eps, f), (b - eps, f)] if b - a > 2 * eps else [((a + b) / 2, f)]
    return pts


def mapper(segs):
    """Edge time -> output time (piecewise linear: PSOLA's duration tier, integrated)."""
    xs, ys, acc = [0.0], [0.0], 0.0
    for a, b, f in segs:
        acc += (b - a) * f
        xs.append(b)
        ys.append(acc)
    return lambda t: float(np.interp(t, xs, ys))


def reliable(h):
    return h["st"] is not None and h["voiced"] >= 0.5 and abs(h["st"]) <= 12


def pitch_target(E, H, P):
    """-> (times in Edge time, semitones over the target register) or None."""
    es, hs = E["syl"], H["syl"]
    pts = []
    est = np.where(E["hz"] > 0, 12 * np.log2(np.maximum(E["hz"], 1) / E["med_hz"]), np.nan)
    hst = np.where(H["hz"] > 0, 12 * np.log2(np.maximum(H["hz"], 1) / H["med_hz"]), np.nan)
    g = P["gain"]
    for a, b in zip(es, hs):
        if P["trust"] and not reliable(b):
            b = {**b, "st": None}
        vt = E["t"][(E["t"] >= a["t0"]) & (E["t"] < a["t1"]) & np.isfinite(est)]
        v0, v1 = (vt[0], vt[-1]) if len(vt) >= 2 else (a["n0"], a["n1"])
        if b["st"] is None:
            if P["unvoiced"] == "edge" and a["st"] is not None:
                pts.append(((v0 + v1) / 2, a["st"]))
            continue
        if P["pitch"] == "flat":
            pts.append(((v0 + v1) / 2, g * b["st"]))
        elif P["pitch"] == "slope":
            q = P["slope_at"]
            pts += [(v0 + q * (v1 - v0), g * b["st0"]), (v1 - q * (v1 - v0), g * b["st1"])]
        elif P["pitch"] in ("full", "full_lin"):
            k = (H["t"] >= b["t0"]) & (H["t"] < b["t1"]) & np.isfinite(hst)
            if P["pitch"] == "full":
                kx, ky = [b["t0"], b["n0"], b["n1"], b["t1"]], [a["t0"], a["n0"], a["n1"], a["t1"]]
                for j in range(1, 4):  # monotonic knots
                    kx[j], ky[j] = max(kx[j], kx[j - 1] + 1e-3), max(ky[j], ky[j - 1] + 1e-3)
            else:
                kx, ky = [b["t0"], b["t1"]], [a["t0"], a["t1"]]
            pts += [(float(np.interp(x, kx, ky)), g * y) for x, y in zip(H["t"][k], hst[k])]
    if not pts:
        return None
    pts.sort()
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    if P["smooth"] > 0:
        grid = np.arange(x[0], x[-1] + 0.005, 0.005)
        yy = np.interp(grid, x, y)
        w = max(1, int(round(P["smooth"] / 0.005)))
        ker = np.ones(w) / w
        pad = np.r_[np.full(w, yy[0]), yy, np.full(w, yy[-1])]
        yy = np.convolve(pad, ker, mode="same")[w:-w]
        x, y = grid, yy
    return x, y


def transplant(E, H, P):
    """-> (output Sound, segs, Edge-time -> output-time map)"""
    snd = E["snd"]
    segs = time_map(E, H, P) if P["dur"] != "none" else [(0.0, E["dur"], 1.0)]
    tgt = pitch_target(E, H, P) if P["pitch"] != "none" else None
    if tgt is None:
        f0_fn = lambda t, old: old
    else:
        x, y = tgt
        reg = E["med_hz"] if P["register"] == "edge" else H["med_hz"]
        est_t = E["t"]
        est = np.where(E["hz"] > 0, 12 * np.log2(np.maximum(E["hz"], 1) / E["med_hz"]), np.nan)
        # Edge's own syllable medians, for "micro"
        sm = np.full(len(est_t), np.nan)
        for a in E["syl"]:
            k = (est_t >= a["t0"]) & (est_t < a["t1"])
            if a["st"] is not None:
                sm[k] = a["st"]
        mic = np.nan_to_num(est - sm)

        def f0_fn(t, old):
            v = float(np.interp(t, x, y))
            if P["micro"]:
                v += P["micro"] * float(np.interp(t, est_t, mic))
            return reg * 2 ** (v / 12)
    if P["dur"] == "none" and tgt is None:
        out = snd
    else:
        out = resynth_full(snd, f0_fn, dur_points(segs) if P["dur"] != "none" else None)
    return out, segs, mapper(segs)


# ---------------------------------------------------------------- scores we could have at dub time

_POOL = {}


def pool(exclude_speaker, exclude_text):
    """teach_retrieve's bank pool (bank.jsonl as it is now) without the target's sentence and speaker."""
    import teach_retrieve as TR
    if "all" not in _POOL:
        _POOL["all"] = TR.load_bank()
        _POOL["coef"] = TR.fit_dur(_POOL["all"])
    return [u for u in _POOL["all"] if u["speaker_id"] != exclude_speaker and u["text"] != exclude_text]


def template_score(n, emotion):
    """patterns' line template most typical of the emotion (8 points over the line) -> n flat syllables."""
    mj = json.loads((LEARN.parent / "patterns" / "pl_prosody_model.json").read_text())
    ts = mj["templates"]["line"]["templates"]
    t = max(ts, key=lambda x: x["share_of_emotion"].get(emotion, 0))
    y = np.interp(np.linspace(0, 7, n), np.arange(8), t["st"])
    return [[float(v), float(v)] for v in y]


def score_for(fid, H, M, P):
    """-> a pseudo-H: the human's syllable list with st/st0/st1 and length factor f from the chosen source.
    Sources: human (the recording: the ceiling), none, rules (dirg rhythm, no melody), template (patterns' line
    template by emotion + teach's duration model), nn / mean5 (teach_retrieve: nearest / mean of 5 other-speaker,
    other-sentence bank lines), durmodel (teach's duration model only)."""
    import teach_retrieve as TR
    m = M[fid]
    src = P["score"]
    hs = H["syl"]
    out = [dict(h) for h in hs]
    if src == "human":
        d = np.array([max(h["t1"] - h["t0"], 0.02) for h in hs])
        for o, h, f in zip(out, hs, d / d.mean()):
            o["f"] = float(f)
            if not reliable(h):
                o["st"] = None
        return {**H, "syl": out}
    # the target's syllables as teach sees them (vowel-less words merged into the next syllable)
    sy = TR.syllabify(m["raw_text"])
    pl = pool(m["speaker_id"], m["raw_text"])
    if src in ("nn", "mean5", "blend"):
        sc = TR.predict(sy, m["emotion"], pl, coef=_POOL["coef"], k=5, gender=m["gender"],
                        mode={"nn": "nn", "mean5": "mean", "blend": "blend"}[src])["score"]
    elif src == "template":
        f = TR.dur_model(sy, m["emotion"], _POOL["coef"])
        sc = [[a, b, float(ff)] for (a, b), ff in zip(template_score(len(sy), m["emotion"]), f)]
    elif src == "flat":  # monotone at the speaker's median + the duration model: the trivial baseline
        f = TR.dur_model(sy, m["emotion"], _POOL["coef"])
        sc = [[0.0, 0.0, float(ff)] for ff in f]
    elif src == "durmodel":
        f = TR.dur_model(sy, m["emotion"], _POOL["coef"])
        sc = [[None, None, float(ff)] for ff in f]
    else:
        raise ValueError(src)
    # map teach syllables onto ours: ours with a vowel take the next teach syllable, vowel-less ones share it
    k = 0
    vow = [any(c in LANG["vowels"] for c in h["syl"]) for h in hs]
    if sum(vow) != len(sc):
        return None
    for o, v in zip(out, vow):
        a, b, f = sc[min(k, len(sc) - 1)]
        o["st0"], o["st1"] = a, b
        o["st"] = None if a is None else (a + b) / 2
        o["voiced"] = 1.0
        o["f"] = f if v else 0.5 * f
        k += v
    return {**H, "syl": out}


# ---------------------------------------------------------------- measurement

def end_class(sts):
    """Direction of the last voiced syllable against the two voiced ones before it: rise / fall / level (+-1 st)."""
    v = [s for s in sts if s is not None]
    if len(v) < 3:
        return None
    d = v[-1] - np.mean(v[-3:-1])
    return "rise" if d > 1 else "fall" if d < -1 else "level"


def jumps(t, hz):
    """Pitch jumps over 2.5 st between consecutive 10 ms frames, per second of voiced speech."""
    v = hz > 0
    st = 12 * np.log2(np.maximum(hz, 1))
    both = v[1:] & v[:-1]
    n = int((np.abs(np.diff(st))[both] > 2.5).sum())
    return n / max(v.sum() * 0.01, 0.1)


def hnr(snd, spans=None):
    h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
    x = np.array(h.values[0], dtype=float)
    x[x < -100] = np.nan
    if spans is None:
        return float(np.nanmedian(x)) if np.isfinite(x).any() else None
    ts = np.array(h.xs())
    out = []
    for a, b in spans:
        k = (ts >= a) & (ts < b) & np.isfinite(x)
        out.append(float(np.median(x[k])) if k.sum() >= 2 else None)
    return out


def end_move(sts):
    v = [s for s in sts if s is not None]
    return None if len(v) < 3 else float(v[-1] - np.mean(v[-3:-1]))


def measure(out, E, H, tmap, P=None, per_syl=False, text=None):
    """Per-utterance scores of the output against the human target. With text, the output is force-aligned again
    (what a listener gets, PSOLA's real timing); otherwise Edge's spans are mapped through the time map (the intent)."""
    t, hz, _ = track(out)
    vo = hz > 0
    med = float(np.median(hz[vo])) if vo.sum() >= 5 else E["med_hz"]
    st = np.where(vo, 12 * np.log2(np.maximum(hz, 1) / med), np.nan)
    O = None
    if text:
        try:
            A_ = analyse(out, text)
            if len(A_["syl"]) == len(E["syl"]):
                O = [{"t0": r["t0"], "t1": r["t1"]} for r in A_["syl"]]
        except Exception:
            O = None
    if O is None:
        O = [{"t0": tmap(a["t0"]), "t1": tmap(a["t1"])} for a in E["syl"]]
    for r in O:
        _fill(r, t, st)
    hs = H["syl"]
    hs = [h if reliable(h) else {**h, "st": None} for h in hs]
    pair = [(o["st"], h["st"]) for o, h in zip(O, hs) if o["st"] is not None and h["st"] is not None]
    res = {}
    if len(pair) >= 3:
        o, h = np.array(pair).T
        off = np.mean(o - h)
        res["st_mae"] = float(np.mean(np.abs(o - h - off)))
        res["st_corr"] = float(np.corrcoef(o, h)[0, 1]) if np.std(o) > 0 and np.std(h) > 0 else 0.0
        res["range_ratio"] = float((np.percentile(o, 90) - np.percentile(o, 10)) / max(np.percentile(h, 90) - np.percentile(h, 10), 0.5))
    # the within-syllable movement (st1 - st0) error
    mv = [((o["st1"] - o["st0"]), (h["st1"] - h["st0"])) for o, h in zip(O, hs) if o["st"] is not None and h["st"] is not None]
    if mv:
        res["move_mae"] = float(np.mean([abs(x - y) for x, y in mv]))
    do = np.array([max(o["t1"] - o["t0"], 1e-3) for o in O])
    dh = np.array([max(h["t1"] - h["t0"], 1e-3) for h in hs])
    res["dur_abs"] = float(np.mean(np.abs(np.log2(do / dh))))
    res["dur_rel"] = float(np.mean(np.abs(np.log2((do / do.sum()) / (dh / dh.sum())))))
    res["len_ratio"] = float((O[-1]["t1"] - O[0]["t0"]) / (hs[-1]["t1"] - hs[0]["t0"]))
    eo, eh = end_class([o["st"] for o in O]), end_class([h["st"] for h in hs])
    res["end_h"], res["end_o"] = eh, eo
    mo, mh = end_move([o["st"] for o in O]), end_move([h["st"] for h in hs])
    res["end_err"] = None if mo is None or mh is None else abs(mo - mh)
    res["end_ok"] = None if eo is None or eh is None else float(eo == eh)
    res["jumps"] = jumps(t, hz)
    res["hnr"] = hnr(out)
    res["voiced_share"] = float(np.mean([o["voiced"] for o in O]))
    if per_syl:
        hh = hnr(out, [(o["t0"], o["t1"]) for o in O])
        he = hnr(E["snd"], [(a["t0"], a["t1"]) for a in E["syl"]])
        ps = []
        for j, (o, a, h) in enumerate(zip(O, E["syl"], hs)):
            k = (t >= o["t0"]) & (t < o["t1"])
            ps.append({"stretch": (o["t1"] - o["t0"]) / max(a["t1"] - a["t0"], 1e-3),
                       "shift": None if h["st"] is None or a["st"] is None else
                       h["st"] * (P or DEFAULT)["gain"] - a["st"],
                       "hnr_out": hh[j], "hnr_edge": he[j], "jumps": jumps(t[k], hz[k]) if k.sum() > 3 else None,
                       "err": None if o["st"] is None or h["st"] is None else o["st"] - h["st"]})
        res["syl"] = ps
    return res


# ---------------------------------------------------------------- runs

def run(P, split="train", tag=None, keep=False, per_syl=False, quiet=False, realign=False):
    P = {**DEFAULT, **P}
    tag = tag or hashlib.md5(json.dumps(P, sort_keys=True).encode()).hexdigest()[:8]
    M = meta()
    rows = []
    od = LEARN / "out" / tag
    for fid in the_set(split):
        H = human(fid, M)
        E = edge(fid, M, P["rate"])
        if len(E["syl"]) != len(H["syl"]):
            continue
        if P["score"] == "edge":  # Edge's own melody, scaled by gain (Edge's range is ~2x nEMO's)
            Hs = {**H, "syl": [{**h, "st": e["st"], "st0": e["st0"], "st1": e["st1"], "voiced": e["voiced"]}
                               for h, e in zip(H["syl"], E["syl"])]}
        elif P["score"] == "mix":  # Edge's own melody x mix_edge + teach's blend x (1 - mix_edge)
            B_ = score_for(fid, H, M, {**P, "score": "blend"})
            if B_ is None:
                continue
            w = P["mix_edge"]
            mx = lambda x, y: y if x is None else x if y is None else w * x + (1 - w) * y
            Hs = {**B_, "syl": [{**b, "st": mx(e["st"], b["st"]), "st0": mx(e["st0"], b["st0"]),
                                 "st1": mx(e["st1"], b["st1"]), "voiced": 1.0} for b, e in zip(B_["syl"], E["syl"])]}
        else:
            Hs = score_for(fid, H, M, P) if P["score"] != "human" or P["dur"] == "score" else H
        if Hs is None:
            continue
        out, segs, tm = transplant(E, Hs, P)
        r = measure(out, E, H, tm, P, per_syl=per_syl, text=M[fid]["normalized_text"] if realign else None)
        r.update(fid=fid, spk=M[fid]["speaker_id"], emo=M[fid]["emotion"], gender=M[fid]["gender"],
                 n_syl=len(H["syl"]), rate=E["rate"])
        rows.append(r)
        if keep:
            od.mkdir(parents=True, exist_ok=True)
            out.save(str(od / f"{fid}.wav"), "WAV")
    (LEARN / "res").mkdir(exist_ok=True)
    with open(LEARN / "res" / f"{tag}.jsonl", "w") as f:
        f.write(json.dumps({"params": P, "split": split}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = agg(rows)
    if not quiet:
        print(tag, split, fmt(s), flush=True)
    return s


KEYS = ("st_mae", "st_corr", "move_mae", "range_ratio", "dur_rel", "dur_abs", "len_ratio", "end_ok", "end_err", "jumps",
        "hnr")


def agg(rows):
    s = {"n": len(rows)}
    for k in KEYS:
        v = [r[k] for r in rows if r.get(k) is not None]
        s[k] = float(np.mean(v)) if v else None
    return s


def fmt(s):
    return " ".join(f"{k}={s[k]:.3f}" if isinstance(s[k], float) else f"{k}={s[k]}" for k in s)


def summary(names):
    for n in names:
        p = LEARN / "res" / f"{n}.jsonl"
        lines = [json.loads(x) for x in open(p)]
        print(f"{n:28s}", fmt(agg(lines[1:])))


# score source x strength (owner, 22:54: "the whole point is finding the score and using it efficiently")
SCORES = [("S_none", {"dur": "none", "pitch": "none"}),
          ("S_rules", {"dur": "rules", "pitch": "none", "gaps": False})]
for _src in ("human", "nn", "mean5", "template", "blend"):
    for _g in (0.5, 0.75, 1.0):
        SCORES.append((f"S_{_src}_g{_g}", {"score": _src, "dur": "score", "pitch": "slope", "gain": _g, "dgain": _g,
                                            "gaps": False}))
    SCORES.append((f"S_{_src}_pitchonly", {"score": _src, "dur": "none", "pitch": "slope", "gain": 0.75}))
    SCORES.append((f"S_{_src}_duronly", {"score": _src, "dur": "score", "pitch": "none", "dgain": 0.75, "gaps": False}))
for _src in ("human", "mean5", "blend", "durmodel"):
    for _g in (0.25, 0.5, 0.75):
        SCORES.append((f"D_{_src}_e{_g}", {"score": _src, "dur": "score", "pitch": "none", "dgain": _g, "dmix": "edge",
                                           "gaps": False}))
for _g in (0.5, 0.75):
    SCORES.append((f"S_edge_g{_g}", {"score": "edge", "dur": "none", "pitch": "slope", "gain": _g}))
# the recommended use: pitch at 0.75 of the score's deviations, lengths half-way from Edge's own to the score's
for _src in ("blend", "mean5", "human"):
    SCORES.append((f"R_{_src}", {"score": _src, "dur": "score", "dmix": "edge", "dgain": 0.5, "pitch": "slope",
                                 "gain": 0.75, "gaps": False}))
for _w in (0.3, 0.5):
    SCORES.append((f"M_mix{_w}", {"score": "mix", "mix_edge": _w, "dur": "none", "pitch": "slope", "gain": 1.0}))
    SCORES.append((f"M_mix{_w}_d", {"score": "mix", "mix_edge": _w, "dur": "score", "dmix": "edge", "dgain": 0.5,
                                    "pitch": "slope", "gain": 1.0, "gaps": False}))
SCORES.append(("S_flat", {"score": "flat", "dur": "score", "pitch": "slope", "gaps": False}))
SCORES.append(("S_durmodel", {"score": "durmodel", "dur": "score", "pitch": "none", "gaps": False}))

GRID = [
    # baselines
    ("A_edge", {"dur": "none", "pitch": "none"}),
    ("B_rules", {"dur": "rules", "pitch": "none"}),
    ("C_dur_only", {"dur": "human", "pitch": "none"}),
    ("C_pitch_only", {"dur": "none", "pitch": "slope"}),
    # contour inside the syllable
    ("C_flat", {"pitch": "flat"}),
    ("C_slope", {"pitch": "slope"}),
    ("C_full", {"pitch": "full"}),
    ("C_full_lin", {"pitch": "full_lin"}),
    # unvoiced syllables
    ("C_slope_uvedge", {"pitch": "slope", "unvoiced": "edge"}),
    # smoothing
    ("C_slope_sm03", {"pitch": "slope", "smooth": 0.03}),
    ("C_slope_sm06", {"pitch": "slope", "smooth": 0.06}),
    ("C_full_sm03", {"pitch": "full", "smooth": 0.03}),
    # micro movement of Edge kept
    ("C_flat_micro5", {"pitch": "flat", "micro": 0.5}),
    ("C_slope_micro5", {"pitch": "slope", "micro": 0.5}),
    # register
    ("C_slope_reghum", {"pitch": "slope", "register": "human"}),
    # stretch limits
    ("C_slope_s05_2", {"pitch": "slope", "smin": 0.5, "smax": 2.0}),
    ("C_slope_s067_15", {"pitch": "slope", "smin": 0.67, "smax": 1.5}),
    # gaps
    ("C_slope_nogaps", {"pitch": "slope", "gaps": False}),
    ("C_slope_rel", {"pitch": "slope", "dur_rel": True}),
    # Edge rate matched to the human's speech time before PSOLA
    ("A_edge_rm", {"dur": "none", "pitch": "none", "rate": "match"}),
    ("C_slope_rm", {"pitch": "slope", "rate": "match"}),
    ("C_full_rm", {"pitch": "full", "rate": "match"}),
]


def artefacts(split="train", n=16):
    """Uniform PSOLA on whole Edge utterances: time factor x pitch shift -> HNR (dB, vs Edge's own), pitch jumps per
    voiced second, and the pitch actually reached (st) — where PSOLA starts to break, apart from any target error."""
    M = meta()
    rows = []
    for fid in the_set(split)[:n]:
        E = edge(fid, M, 0)
        snd = E["snd"]
        h0, j0 = hnr(snd), jumps(E["t"], E["hz"])
        for f in (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
            for sh in (-8, -4, 0, 4, 8, 12):
                out = resynth_full(snd, lambda t, old: old * 2 ** (sh / 12), [(snd.xmin, f), (snd.xmax, f)])
                t, hz, _ = track(out)
                v = hz > 0
                got = float(12 * np.log2(np.median(hz[v]) / E["med_hz"])) if v.sum() > 5 else None
                rows.append({"fid": fid, "f": f, "sh": sh, "dhnr": (hnr(out) or 0) - (h0 or 0),
                             "djumps": jumps(t, hz) - j0, "got": got, "voiced": float(v.mean() / max((E["hz"] > 0).mean(), 1e-3))})
    (LEARN / "res").mkdir(exist_ok=True)
    (LEARN / "res" / "artefacts.json").write_text(json.dumps(rows))
    import itertools
    print("factor shift  dHNR  dJumps  reached  voiced")
    for f, sh in itertools.product(sorted({r["f"] for r in rows}), sorted({r["sh"] for r in rows})):
        x = [r for r in rows if r["f"] == f and r["sh"] == sh]
        g = [r["got"] for r in x if r["got"] is not None]
        print(f"{f:5.2f} {sh:+4d} {np.mean([r['dhnr'] for r in x]):6.2f} {np.mean([r['djumps'] for r in x]):6.2f} "
              f"{np.mean(g):7.2f} {np.mean([r['voiced'] for r in x]):6.2f}")


def vcbatch(P, n=16, n_ctrl=4):
    """Chatterbox VC batch for the coordinator (jmpc): n transplanted focus clips + n_ctrl Edge-alone controls, each
    with the reference = ANOTHER sentence by the same nEMO speaker (no prosody leak from the same sentence).
    -> LEARN/vc-in/{src,ref}/*.wav + manifest.json [{src, ref, out}] (paths relative to vc-in, outputs to vc-out)."""
    import shutil
    P = {**DEFAULT, **P}
    M = meta()
    S = json.loads((LEARN / "set.json").read_text())
    vi = LEARN / "vc-in"
    (vi / "src").mkdir(parents=True, exist_ok=True)
    (vi / "ref").mkdir(parents=True, exist_ok=True)
    man = []
    for k, fid in enumerate(S["focus"][:n]):
        H, E = human(fid, M), edge(fid, M, P["rate"])
        if len(E["syl"]) != len(H["syl"]):
            continue
        out, _, _ = transplant(E, H, P)
        out.save(str(vi / "src" / f"{fid}__abs.wav"), "WAV")
        ref = S["vc_ref"][fid]
        shutil.copyfile(NEMO / "wav" / f"{ref}.wav", vi / "ref" / f"{ref}.wav")
        man.append({"src": f"src/{fid}__abs.wav", "ref": f"ref/{ref}.wav", "out": f"{fid}__abs.wav"})
        if k < n_ctrl:
            E["snd"].save(str(vi / "src" / f"{fid}__edge.wav"), "WAV")
            man.append({"src": f"src/{fid}__edge.wav", "ref": f"ref/{ref}.wav", "out": f"{fid}__edge.wav"})
    (vi / "manifest.json").write_text(json.dumps({"params": P, "items": man}, indent=1))
    print(len(man), "items ->", vi)


def vcmeasure():
    """VC outputs (LEARN/vc-out/<out>) against their PSOLA sources and the human: per-syllable st slope out~src (1 = VC
    keeps the movement, <1 flattens; the compensation gain is 1/slope), st_mae vs the human before/after VC."""
    M = meta()
    man = json.loads((LEARN / "vc-in" / "manifest.json").read_text())["items"]
    rows = []
    for it in man:
        po = LEARN / "vc-out" / it["out"]
        if not po.exists():
            continue
        fid, kind = it["out"][:-4].split("__")
        text = M[fid]["normalized_text"]
        H = human(fid, M)
        S_ = analyse(parselmouth.Sound(str(LEARN / "vc-in" / it["src"])), text)
        O_ = analyse(parselmouth.Sound(str(po)), text)
        pr = [(o["st"], s_["st"], h["st"]) for o, s_, h in zip(O_["syl"], S_["syl"], H["syl"])
              if None not in (o["st"], s_["st"], h["st"])]
        if len(pr) < 3 or len(O_["syl"]) != len(H["syl"]):
            continue
        o, s_, h = np.array(pr).T
        sl = float(np.polyfit(s_, o, 1)[0])
        mae = lambda x, y: float(np.mean(np.abs(x - y - np.mean(x - y))))
        rows.append({"fid": fid, "kind": kind, "slope": sl, "mae_src_h": mae(s_, h), "mae_vc_h": mae(o, h),
                     "mae_vc_src": mae(o, s_), "range_src": float(np.ptp(s_)), "range_vc": float(np.ptp(o)),
                     "med_src": S_["med_hz"], "med_vc": O_["med_hz"]})
    (LEARN / "res" / "vc.json").write_text(json.dumps(rows, indent=1))
    for k in ("abs", "edge"):
        x = [r for r in rows if r["kind"] == k]
        if x:
            print(k, len(x), {q: round(float(np.median([r[q] for r in x])), 2) for q in x[0] if q not in ("fid", "kind")})


# ---------------------------------------------------------------- formants (owner, 23:30)

def formant_tracks(snd, gender):
    """Burg formants every 5 ms: -> times, F[3, n] (Hz, nan where undefined)."""
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5,
                             maximum_formant=5000 if gender == "male" else 5500, window_length=0.025)
    ts = np.array(fm.xs())
    F = np.array([[fm.get_value_at_time(k, t) or np.nan for t in ts] for k in (1, 2, 3)], dtype=float)
    return ts, F


def syl_formants(ts, F, syl):
    """Per syllable: F1-F3 median over the nucleus' middle half, and F2 slopes (Hz/s) over its first / last 30 %."""
    out = []
    for r in syl:
        n0, n1 = r["n0"], r["n1"]
        a, b = n0 + 0.25 * (n1 - n0), n1 - 0.25 * (n1 - n0)
        k = (ts >= a) & (ts <= b)
        med = [float(np.nanmedian(F[j][k])) if k.sum() and np.isfinite(F[j][k]).any() else None for j in range(3)]
        d = r["t1"] - r["t0"]

        def slope(x0, x1):
            q = (ts >= x0) & (ts <= x1) & np.isfinite(F[1])
            return float(np.polyfit(ts[q], F[1][q], 1)[0]) if q.sum() >= 3 else None
        out.append({"v": next((c for c in r["syl"] if c in LANG["vowels"]), None), "F": med,
                    "s_in": slope(r["t0"], r["t0"] + 0.3 * d), "s_out": slope(r["t1"] - 0.3 * d, r["t1"]),
                    "dur": d})
    return out


SPEC_CONFIGS = {
    "edge": None,
    "g0.5": {"score": "human", "dur": "score", "pitch": "slope", "gain": 0.5, "dgain": 0.5, "gaps": False},
    "g0.75": {"score": "human", "dur": "score", "pitch": "slope", "gain": 0.75, "dgain": 0.75, "gaps": False},
    "g1.0": {"score": "human", "dur": "score", "pitch": "slope", "gain": 1.0, "dgain": 1.0, "gaps": False},
    "pitch1.0": {"score": "human", "dur": "none", "pitch": "slope", "gain": 1.0},
    "dur1.0": {"score": "human", "dur": "score", "pitch": "none", "dgain": 1.0, "gaps": False},
    "blend": {"score": "blend", "dur": "score", "dmix": "edge", "dgain": 0.5, "pitch": "slope", "gain": 0.75, "gaps": False},
}


def feats_tm(snd):
    """-> (frame times, MFCC[24, n] (c1..c24, no c0), log-mel dB [40, n]), 16 kHz, 25 ms / 10 ms."""
    import torch
    import torchaudio
    x = torch.tensor(snd.values[:1], dtype=torch.float32)
    x = torchaudio.functional.resample(x, int(snd.sampling_frequency), 16000)
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=40, f_max=8000)(x)[0]
    lm = 10 * torch.log10(mel + 1e-10)
    mf = torchaudio.transforms.MFCC(16000, n_mfcc=25, melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40})(x)[0]
    t = np.arange(lm.shape[1]) * 0.01
    # torchaudio's MFCC is a DCT of dB log-mels; MCD's formula expects natural-log cepstra: x ln(10)/10
    return t, mf[1:].numpy() * np.log(10) / 10, lm.numpy()


def warp_frames(t_src, X, spans_src, spans_ref, t_ref):
    """Resample X (frames over t_src) onto the reference frame times t_ref, syllable by syllable (piecewise-linear
    time map with knots at every syllable boundary)."""
    ks = [0.0] + [v for a, b in spans_src for v in (a, b)] + [t_src[-1]]
    kr = [0.0] + [v for a, b in spans_ref for v in (a, b)] + [t_ref[-1]]
    ks, kr = np.maximum.accumulate(ks), np.maximum.accumulate(kr)
    ts = np.interp(t_ref, kr, ks)
    idx = np.clip(np.searchsorted(t_src, ts), 0, X.shape[1] - 1)
    return X[:, idx]


def spec_dist(ref, sig):
    """ref/sig: (snd, analysis). -> per-syllable and line MCD (dB, c1..c24) and log-mel L1 (dB, after removing each
    signal's mean spectrum), over the human's syllable frames."""
    tr, cr, lr = feats_tm(ref[0])
    ts, cs, ls = feats_tm(sig[0])
    sr_ = [(r["t0"], r["t1"]) for r in ref[1]["syl"]]
    ss_ = [(r["t0"], r["t1"]) for r in sig[1]["syl"]]
    cw = warp_frames(ts, cs, ss_, sr_, tr)
    lw = warp_frames(ts, ls, ss_, sr_, tr)
    lr_ = lr - lr.mean(1, keepdims=True)
    lw_ = lw - lw.mean(1, keepdims=True)
    mcd_f = 10 / np.log(10) * np.sqrt(2 * ((cr - cw) ** 2).sum(0))
    l1_f = np.abs(lr_ - lw_).mean(0)
    per = []
    for a, b in sr_:
        k = (tr >= a) & (tr < b)
        per.append((float(mcd_f[k].mean()) if k.any() else None, float(l1_f[k].mean()) if k.any() else None))
    k = (tr >= sr_[0][0]) & (tr < sr_[-1][1])
    return float(mcd_f[k].mean()), float(l1_f[k].mean()), per


def formants(n=12, n_png=6):
    """Spectral distance to the human (MCD, log-mel L1) and formants, for Edge alone and Edge + transfer at several
    strengths, on the focus clips; comparison PNGs on a shared (human) syllable axis."""
    M = meta()
    S = json.loads((LEARN / "set.json").read_text())
    rows, srows = [], []
    png = LEARN / "png"
    png.mkdir(exist_ok=True)
    for k, fid in enumerate(S["focus"][:n]):
        m = M[fid]
        H, E = human(fid, M), edge(fid, M, 0)
        if len(E["syl"]) != len(H["syl"]):
            continue
        snd_h = parselmouth.Sound(str(NEMO / "wav" / f"{fid}.wav"))
        sig = {"human": (snd_h, H), "edge": (E["snd"], E)}
        for nm, P in SPEC_CONFIGS.items():
            if P is None:
                continue
            P = {**DEFAULT, **P}
            Hs = score_for(fid, H, M, P)
            if Hs is None:
                continue
            out, _, _ = transplant(E, Hs, P)
            A_ = analyse(out, m["normalized_text"])
            if len(A_["syl"]) == len(H["syl"]):
                sig[nm] = (out, A_)
                out.save(str(png / f"{fid}__{nm}.wav"), "WAV")
        F_ = {}
        for name, (snd, A_) in sig.items():
            ts, F = formant_tracks(snd, m["gender"])
            F_[name] = (ts, F)
            for j, x in enumerate(syl_formants(ts, F, A_["syl"])):
                e = E["syl"][j]
                x.update(fid=fid, gender=m["gender"], sig=name, j=j,
                         st=A_["syl"][j]["st"], st_edge=e["st"], dur_edge=e["t1"] - e["t0"])
                rows.append(x)
            if name != "human":
                mcd, l1, per = spec_dist(sig["human"], (snd, A_))
                srows.append({"fid": fid, "sig": name, "mcd": mcd, "l1": l1, "per": per,
                              "st_err": [None if a["st"] is None or h["st"] is None or not reliable(h) else a["st"] - h["st"]
                                         for a, h in zip(A_["syl"], H["syl"])]})
        if k < n_png:
            draw(png / f"{fid}.png", [(nm, sig[nm][0], sig[nm][1], F_[nm]) for nm in ("human", "edge", "g1.0", "blend")
                                      if nm in sig], H["syl"])
        print(fid, " ".join(f"{r['sig']}:{r['mcd']:.2f}/{r['l1']:.2f}" for r in srows if r["fid"] == fid), flush=True)
    (LEARN / "res" / "formants.json").write_text(json.dumps(rows))
    (LEARN / "res" / "spectral.json").write_text(json.dumps(srows))
    spectral_report(srows)
    formant_report(rows)


def spectral_report(srows):
    print("signal    MCD dB  logmel-L1 dB  (vs the human, syllable-warped; lower = closer; n lines)")
    for nm in ["edge"] + [k for k in SPEC_CONFIGS if k != "edge"]:
        q = [r for r in srows if r["sig"] == nm]
        if q:
            print(f"  {nm:9s} {np.mean([r['mcd'] for r in q]):6.2f} {np.mean([r['l1'] for r in q]):8.2f}  n={len(q)}")
    # paired: change vs Edge alone per line
    E_ = {r["fid"]: r for r in srows if r["sig"] == "edge"}
    for nm in [k for k in SPEC_CONFIGS if k != "edge"]:
        d = [(r["mcd"] - E_[r["fid"]]["mcd"], r["l1"] - E_[r["fid"]]["l1"]) for r in srows if r["sig"] == nm and r["fid"] in E_]
        if d:
            print(f"  {nm:9s} vs edge: dMCD {np.mean([x[0] for x in d]):+.2f}  dL1 {np.mean([x[1] for x in d]):+.2f}"
                  f"  closer in {sum(x[0] < 0 for x in d)}/{len(d)} lines")


def formant_report(rows):
    R = {}
    for r in rows:
        R[(r["fid"], r["j"], r["sig"])] = r
    # 1. Edge vs corpus speakers, by vowel and gender (nucleus F1/F2 medians)
    print("vowel gender   human F1/F2      edge F1/F2   (median Hz, n)")
    for gnd in ("female", "male"):
        for v in "aeiouy":
            h = [r["F"] for r in rows if r["sig"] == "human" and r["v"] == v and r["gender"] == gnd and None not in r["F"][:2]]
            e = [r["F"] for r in rows if r["sig"] == "edge" and r["v"] == v and r["gender"] == gnd and None not in r["F"][:2]]
            if len(h) >= 3 and len(e) >= 3:
                print(f"  {v} {gnd:6s}  {np.median([x[0] for x in h]):5.0f}/{np.median([x[1] for x in h]):5.0f}"
                      f"  {np.median([x[0] for x in e]):5.0f}/{np.median([x[1] for x in e]):5.0f}  n={len(h)}")
    # 2. PSOLA's formant shift vs the pitch shift and stretch it applied (out vs Edge, same syllable)
    print("PSOLA: |dF1| |dF2| |dF3| (Hz, out vs Edge, same syllable) by |pitch shift| and stretch")
    for g in ("g0.75", "g1.0"):
        xs = []
        for (fid, j, sg), r in R.items():
            if sg != g:
                continue
            e = R.get((fid, j, "edge"))
            if not e or None in r["F"] or None in e["F"] or r["st"] is None or e["st"] is None:
                continue
            xs.append((abs(r["st"] - e["st"]), r["dur"] / max(e["dur"], 1e-3),
                       [abs(a - b) for a, b in zip(r["F"], e["F"])]))
        for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 30)):
            q = [x for x in xs if lo <= x[0] < hi]
            if q:
                print(f"  {g} shift {lo}-{hi} st n={len(q):3d}  " + " ".join(f"{np.median([x[2][i] for x in q]):5.0f}" for i in range(3)))
        for lo, hi in ((0, 0.8), (0.8, 1.25), (1.25, 1.6), (1.6, 9)):
            q = [x for x in xs if lo <= x[1] < hi]
            if q:
                print(f"  {g} stretch {lo}-{hi} n={len(q):3d}  " + " ".join(f"{np.median([x[2][i] for x in q]):5.0f}" for i in range(3)))
    # 3. transitions: |F2 slope| in the first / last 30 % of a syllable, by signal; and vs stretch
    print("F2 transition |slope| (Hz/s), median: in / out")
    for sg in ("human", "edge", "g0.75", "g1.0"):
        q = [r for r in rows if r["sig"] == sg and r["s_in"] is not None and r["s_out"] is not None]
        print(f"  {sg:6s} n={len(q):3d} {np.median([abs(r['s_in']) for r in q]):6.0f} {np.median([abs(r['s_out']) for r in q]):6.0f}")
    for lo, hi in ((0, 0.8), (0.8, 1.25), (1.25, 1.6), (1.6, 9)):
        q = [r for r in rows if r["sig"] == "g1.0" and r["s_in"] is not None and lo <= r["dur"] / max(r["dur_edge"], 1e-3) < hi]
        qe = [R[(r["fid"], r["j"], "edge")] for r in q if R.get((r["fid"], r["j"], "edge")) and R[(r["fid"], r["j"], "edge")]["s_in"] is not None]
        if q and qe:
            print(f"  g1.0 stretch {lo}-{hi} n={len(q):3d}: out {np.median([abs(r['s_in']) for r in q]):6.0f} vs edge {np.median([abs(r['s_in']) for r in qe]):6.0f}")


def draw(path, panels, ref_syl, Hpx=220, pxs=400):
    """Spectrograms (0-5 kHz, linear frequency) stacked, the human on top; every panel is warped onto the HUMAN's time
    axis syllable by syllable, so a column is the same syllable position in all panels. Overlaid: F1-F3 (red / orange
    / yellow dots), pitch (cyan, log 70-400 Hz bottom-to-top), syllable boundaries with labels."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        font = None
    sr_ = [(r["t0"], r["t1"]) for r in ref_syl]
    T = panels[0][1].xmax
    W = int(T * pxs)
    tw = np.arange(W) / pxs
    imgs = []
    for name, snd, A_, (ts, F) in panels:
        ss_ = [(r["t0"], r["t1"]) for r in A_["syl"]]
        ks = np.maximum.accumulate([0.0] + [v for a, b in ss_ for v in (a, b)] + [snd.xmax])
        kr = np.maximum.accumulate([0.0] + [v for a, b in sr_ for v in (a, b)] + [T])
        to_sig = lambda t: np.interp(t, kr, ks)
        to_ref = lambda t: np.interp(t, ks, kr)
        sp = snd.to_spectrogram(window_length=0.008, maximum_frequency=5000, time_step=0.0025)
        X = 10 * np.log10(np.maximum(np.array(sp.values), 1e-12))
        X = np.clip((X - (X.max() - 60)) / 60, 0, 1)
        tx = np.array(sp.xs())
        col = np.clip(np.searchsorted(tx, to_sig(tw)), 0, X.shape[1] - 1)
        row = np.clip((np.arange(Hpx)[::-1] / Hpx * X.shape[0]).astype(int), 0, X.shape[0] - 1)
        g = (255 * (1 - X[row][:, col])).astype(np.uint8)
        im = Image.fromarray(g, "L").convert("RGB")
        d = ImageDraw.Draw(im)
        tr = to_ref(ts)
        for j, c in enumerate(((230, 30, 30), (240, 140, 0), (200, 180, 0))):
            for t, f in zip(tr, F[j]):
                if np.isfinite(f) and f < 5000:
                    x, y = int(t * pxs), int(Hpx - f / 5000 * Hpx)
                    d.rectangle([x, y, x + 1, y + 1], fill=c)
        t, hz, _ = track(snd)
        t = to_ref(t)
        for a, b, fa, fb in zip(t, t[1:], hz, hz[1:]):
            if fa > 0 and fb > 0:
                ya, yb = [int(Hpx - np.log(f / 70) / np.log(400 / 70) * Hpx) for f in (fa, fb)]
                d.line([int(a * pxs), ya, int(b * pxs), yb], fill=(0, 170, 220), width=2)
        for r, (a, _) in zip(A_["syl"], sr_):
            d.line([int(a * pxs), 0, int(a * pxs), Hpx], fill=(120, 120, 255))
            d.text((int(a * pxs) + 2, 2), r["syl"], fill=(0, 0, 160), font=font)
        d.text((4, Hpx - 14), name, fill=(0, 0, 0), font=font)
        imgs.append(im)
    out = Image.new("RGB", (W, sum(i.height + 4 for i in imgs)), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + 4
    out.save(path)


def main():
    a = sys.argv[1:]
    cmd = a[0]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == "select":
        select(*(int(x) for x in a[1:3]))
    elif cmd == "prep":
        M = meta()
        rate = opt("--rate", "0")
        rate = rate if rate == "match" else int(rate)
        for n, fid in enumerate(the_set(opt("--split", "all"))):
            human(fid, M)
            e = edge(fid, M, rate)
            print(n, fid, e["rate"], len(e["syl"]), len(human(fid, M)["syl"]), flush=True)
    elif cmd == "run":
        P = json.loads(a[1])
        run(P, opt("--split", "train"), opt("--tag"), "--keep" in a, "--syl" in a, realign="--realign" in a)
    elif cmd in ("grid", "scores"):
        only = opt("--only")
        for tag, P in (GRID if cmd == "grid" else SCORES):
            if only and not re.search(only, tag):
                continue
            run(P, opt("--split", "train"), tag + "_" + opt("--split", "train") + ("_ra" if "--realign" in a else ""),
                "--keep" in a, realign="--realign" in a)
    elif cmd == "artefacts":
        artefacts(opt("--split", "train"), int(opt("--n", "16")))
    elif cmd == "vcbatch":
        vcbatch(json.loads(a[1]))
    elif cmd == "vcmeasure":
        vcmeasure()
    elif cmd == "formants":
        formants(int(opt("--n", "12")), int(opt("--png", "6")))
    elif cmd == "formant_report":
        formant_report(json.loads((LEARN / "res" / "formants.json").read_text()))
    elif cmd == "summary":
        summary(a[1:])


if __name__ == "__main__":
    main()
