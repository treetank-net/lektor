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
