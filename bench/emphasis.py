"""Word emphasis experiment: which Polish words carry the stress, and making the TTS stress them.

  words  (faster-whisper venv)  ORIG word timings: Whisper on the actor's line from the vocals stem
         emphasis.py words VOCALS.wav SCRIPT.json OUT --ids 1,3
  apply  (edge venv)            acoustic prominence of the actor's words -> LLM maps them onto the Polish line
         (Polish word order and stress, not a copy of the English melody) -> Edge TTS with word timings ->
         Praat PSOLA: the "energy" transform of prosody_transfer.py plus, on each stressed word, a pitch bump
         (+3 semitones, raised cosine), +4 dB and 15 % longer
         emphasis.py apply VOCALS.wav SCRIPT.json OUT --ids 1,3 --llm "claude -p --model haiku"
"""
import argparse
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path


def cmd_words(a):
    import numpy as np
    from faster_whisper import WhisperModel
    units = {u["id"]: u for u in json.load(open(a.script))}
    m = WhisperModel("medium", device="cpu", compute_type="int8")
    res = {}
    for i in [int(x) for x in a.ids.split(",")]:
        u = units[i]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(u["start"] - 0.2), "-t",
                              str(u["end"] - u["start"] + 0.4), "-i", a.vocals, "-ac", "1", "-ar", "16000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        segs, _ = m.transcribe(np.frombuffer(raw, np.float32), language="en", word_timestamps=True,
                               vad_filter=False, condition_on_previous_text=False)
        res[i] = [{"w": w.word.strip(), "s": round(w.start - 0.2, 3), "e": round(w.end - 0.2, 3)}
                  for s in segs for w in s.words]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "words-en.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: " ".join(w["w"] for w in v) for k, v in res.items()}, ensure_ascii=False))


PROMPT = """You direct a Polish voice actor. For each line you get the English original as the actor said it, with
the words he/she stressed audibly in *asterisks* (measured from pitch and loudness), and the Polish translation.
Choose the 1-2 Polish words that should carry the stress so that the Polish line says the same thing with the same
intent. Follow natural Polish stress and word order, do not copy English positions blindly; names and the word
carrying the question or the contrast usually take it.
Lines:
{lines}
Reply with only JSON: {{"ID": ["word", ...], ...}} using words exactly as they appear in the Polish line."""


def cmd_apply(a):
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    sys.path.insert(0, str(Path(__file__).parent))
    import prosody_transfer as pt
    import edge_tts
    out = Path(a.out)
    units = {u["id"]: u for u in json.load(open(a.script))}
    words_en = {int(k): v for k, v in json.load(open(out / "words-en.json")).items()}
    ids = [int(x) for x in a.ids.split(",")]

    # 1. actor's prominent words: pitch peak + loudness per word, z-scored within the line
    marked, prom = {}, {}
    for i in ids:
        u, ws = units[i], words_en.get(i, [])
        orig = pt.load(a.vocals, u["start"], u["end"] - u["start"])
        t, f = pt.f0_track(orig)
        x = orig.values[0]
        sr = orig.sampling_frequency
        feats = []
        for w in ws:
            sel = (t >= w["s"]) & (t <= w["e"]) & (f > 0)
            st = float(np.max(12 * np.log2(f[sel]))) if sel.any() else np.nan
            seg = x[int(max(0, w["s"]) * sr):int(max(w["e"], w["s"] + 0.02) * sr)]
            db = float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)) if len(seg) else np.nan
            feats.append((st, db))
        arr = np.array(feats, float)
        z = np.zeros(len(ws))
        for c in range(2):
            col = arr[:, c] if len(ws) else np.array([])
            ok = ~np.isnan(col)
            if ok.sum() > 1 and np.nanstd(col) > 0:
                z[ok] += (col[ok] - np.nanmean(col)) / np.nanstd(col)
        top = set(np.argsort(-z)[:2]) if len(ws) > 2 else set(range(len(ws)))
        marked[i] = " ".join(f"*{w['w']}*" if k in top and z[k] > 0.5 else w["w"] for k, w in enumerate(ws)) \
            or u["text"]
        prom[i] = [round(float(v), 2) for v in z]

    # 2. LLM maps the stress onto the Polish line
    lines = "\n".join(f'{i}: EN "{marked[i]}" | PL "{units[i]["say"]}"' for i in ids)
    raw = subprocess.run(a.llm, shell=True, input=PROMPT.format(lines=lines), capture_output=True, text=True).stdout
    stress = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))

    # 3. TTS with word timings, then energy + word emphasis
    async def tts(text, voice, path):
        c = edge_tts.Communicate(text, voice, boundary="WordBoundary")
        wb, audio = [], bytearray()
        async for ch in c.stream():
            if ch["type"] == "audio":
                audio += ch["data"]
            elif ch["type"] == "WordBoundary":
                wb.append({"w": ch["text"], "s": ch["offset"] / 1e7, "e": (ch["offset"] + ch["duration"]) / 1e7})
        path.write_bytes(bytes(audio))
        return wb

    base = json.load(open(out / "report.json")) if (out / "report.json").exists() else []
    energy = {r["id"]: r for r in base}
    report = []
    for i in ids:
        u = units[i]
        g = "m" if u["voice_key"].endswith(a.male) else "f"
        wb = asyncio.run(tts(u["say"], pt.VOICE[g], out / f"{i:03d}-edge-wb.mp3"))
        snd = pt.load(out / f"{i:03d}-edge-wb.mp3")
        st_t = pt.stats(snd)
        e = energy.get(i, {"level_st": 0, "range_x": 1, "gain_db": 0})
        want = {w.lower().strip(".,?!") for w in stress.get(str(i), [])}
        spans = [(w["s"], w["e"]) for w in wb if w["w"].lower().strip(".,?!") in want]

        def bump(t):
            v = 0.0
            for s, en in spans:
                if s <= t <= en:
                    v = max(v, 0.5 - 0.5 * np.cos(2 * np.pi * (t - s) / max(en - s, 1e-3)))
            return v

        def f0(t, hz):
            st = 12 * np.log2(hz)
            return 2 ** ((st_t["med"] + (st - st_t["med"]) * e["range_x"] + e["level_st"] + 3 * bump(t)) / 12)
        m = call(snd, "To Manipulation", 0.01, 70, 500)
        old = call(m, "Extract pitch tier")
        new = call("Create PitchTier", "new", snd.xmin, snd.xmax)
        for k in range(1, call(old, "Get number of points") + 1):
            t = call(old, "Get time from index", k)
            call(new, "Add point", t, float(f0(t, call(old, "Get value at index", k))))
        call([m, new], "Replace pitch tier")
        dur = call("Create DurationTier", "dur", snd.xmin, snd.xmax)
        call(dur, "Add point", snd.xmin, 1.0)
        for s, en in spans:
            for t, v in ((s - 0.02, 1.0), (s, 1.15), (en, 1.15), (en + 0.02, 1.0)):
                call(dur, "Add point", max(snd.xmin, t), v)
        call([m, dur], "Replace duration tier")
        res = call(m, "Get resynthesis (overlap-add)")
        # loudness: +4 dB on stressed words (time axis stretched by 15 % inside them)
        y = res.values[0].copy()
        sr = res.sampling_frequency
        shift = 0.0
        for s, en in sorted(spans):
            a0, a1 = s + shift, en + shift + 0.15 * (en - s)
            shift += 0.15 * (en - s)
            n0, n1 = int(a0 * sr), int(a1 * sr)
            ramp = np.ones(max(0, n1 - n0))
            r = min(len(ramp) // 4, int(0.03 * sr))
            if r:
                ramp[:r], ramp[-r:] = np.linspace(0, 1, r), np.linspace(1, 0, r)
            y[n0:n1] *= 1 + (10 ** (4 / 20) - 1) * ramp[:len(y[n0:n1])]
        pt.save(parselmouth.Sound(y, sr), out / f"{i:03d}-4-nacisk.wav", e["gain_db"])
        report.append({"id": i, "en_marked": marked[i], "pl_stress": stress.get(str(i), []), "found": len(spans),
                       "prominence": prom[i]})
    (out / "emphasis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps([{k: r[k] for k in ("id", "en_marked", "pl_stress", "found")} for r in report],
                     ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["words", "apply"])
    ap.add_argument("vocals")
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--llm", default="claude -p --model haiku")
    ap.add_argument("--male", default="spk1")
    a = ap.parse_args()
    {"words": cmd_words, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
