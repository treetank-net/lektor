"""Make test subtitles for a public-domain clip: Whisper (English) -> en.srt + words.json, then LLM -> pl.srt.

Usage:
  python make_test_subs.py resegment OUTDIR                   # en.srt from words.json (subtitle-sized cues)
  python make_test_subs.py transcribe CLIP OUTDIR [model]     # faster-whisper venv
  python make_test_subs.py translate OUTDIR "claude -p --model haiku"   # any python, stdlib only

words.json holds word-level timings (start, end, word), usable later as lektor's --timings (speech intervals).
The archive.org ASR subtitles of the clip are too poor to test with, hence this step.
"""
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path


def ts(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")


def write_srt(path, cues):
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['text']}\n\n")


def transcribe(clip, outdir, model_name="medium"):
    from faster_whisper import WhisperModel
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", clip, "-ac", "1", "-ar", "16000", "-f", "f32le",
                          "-"], capture_output=True, check=True).stdout  # PyAV in this venv breaks on some files
    segs, info = model.transcribe(np.frombuffer(pcm, np.float32), language="en", beam_size=5, word_timestamps=True, vad_filter=False)
    cues, words = [], []
    for s in segs:
        cues.append({"start": s.start, "end": s.end, "text": s.text.strip()})
        words += [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])]
    write_srt(outdir / "en.srt", cues)
    (outdir / "words.json").write_text(json.dumps(words), encoding="utf-8")
    print(json.dumps({"model": model_name, "cues": len(cues), "words": len(words), "audio_s": info.duration,
                      "seconds": round(time.perf_counter() - t0, 1)}))


def resegment(outdir, gap=0.45, max_s=6.0, max_chars=84):
    """Whisper's VAD mode can return ~30 s segments without punctuation; rebuild subtitle-sized cues from the word
    timings: break at a pause >= gap, or before a cue would exceed max_s / max_chars."""
    words = json.loads((outdir / "words.json").read_text(encoding="utf-8"))
    cues, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] >= gap or w["end"] - cur[0]["start"] > max_s
                    or len("".join(x["word"] for x in cur)) + len(w["word"]) > max_chars):
            cues.append(cur)
            cur = []
        cur.append(w)
    if cur:
        cues.append(cur)
    old = outdir / "en.srt"
    if old.exists() and not (outdir / "en.whisper.srt").exists():
        old.rename(outdir / "en.whisper.srt")
    write_srt(old, [{"start": c[0]["start"], "end": c[-1]["end"], "text": "".join(x["word"] for x in c).strip()}
                    for c in cues])
    print(json.dumps({"cues": len(cues)}))


PROMPT = """Translate these English film subtitles into natural Polish subtitles (as a professional Polish subtitle
translator would: concise, spoken register, consistent names). Use the neighbouring lines for context. Keep one
output item per input item with the same id.
Input JSON (id, text):
{items}
Reply with only a JSON array of {{"id": int, "pl": str}}."""


def parse_srt(path):
    cues = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8").strip()):
        lines = block.split("\n")
        a, b = lines[1].split(" --> ")
        cues.append({"a": a, "b": b, "text": " ".join(lines[2:])})
    return cues


def translate(outdir, cmd, batch=60):
    cues = parse_srt(outdir / "en.srt")
    out = {}
    for i in range(0, len(cues), batch):
        items = json.dumps([{"id": j, "text": c["text"]} for j, c in enumerate(cues[i:i + batch], i)],
                           ensure_ascii=False)
        r = subprocess.run(shlex.split(cmd), input=PROMPT.format(items=items), capture_output=True, text=True,
                           timeout=900, cwd=str(outdir))
        m = re.search(r"\[.*\]", r.stdout, re.S)
        for row in json.loads(m[0]):
            out[row["id"]] = row["pl"]
        print(f"translated {min(i + batch, len(cues))}/{len(cues)}", flush=True)
    with open(outdir / "pl.srt", "w", encoding="utf-8") as f:
        for j, c in enumerate(cues):
            f.write(f"{j + 1}\n{c['a']} --> {c['b']}\n{out.get(j, c['text'])}\n\n")
    print(json.dumps({"cues": len(cues), "missing": sum(1 for j in range(len(cues)) if j not in out)}))


if __name__ == "__main__":
    if sys.argv[1] == "resegment":
        resegment(Path(sys.argv[2]))
    elif sys.argv[1] == "transcribe":
        transcribe(sys.argv[2], Path(sys.argv[3]), *(sys.argv[4:5]))
    else:
        translate(Path(sys.argv[2]), sys.argv[3])
