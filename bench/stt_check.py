"""Can speech-to-text confidence judge the dub? (owner 2026-12-23 09:38) Whisper's probability per word, forced Polish, no
prompt. (venv/fw) stt_check.py MODEL -> learn/stt/MODEL.json {clip: {words: [[word, p]], logp, pl}}"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
B = Path("~/.cache/lektor-bench").expanduser()
name = sys.argv[1]
m = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=2, num_workers=3)
O = B / "learn/owner"
P, G = [], json.load(open(B / "learn/rfix/gop.json"))
for i, v, *_ in (l.split() for l in open(O / "ratings-20261223b-four.txt")):
    P += [B / f"learn/four/{d}/{i.zfill(4)}-{v}.wav" for d in ("vc-out", "vc-in/src")]
for g, i, _ in (l.split() for l in open(O / "ratings-20261223.txt")):
    a = g.split("__")
    P.append(B / (f"learn/cross/vc-out/{a[0]}-{i}__{a[1]}.wav" if len(a) > 1 else f"learn/abs/transplant/{g}/{i}.wav"))
for i, v, *_ in (l.split() for l in open(O / "ratings-20261223c-r.txt")):
    k = 0 if v == "film" else max(range(3), key=lambda k: min(x[1] for x in G[f"{i}|{v}|{k}"]["r"]))  # as r_page.py
    P.append(B / f"learn/rfix/vc-out/{i}-{v}-{k}.wav")


def one(p):
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32)
    s, _ = m.transcribe(x, language="pl", beam_size=1, temperature=0.0, word_timestamps=True, condition_on_previous_text=False)
    s = list(s)
    return str(p.relative_to(B / "learn")), {"words": [[w.word.strip(), round(w.probability, 3)] for q in s for w in q.words],
                                            "logp": float(np.mean([q.avg_logprob for q in s])) if s else -9}


out = B / "learn/stt"
out.mkdir(exist_ok=True)
f = out / f"{name}.json"
R = json.loads(f.read_text()) if f.exists() else {}
todo = [p for p in P if str(p.relative_to(B / "learn")) not in R]
with ThreadPoolExecutor(3) as ex:
    for n, (k, r) in enumerate(ex.map(one, todo)):
        R[k] = r
        if n % 10 == 9 or n == len(todo) - 1:
            f.write_text(json.dumps(R, ensure_ascii=False))
print(name, len(todo), "of", len(P))
