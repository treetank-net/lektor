"""How sure a speech recogniser is of each word, given the right text (whisper small, forced). Usage (venv fw): x BENCH -> corpora/play/stt.json. Reads say.json from play_say.py.
Each word is cut out and judged ALONE: inside a sentence the recogniser guesses it from the context (the second "palisz" of "Jak palisz? jak palisz?" got 0.99 there, 0.13 for its first piece alone).
Words of 4+ letters from the places judged by the owner, plus 250 others of the same characters picked at random as the norm. p = geometric mean of the probabilities of the word's pieces, 0 to 1, high = clear AND a common word,
so words are compared after taking away what the number of letters explains. The window is WIN hundredths of a second instead of whisper's 30 s, for speed."""
import json, random, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
C = Path(sys.argv[2]) / "corpora/play"; D = sorted((C.parent / "dulska").glob("*.mp3"))


def init():
    global M, T
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer
    M = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True); T = Tokenizer(M.hf_tokenizer, True, task="transcribe", language="pl")


WIN = 400


def one(o, win=WIN):
    a, b = o["t0"] - .08, o["t1"] + .08
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", str(D[o["act"]]), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    f = M.feature_extractor(x, padding=0)[:, :win]; n = f.shape[1]; f = np.pad(f, ((0, 0), (0, win - n)), constant_values=f.min()); w = T.encode(" " + o["w"].capitalize())
    p = M.model.align(M.encode(f), T.sot_sequence, [w], [n])[0].text_token_probs; return dict(act=o["act"], t0=o["t0"], who=o["who"], w=o["w"], label=o["label"], p=float(np.exp(np.mean(np.log(np.array(p) + 1e-4)))))


if __name__ == "__main__":
    A = [o for o in json.load(open(C / "say.json")) if len(o["w"]) > 3]; J = [o for o in A if o["label"]]; who = {o["who"] for o in J}; R = [o for o in A if not o["label"] and o["who"] in who]; random.Random(0).shuffle(R)
    with Pool(4, init) as p: O = p.map(one, J + R[:250], chunksize=8)
    json.dump(O, open(C / "stt.json", "w"), ensure_ascii=False); l = np.array([len(o["w"]) for o in O]); y = np.log(np.array([o["p"] for o in O]) + 1e-3); y = y - np.polyval(np.polyfit(l, y, 1), l)
    for k in ("anger", "other", ""): q = np.array([o["label"] == k for o in O]); print(f"{k or 'rest':6s} {q.sum():4d} words  p median {np.median([o['p'] for o, z in zip(O, q) if z]):.2f}   log p, length evened out: {y[q].mean():+.2f} +- {y[q].std() / q.sum() ** .5:.2f}")
    print("least clear angry words:", ", ".join(f"{o['w']} {o['p']:.2f}" for v, o in sorted(((v, o) for v, o in zip(y, O) if o["label"] == "anger"), key=lambda q: q[0])[:12]))
