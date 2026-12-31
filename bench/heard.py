"""What is really HEARD in a clip: speech recognition which is not told the text (the owner, 2026-12-31: H can break on a line, did you check what is heard there? The report measured tempo, holes and pitch, never the words).
heard(file, text) -> dict(heard, off, unclear, extra): off = share of letters different from the text (0 = the same, lower is better); unclear = words the recogniser was under 50 % sure of; extra = seconds of sound before the first or after the last word it heard (a scrap of the sample, a tail).
Usage alone (venv/od): heard.py DIR TEXTS.json [PATTERN]. The recogniser (faster-whisper small, Polish forced) guesses whole words from sense: it can repair a badly said word, so "the same" is no proof of good pronunciation; wrong or missing words are a strong hint of a broken clip."""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
M = []
def norm(s):  # by sound, not spelling: "na górze" = "nagóże"; trz stays apart from cz ("Czech" for "trzech" is a real mistake)
    s = re.sub(r"[^\wąćęłńóśźż]", "", s.lower())
    for x, y in (("rz", "ż"), ("ch", "h"), ("ó", "u")): s = s.replace(x, y)
    return re.sub("ę$", "e", s)


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a):
        q = [i + 1]
        for j, y in enumerate(b): q.append(min(p[j + 1] + 1, q[j] + 1, p[j] + (x != y)))
        p = q
    return p[-1]


def digits(m):  # numbers must come out as words: "ze sześciu, siedmiu" written "6-7" looked like a broken clip (2026-12-31)
    if not hasattr(m, "digits"): m.digits = [i for t, i in m.hf_tokenizer.get_vocab().items() if re.search(r"\d", t) and "<" not in t]
    return m.digits


def heard(f, text, language="pl"):
    from scipy.signal import resample_poly
    if not M:
        from faster_whisper import WhisperModel
        M.append(WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True))
    x, r = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = resample_poly(x, 16000, r).astype("float32"); pad = 4000
    s, _ = M[0].transcribe(np.pad(x, pad), language=language, beam_size=1, condition_on_previous_text=False, temperature=0., word_timestamps=True, suppress_tokens=[-1] + digits(M[0])); s = list(s); W = [w for q in s for w in q.words]
    h = " ".join(q.text.strip() for q in s); a, b = norm(text), norm(h); k = 160; e = 10 * np.log10((x[:len(x) // k * k].reshape(-1, k) ** 2).mean(1) + 1e-12); on = np.flatnonzero(e > e.max() - 30) / 100
    out = 0. if not W else max(W[0].start - pad / 16000 - on[0], on[-1] - (W[-1].end - pad / 16000), 0.)
    return dict(heard=h, off=round(dist(a, b) / max(len(a), 1), 2), unclear=[w.word.strip() for w in W if w.probability < .5], extra=round(float(out), 2))


if __name__ == "__main__":
    D = Path(sys.argv[1]).expanduser(); T = json.load(open(Path(sys.argv[2]).expanduser())); R = {}
    for f in sorted(D.glob(sys.argv[3] if len(sys.argv) > 3 else "*.wav")): R[f.stem] = heard(f, T[f.name[:4]]); print(f.stem, R[f.stem], flush=True)
    json.dump(R, open(D / "heard.json", "w"), ensure_ascii=False, indent=1)
