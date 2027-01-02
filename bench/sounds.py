"""Which SOUNDS are heard in a clip, without guessing words: "nieplawda" for "Nieprawda", "s" for "sz". heard.py cannot see this: its recogniser repairs a badly said word from sense (the owner heard both by ear, 2027-01-02).
Model: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0, 1.3 GB, models/phonemes), many languages, sounds in IPA. The expected sounds come from Polish spelling by the rules below. Only swaps between FAMILIES are told, the finer ones (ś for sz, e for y) are beyond it:
  r <-> l | lisp: sz ż cz dż ś ź ć dź said as s z c dz | the reverse: s z c dz said as sz ...
sounds(file, text) -> dict(said, faults=[(word, kind, wanted, heard)], rate = faults / places where such a sound was due). One place may be the model's own mistake: read the rate over many lines of a voice, or a fault which repeats.
Usage (venv/od, from bench/): sounds.py TEXTS.json(name -> text) FILE.wav ..."""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
M = []
MODEL = Path("~/.cache/lektor-bench/models/phonemes").expanduser()
SPELL = [("dzi(?=[aeouąęó])", "X"), ("dzi", "Xi"), ("dź", "X"), ("dż", "X"), ("dz", "Z"), ("ci(?=[aeouąęó])", "X"), ("ci", "Xi"), ("si(?=[aeouąęó])", "X"), ("si", "Xi"), ("zi(?=[aeouąęó])", "X"), ("zi", "Xi"), ("sz|cz|rz|ż|ś|ź|ć", "X"), ("ch", "h"), ("[sczZ]", "S"), ("ł", "w"), ("ó", "u"), ("ą", "o"), ("ę", "e"), ("ń", "n"), ("y", "i"), ("w", "v")]  # X = the hushing family, S = the hissing one
FAMILY = {**{x: "X" for x in "ʃ ʒ ɕ ʑ ʂ ʐ tʃ dʒ tɕ dʑ tʂ dʐ".split()}, **{x: "S" for x in "s z ts dz s̪ z̪ θ ð".split()}, **{x: "r" for x in "r ɹ ɾ ʁ ɻ ʀ r̝ rr".split()}, **{x: "l" for x in "l ʎ ɫ ɭ".split()}}
KIND = {("r", "l"): "l instead of r", ("l", "r"): "r instead of l", ("X", "S"): "lisp", ("S", "X"): "s said as sz"}


def wanted(text):  # -> [(sound, word)]
    o = []
    for w in re.findall(r"[a-ząćęłńóśźż]+", text.lower()):
        q = w.replace("ł", "\0")
        for a, b in SPELL: q = re.sub(a, b, q) if a != "ł" else q.replace("\0", "W")
        q = q.replace("W", "w") if "ł" in w else q; o += [(c, w) for c in re.sub(r"(.)\1+", r"\1", q)]
    return o


def said(x, r):
    import torch, torchaudio
    if not M: from transformers import Wav2Vec2ForCTC; M.append((Wav2Vec2ForCTC.from_pretrained(str(MODEL)).eval(), {v: k for k, v in json.load(open(MODEL / "vocab.json")).items()}))
    m, V = M[0]; y = torchaudio.functional.resample(torch.from_numpy(x.astype("float32"))[None], r, 16000); y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.inference_mode(): p = m(y).logits[0].softmax(-1)
    o, prev = [], -1
    for v, q in zip(*p.max(-1)[::-1]):
        v = int(v)
        if v != prev and not V[v].startswith("<"): o.append([V[v], float(q)])
        elif v == prev and o and not V[v].startswith("<"): o[-1][1] = max(o[-1][1], float(q))
        prev = v
    return o


def sounds(file, text):
    x, r = sf.read(file, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); A = wanted(text); H = said(x, r); base = lambda s: FAMILY.get(s) or FAMILY.get(s[:1]) if s[:1] in "rl" else FAMILY.get(s, s[:1].replace("ɛ", "e").replace("ɔ", "o").replace("ɨ", "i").replace("ɲ", "n").replace("x", "h").replace("ɡ", "g").replace("ɪ", "i").replace("ʊ", "u")); B = [base(s) for s, _ in H]
    soft = lambda a, b: 0 if a == b else .6 if (a, b) in KIND else .7 if a in "aeiou" and b in "aeiouɐəʌæɑ" else 1.1 if (a in "aeiou") == (b in "aeiouɐəʌæɑ") else 1.6; n, m = len(A), len(B); C = np.zeros((n + 1, m + 1)); C[:, 0] = np.arange(n + 1) * .8; C[0] = np.arange(m + 1) * .8
    for i in range(1, n + 1):
        for j in range(1, m + 1): C[i, j] = min(C[i - 1, j] + .8, C[i, j - 1] + .8, C[i - 1, j - 1] + soft(A[i - 1][0], B[j - 1]))
    i, j, F = n, m, []
    while i and j:
        if abs(C[i, j] - C[i - 1, j - 1] - soft(A[i - 1][0], B[j - 1])) < 1e-9:
            k = KIND.get((A[i - 1][0], B[j - 1])); k and F.append((A[i - 1][1], k, H[j - 1][0], round(H[j - 1][1], 2))); i -= 1; j -= 1
        elif abs(C[i, j] - C[i - 1, j] - .8) < 1e-9: i -= 1
        else: j -= 1
    due = {k: sum(c == k for c, _ in A) for k in "rlXS"}; return dict(said=" ".join(s for s, _ in H), faults=F[::-1], due=due)


if __name__ == "__main__":
    T = json.load(open(sys.argv[1]))
    for f in sys.argv[2:]: q = sounds(f, T.get(Path(f).stem) or T[Path(f).stem.split("-")[0]]); print(Path(f).stem, q["faults"] or "-", "|", q["said"], flush=True)
