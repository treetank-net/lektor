"""The strange wave at the end of Chatterbox's clips (the owner, 2026-12-30 21:56): sound after the last word is over. Usage (venv/od, from bench/): tail_cut.py IN_DIR OUT_DIR TEXTS.json(name -> text) [name part]
The last letter is found by the MMS aligner; from there the voice may ring out while it falls, at most MOST seconds; where it gets louder again or stays, it is cut with a short fade. The same at the front. Prints what was thrown away: seconds, and how loud against the speech (dB)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
MOST, FADE = .30, .05


def ends(x, r, text):  # -> first and last second of the words
    import torch, torchaudio, abs_loop as AL
    torch.set_num_threads(2); F = AL._fa(); y = torchaudio.functional.resample(torch.from_numpy(x.astype("float32"))[None], r, F["b"].sample_rate); t = text.lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz")); W = "".join(c if c.isalpha() else " " for c in t).split()
    with torch.inference_mode(): e = F["model"](y)[0][0]
    S = F["al"](e, F["tok"](W)); k = y.shape[1] / e.shape[0] / F["b"].sample_rate; return S[0][0].start * k, S[-1][-1].end * k


def cut(x, r, text):
    a, b = ends(x, r, text); h = int(.01 * r); L = np.array([10 * np.log10((x[i:i + h] ** 2).mean() + 1e-12) for i in range(0, len(x) - h, h)]); top = np.percentile(L, 90); j = int(b / .01); low = L[min(j, len(L) - 1)]; e = j
    while e < len(L) and e - j < MOST / .01 and L[e] > top - 38 and L[e] <= low + 4: low = min(low, L[e]); e += 1
    i = max(int((a - .06) * r), 0); z = min((e + 3) * h, len(x)); y = x[i:z].copy(); f = min(int(FADE * r), len(y) // 4); y[-f:] *= np.cos(np.linspace(0, np.pi / 2, f)) ** 2; y[:h] *= np.linspace(0, 1, h); rest = L[min(z // h, len(L)):]
    return y, dict(words=[round(a, 2), round(b, 2)], length=round(len(x) / r, 2), cut_front=round(i / r, 2), cut_end=round((len(x) - z) / r, 2), rest_loudest=round(float(rest.max() - top)) if len(rest) else None)


if __name__ == "__main__":
    I, O = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(); T = json.load(open(Path(sys.argv[3]).expanduser())); P = sys.argv[4] if len(sys.argv) > 4 else ""; O.mkdir(parents=True, exist_ok=True)
    for f in sorted(I.glob(f"[0-9]*{P}.wav")):
        if (O / f.name).exists() and (O / f.name).stat().st_mtime >= f.stat().st_mtime: continue
        x, r = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); y, d = cut(x, r, T.get(f.stem) or T[f.stem.split("-")[0]]); sf.write(O / f.name, y, r); print(f.stem, d, flush=True)
