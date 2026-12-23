"""Pronunciation check of Polish clips with the MMS aligner: per letter, how sure it is of the expected letter.
r = evidence for "r" against l / w (higher = clearer), gop = mean log-prob of all expected letters (closer to 0 = clearer).
Alphabet has no "ł" (l), so the owner's "bał'aś" is not covered. gop(jobs) with jobs = [(key, path, text)]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))


def one(job):
    import parselmouth, torch, torchaudio
    import abs_loop as AL
    torch.set_num_threads(2)
    key, p, text = job
    F = AL._fa()
    s = parselmouth.Sound(str(p))
    s = (s.convert_to_mono() if s.n_channels > 1 else s).resample(F["b"].sample_rate)
    with torch.inference_mode():
        lp = torch.log_softmax(F["model"](torch.from_numpy(s.values.astype(np.float32)))[0][0], -1)
    rom = text.lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz"))
    words = "".join(c if c.isalpha() else " " for c in rom).split()
    ids = [F["dic"][c] for w in words for c in w]
    al, sc = torchaudio.functional.forced_align(lp[None], torch.tensor([ids]))
    sp = torchaudio.functional.merge_tokens(al[0], sc[0].exp())
    r, g, k, dt = [], [], 0, s.duration / lp.shape[0]
    for w in words:
        for c in w:
            z = lp[max(sp[k].start - 1, 0):sp[k].end + 1]
            g.append(float(z[:, F["dic"][c]].max()))
            if c == "r":
                r.append((w, float(g[-1] - max(z[:, F["dic"]["l"]].max(), z[:, F["dic"]["w"]].max())), sp[k].start * dt, sp[k].end * dt))
            k += 1
    return key, {"r": r, "gop": float(np.mean(g))}


def gop(jobs):
    os.environ["OMP_NUM_THREADS"] = "2"
    with ProcessPoolExecutor(3) as ex:
        return dict(ex.map(one, jobs, chunksize=8))
