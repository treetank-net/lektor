"""Lines whose melody the owner drew by hand, played again by X-Voice with his clip as the sample (same words, so it can copy the delivery).
  venv/od/bin/python bench/hand_again.py BENCH 52 -> learn/handx/vc-in"""
import json, sys
from pathlib import Path
import numpy as np
ids = [int(x) for x in sys.argv[2:]]
sys.argv = ["x", sys.argv[1], "0"]
sys.path.insert(0, str(Path(__file__).parent))
from curve_editor import B, TEXT, full, last, line, parselmouth  # noqa: E402
D = B / "learn/handx/vc-in"
(D / "ref").mkdir(parents=True, exist_ok=True)
it = []
for i in ids:
    s = parselmouth.Sound(str(B / f"learn/owner/curves/{i:04d}-good.wav")).resample(44100)
    x, sr = s.values[0], 44100
    v = last(i)
    g = [q for q in line(i, v["clip"])["pub"]["segs"] if not q.get("p")]
    f = [k for k, q in zip(full(v["fac"], line(i, v["clip"])["pub"]["segs"]), line(i, v["clip"])["pub"]["segs"]) if not q.get("p")]
    lens = [(q["b"] - q["a"]) * k for q, k in zip(g, f)]
    a, d = (lens[0] if not g[0]["s"] else 0), sum(lens) - (lens[0] if not g[0]["s"] else 0) - (lens[-1] if not g[-1]["s"] else 0)
    x = np.r_[np.zeros(4410), x[int(max(a - 0.05, 0) * sr):int((a + d + 0.05) * sr)], np.zeros(int(0.35 * sr))]
    parselmouth.Sound(0.9 * x / np.abs(x).max(), sr).save(str(D / f"ref/his-{i:04d}.wav"), "WAV")
    it += [{"ref": f"ref/his-{i:04d}.wav", "ref_text": TEXT[i], "ref_lang": "pl", "text": TEXT[i], "dur": round(d + 0.7, 2), "seed": k, "out": f"{i:04d}-his-{k}.wav"} for k in range(6)]
    print(i, "speech", round(d, 2), "s, sample", round(len(x) / sr, 2), "s")
(D / "manifest.json").write_text(json.dumps({"items": it}, ensure_ascii=False))
