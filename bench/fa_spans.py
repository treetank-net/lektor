"""Letter-level forced alignment only (MMS_FA), for running on a GPU machine while the pitch part of pl_align.py runs
elsewhere (owner, 23:11: "przecież gpu na jmpc jest wolny"; the laptop did 5-8 s per clip under load).

  (venv with torchaudio, CUDA if any) fa_spans.py CORPUS_DIR OUT.jsonl
Reads CORPUS_DIR/meta.jsonl + wav/, writes one line per utterance: file_id, words (as pl_align cleans them),
fr (s per emission frame), spans = per word [[start_frame, end_frame, score] per letter]. Resumes (skips done ids).
pl_align.py uses it with FA_CACHE=OUT.jsonl. Word cleaning must match pl_align.align_one.
"""
import json
import sys
import time
from pathlib import Path

import torch
import torchaudio

ROMAN = str.maketrans("ąćęłńóśźż", "acelnoszz")


def main():
    root, out_p = Path(sys.argv[1]), Path(sys.argv[2])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).eval().to(dev)
    tok, aligner, dic = bundle.get_tokenizer(), bundle.get_aligner(), bundle.get_dict()
    done = {json.loads(x)["file_id"] for x in open(out_p)} if out_p.exists() else set()
    t0, n = time.time(), 0
    with open(out_p, "a") as out:
        for line in open(root / "meta.jsonl"):
            m = json.loads(line)
            if m["file_id"] in done:
                continue
            words = m["normalized_text"].lower().split()
            clean = ["".join(c for c in w if c.translate(ROMAN) in dic) for w in words]
            clean = [w for w in clean if w]
            if not clean:
                continue
            try:
                wav, sr = torchaudio.load(str(root / "wav" / f"{m['file_id']}.wav"))
                wav = torchaudio.functional.resample(wav.mean(0, keepdim=True), sr, bundle.sample_rate)
                with torch.inference_mode():
                    em, _ = model(wav.to(dev))
                    spans = aligner(em[0].cpu(), tok([w.translate(ROMAN) for w in clean]))
            except Exception as e:
                print(f"ERR {m['file_id']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            out.write(json.dumps({"file_id": m["file_id"], "words": clean,
                                  "fr": wav.size(1) / em.size(1) / bundle.sample_rate,
                                  "spans": [[[s.start, s.end, round(float(s.score), 4)] for s in sp] for sp in spans]},
                                 ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"{n} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
