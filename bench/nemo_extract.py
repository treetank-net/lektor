"""Unpack the nEMO corpus (Polish emotional speech, CC BY-NC-SA: stays in ~/.cache, never in the repo) from its
Hugging Face parquet files into one wav per utterance plus meta.jsonl.

  nemo_extract.py NEMO_DIR      reads NEMO_DIR/data/*.parquet, writes NEMO_DIR/wav/<file_id>.wav and NEMO_DIR/meta.jsonl
                                (file_id, emotion, raw_text, normalized_text, speaker_id, gender, age, dur)
"""
import io
import json
import sys
import wave
from pathlib import Path

import pyarrow.parquet as pq

root = Path(sys.argv[1])
(root / "wav").mkdir(exist_ok=True)
n = 0
with open(root / "meta.jsonl", "w") as meta:
    for f in sorted((root / "data").glob("*.parquet")):
        for row in pq.read_table(f).to_pylist():
            b = row.pop("audio")["bytes"]
            (root / "wav" / f"{row['file_id']}.wav").write_bytes(b)
            with wave.open(io.BytesIO(b)) as w:
                row["dur"] = round(w.getnframes() / w.getframerate(), 3)
            meta.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
print(n, "utterances", file=sys.stderr)
