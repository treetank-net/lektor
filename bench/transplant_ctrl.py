"""Controls for transplant_ab.py: what costs naturalness besides the human's melody? (venv/od) OUT_DIR
  c_rate   Edge at the human's tempo, untouched      c_self   Edge (own tempo) with its OWN melody re-laid (full)
  c_selfsl the same, melody reduced to a line per syllable      c_up2   Edge shifted up 2 st as a whole"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import abs_loop as AL  # noqa: E402
out, M = Path(sys.argv[1]).expanduser(), AL.meta()
ids = [i["out"][:-9] for i in json.loads((AL.LEARN / "vc-in/manifest.json").read_text())["items"] if "__abs" in i["out"]]
rates = {}
for fid in ids:
    E, R = AL.edge(fid, M, 0), AL.edge(fid, M, "match")
    rates[fid] = R["rate"]
    P = {**AL.DEFAULT, "dur": "none", "trust": False}
    for v, s in {"c_rate": R["snd"], "c_self": AL.transplant(E, E, {**P, "pitch": "full"})[0],
                 "c_selfsl": AL.transplant(E, E, {**P, "pitch": "slope"})[0],
                 "c_up2": AL.resynth_full(E["snd"], lambda t, o: o * 2 ** (2 / 12), None)}.items():
        (out / v).mkdir(exist_ok=True)
        s.save(str(out / v / f"{fid}.wav"), "WAV")
(out / "rates.json").write_text(json.dumps(rates))
