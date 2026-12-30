"""Lines spoken in Polish by Chatterbox Multilingual (MIT) in the voice of a sample, from text alone. Usage (venv/cbx): cbx_run.py IN_DIR OUT_DIR
IN_DIR/manifest.json: {"items": [{ref, text, out, seed?, cfg?, feel?}]}; cfg = pull towards the sample's way of speaking (.5; the authors advise 0 when the sample is in another language, against a foreign accent), feel = exaggeration (.5). The length cannot be ordered. Finished files are skipped."""
import json, sys, time
from pathlib import Path
import torch, torchaudio, perth
if perth.PerthImplicitWatermarker is None: perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
I, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
todo = [i for i in json.load(open(I / "manifest.json"))["items"] if not (O / i["out"]).exists()]
m = ChatterboxMultilingualTTS.from_pretrained(device=dev) if todo else None
for i in todo:
    torch.manual_seed(i.get("seed", 0)); t = time.time(); y = m.generate(i["text"], language_id=i.get("lang", "pl"), audio_prompt_path=str(I / i["ref"]), cfg_weight=i.get("cfg", .5), exaggeration=i.get("feel", .5))
    tmp = O / (i["out"] + ".part.wav"); torchaudio.save(str(tmp), y.cpu(), m.sr); tmp.rename(O / i["out"]); print(i["out"], "%.1f s of sound in %.1f s" % (y.shape[-1] / m.sr, time.time() - t), flush=True)
