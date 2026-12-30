"""The actor's voice put on finished clips (Chatterbox VC, MIT): words, timing and most of the melody stay, the timbre changes. Usage (venv/cbx, cuda or cpu): vc_run.py IN_DIR OUT_DIR
IN_DIR/manifest.json: {"items": [{src, target, out, pull?}]} (pull = how hard the voice is put on, .7), paths from IN_DIR; items of one target go together, finished files are skipped. OUT_DIR/log.jsonl: seconds per clip.
Memory: the whole model with its text part does not fit beside another job on 4 GB; ChatterboxVC loads only the converter."""
import json, sys, time
from pathlib import Path
import torch, torchaudio, perth
if perth.PerthImplicitWatermarker is None: perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.vc import ChatterboxVC
I, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
todo = sorted((i for i in json.load(open(I / "manifest.json"))["items"] if not (O / i["out"]).exists()), key=lambda i: i["target"])
vc = ChatterboxVC.from_pretrained(dev) if todo else None; now = None
for i in todo:
    if i["target"] != now: vc.set_target_voice(str(I / i["target"])); now = i["target"]
    vc.s3gen.flow.decoder.inference_cfg_rate = i.get("pull", .7); torch.manual_seed(i.get("seed", 0)); t = time.time(); y = vc.generate(str(I / i["src"])); (O / i["out"]).parent.mkdir(parents=True, exist_ok=True)
    tmp = O / (i["out"] + ".part.wav"); torchaudio.save(str(tmp), y.cpu(), vc.sr); tmp.rename(O / i["out"])
    print(json.dumps(dict(out=i["out"], s=round(time.time() - t, 1), audio=round(y.shape[-1] / vc.sr, 2))), file=open(O / "log.jsonl", "a"), flush=True)
print("done", len(todo))
