"""Chatterbox VC with the reference split in two (jmpc, venv/cbx): vc_variants.py IN_DIR OUT_DIR
manifest items {src, ref, out, prompt?, seed?}: "ref" gives the voice (speaker embedding), "prompt" (default: ref) the
example speech the decoder continues from. The film voice's own sample is English, and its pronunciation leaks into the
Polish output (r evidence 10.7 -> 5.5, bench/r_check.py); a Polish prompt in the same voice should not leak it."""
import json, sys
from pathlib import Path
import perth
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
import torch, torchaudio
from chatterbox.vc import ChatterboxVC

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
vc = ChatterboxVC.from_pretrained("cuda" if torch.cuda.is_available() else "cpu")
cache = {}


def ref(p):
    if p not in cache:
        vc.set_target_voice(str(src / p))
        cache[p] = {k: v.cpu() if torch.is_tensor(v) else v for k, v in vc.ref_dict.items()}  # 4 GB card: keep refs off it
    return {k: v.to(vc.device) if torch.is_tensor(v) else v for k, v in cache[p].items()}


for it in json.load(open(src / "manifest.json"))["items"]:
    if (out / it["out"]).exists():
        continue
    d = dict(ref(it.get("prompt") or it["ref"]))
    d["embedding"] = ref(it["ref"])["embedding"]
    vc.ref_dict = d
    torch.manual_seed(it.get("seed", 0))
    with torch.inference_mode():
        wav = vc.generate(str(src / it["src"]))
    torchaudio.save(str(out / it["out"]), wav.cpu(), vc.sr)
    del wav
    torch.cuda.empty_cache()
print("done", flush=True)
