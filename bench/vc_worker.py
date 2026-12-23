"""Voice changer that stays loaded (venv/cbx): vc_worker.py REF_DIR; one JSON per line on stdin {src, out, who}, "OK" on stdout when written.
The voice comes from the film (en-S0/S1), the example speech is Polish (pl-S0/S1), as in vc_variants.py."""
import json, sys
import perth
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
import torch, torchaudio
from chatterbox.vc import ChatterboxVC
torch.set_num_threads(6)
vc, R = ChatterboxVC.from_pretrained("cpu"), {}
for s in ("S0", "S1"):
    vc.set_target_voice(f"{sys.argv[1]}/en-{s}.wav")
    e = vc.ref_dict["embedding"]
    vc.set_target_voice(f"{sys.argv[1]}/pl-{s}.wav")
    R[s] = {**vc.ref_dict, "embedding": e}
for ln in sys.stdin:
    try:
        q = json.loads(ln)
        vc.ref_dict = dict(R[q["who"]])
        torch.manual_seed(1)
        with torch.inference_mode():
            torchaudio.save(q["out"], vc.generate(q["src"]).cpu(), vc.sr)
        print("OK", flush=True)
    except Exception as e:  # noqa: BLE001
        print("BAD", str(e).replace("\n", " ")[:200], flush=True)
