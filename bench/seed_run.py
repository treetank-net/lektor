"""The actor's voice put on finished clips with Seed-VC V1 (GPL-3.0; imported and patched here, so this file is GPL-3.0 too; nothing of Seed-VC is in this repo; an old trial, the program does not use it). Usage (venv/seed): seed_run.py IN_DIR OUT_DIR
Same manifest as vc_run.py: {"items": [{src, target, out, seed?, f0?, shift?, steps?, cfg?}]}. f0 true = the 44 kHz model which is GIVEN the pitch curve of the clip (our ordered melody), shift = semitones up."""
import json, os, sys, time, types
from pathlib import Path
R = Path(os.environ.get("SEEDVC", "~/.cache/lektor-bench/src/seedvc-dl/repo")).expanduser(); I, O = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); O.mkdir(parents=True, exist_ok=True); W = O / "tmp"; W.mkdir(exist_ok=True)
sys.path.insert(0, str(R)); os.chdir(R); import torch, inference as S  # noqa: E402
from modules.bigvgan import bigvgan as G  # noqa: E402
_f = G.BigVGAN._from_pretrained.__func__; G.BigVGAN._from_pretrained = classmethod(lambda c, **k: _f(c, **(dict(proxies=None, resume_download=False) | k)))  # newer huggingface_hub does not pass these two
load, kept = S.load_models, {}


def once(a):
    if a.f0_condition not in kept: kept.clear(); torch.cuda.empty_cache(); kept[a.f0_condition] = load(a)  # one model at a time: 4 GB
    S.fp16 = a.fp16; return kept[a.f0_condition]


S.load_models = once
todo = sorted((i for i in json.load(open(I / "manifest.json"))["items"] if not (O / i["out"]).exists()), key=lambda i: (bool(i.get("f0")), i["target"]))
for i in todo:
    t = time.time(); torch.manual_seed(i.get("seed", 0)); f0 = bool(i.get("f0"))
    S.main(types.SimpleNamespace(source=str(I / i["src"]), target=str(I / i["target"]), output=str(W), diffusion_steps=i.get("steps", 25), length_adjust=1., inference_cfg_rate=i.get("cfg", .7), f0_condition=f0, auto_f0_adjust=False, semi_tone_shift=i.get("shift", 0), checkpoint=None, config=None, fp16=torch.cuda.is_available()))
    f = max(W.glob("vc_*.wav"), key=lambda p: p.stat().st_mtime); (O / i["out"]).parent.mkdir(parents=True, exist_ok=True); f.rename(O / i["out"]); print(json.dumps(dict(out=i["out"], s=round(time.time() - t, 1))), file=open(O / "log.jsonl", "a"), flush=True)
print("done", len(todo))
