"""Chatterbox Multilingual via ONNX Runtime: CPU vs OpenVINO on the Intel iGPU (Iris Xe).
Uses the inference code from the onnx-community model card (saved as INFER.py, read before use), with the
session providers and the language-model variant patched in.

  python -I cbx_onnx_bench.py INFER.py OUTDIR --ep cpu|ov-gpu|ov-cpu [--lm fp32|q4|fp16|q4f16] [--n 3]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import onnxruntime
import soundfile as sf

TEXTS = ["Wróciliśmy do domu dopiero po północy, bo droga była długa.",
         "Nie wiem, czy da radę przyjechać w przyszłym tygodniu.",
         "Słuchajcie uważnie, to jest ważny komunikat dla wszystkich mieszkańców."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infer")
    ap.add_argument("out")
    ap.add_argument("--ep", default="cpu")
    ap.add_argument("--lm", default="q4")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prov = {"cpu": (["CPUExecutionProvider"], None),
            "ov-gpu": (["OpenVINOExecutionProvider"], [{"device_type": "GPU"}]),
            "ov-cpu": (["OpenVINOExecutionProvider"], [{"device_type": "CPU"}])}[a.ep]
    orig = onnxruntime.InferenceSession
    cache = {}

    def session(path, *args, **kw):  # the model-card code rebuilds sessions on every call; build each once
        if path not in cache:
            t0 = time.perf_counter()
            cache[path] = orig(path, providers=prov[0], provider_options=prov[1])
            print(f"load {Path(path).name}: {time.perf_counter() - t0:.1f} s", flush=True)
        return cache[path]
    onnxruntime.InferenceSession = session
    spec = importlib.util.spec_from_file_location("cbx_infer", a.infer)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if a.lm != "fp32":
        dl = m.hf_hub_download

        def patched(*args, **kw):
            fn = kw.get("filename", "")
            if fn.startswith("language_model.onnx"):
                kw["filename"] = fn.replace("language_model", f"language_model_{a.lm}")
            return dl(*args, **kw)
        m.hf_hub_download = patched
    rows = []
    # The onnx-community export (2025-10-28) has a 2352-row text embedding, but the tokenizer maps
    # ą ę ś ż ź ć ń to ids 2360-2366, which crash the Gather. Same token count without the diacritics,
    # so the timing holds; the audio is not valid Polish.
    strip = str.maketrans("ąęśżźćńĄĘŚŻŹĆŃ", "aeszzcnAESZZCN")
    for i, text in enumerate(TEXTS[:a.n]):
        text = text.translate(strip)
        p = out / f"{i:03d}.wav"
        t = time.perf_counter()
        m.run_inference(text=text, language_id="pl", output_dir=str(Path.home() / ".cache/lektor-bench/models/cbx-onnx"),
                        output_file_name=str(p), apply_watermark=False, max_new_tokens=400)
        took = time.perf_counter() - t
        dur = sf.info(str(p)).duration
        rows.append({"i": i, "synth_s": round(took, 2), "audio_s": round(dur, 2), "rtf": round(took / dur, 2)})
        print(json.dumps(rows[-1]), flush=True)
    res = {"ep": a.ep, "lm": a.lm, "rows": rows,
           "rtf_without_first": round(sum(r["synth_s"] for r in rows[1:]) / max(1e-6, sum(r["audio_s"] for r in rows[1:])), 2)
           if len(rows) > 1 else None}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
