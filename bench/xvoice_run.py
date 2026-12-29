"""X-Voice (Polish text spoken directly in the actor's cloned voice, no voice conversion) from a manifest, on jmpc.
(venv/xv) xvoice_run.py IN_DIR OUT_DIR
IN_DIR/manifest.json: {"items": [{ref, ref_text, ref_lang, text, dur (s, speech length or null), seed, out, cfg?, cfg2?}]}  cfg = pull towards the sample, cfg2 = towards the text, steps (32), post (true) = its limiter on loud high tones
Libraries used only for training or for Asian languages are replaced with stubs. espeak-ng is a private build of the
commit X-Voice pins (ext/espeak); its own prepare_ipa.sh is not used: it needs root and deletes the system copy."""
import json, os, sys, time, types
from pathlib import Path
from unittest.mock import MagicMock
B = Path.home() / ".cache/lektor-bench"
lib = next((B / "ext/espeak").rglob("libespeak-ng.so"))
os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(lib)
os.environ["ESPEAK_DATA_PATH"] = str(B / "ext/espeak/share/espeak-ng-data")


class Stub(types.ModuleType):
    __path__ = []

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return MagicMock(name=k)


class Finder:
    names = ("g2pk", "pythainlp", "pyopenjtalk", "fastlid", "wandb", "accelerate", "ema_pytorch", "datasets", "finnsyll",
             "xphonebr", "bitsandbytes", "pykakasi", "rjieba", "pyphen", "transformers")

    def find_spec(self, name, path=None, target=None):
        from importlib.machinery import ModuleSpec
        if name.split(".")[0] in self.names:
            return ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Stub(spec.name)

    def exec_module(self, m):
        pass


sys.meta_path.insert(0, Finder())
sys.path.insert(0, str(B / "ext/xvoice/src"))
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from x_voice.infer import utils_infer as U  # noqa: E402
from x_voice.model import DiT  # noqa: E402
U.detect_segment_lang = lambda text, fallback: fallback  # languages are given, no guessing

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def cool(hot=84, ok=72):
    """The GTX 970 in jmpc reached 92 C (it switches off at 96): above HOT, wait until it is back at OK."""
    import subprocess
    temp = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.split()[0])
    if dev == "cuda" and temp() >= hot:
        while temp() > ok:
            time.sleep(3)


cfg = OmegaConf.load(B / "ext/xvoice/src/x_voice/configs/XVoice_Base_Stage1.yaml")
M = B / "models/xvoice"
dev = "cuda" if torch.cuda.is_available() else "cpu"
voc = U.load_vocoder("vocos", True, str(M / "vocos"), dev)
model = U.load_model(DiT, OmegaConf.to_container(cfg.model.arch, resolve=True), str(M / "model_600000.safetensors"),
                     mel_spec_type="vocos", vocab_file=str(M / "vocab.txt"), device=dev, tokenizer="ipa_v6",
                     mel_spec_kwargs=OmegaConf.to_container(cfg.model.mel_spec, resolve=True))
ids = getattr(model.transformer, "lang_to_id", {})
tok = U.get_ipa_tokenizer_cache("ipa_v6", True)
print("dtype", next(model.parameters()).dtype, "pl id", ids.get("pl"))
for it in json.load(open(src / "manifest.json"))["items"]:
    f = out / it["out"]
    if f.exists():
        continue
    cool()
    rl = it.get("ref_lang", "en")
    n = sf.info(str(src / it["ref"])).duration
    t = time.time()
    torch.manual_seed(it["seed"])
    w, sr, _ = U.infer_xvoice_process(
        str(src / it["ref"]), it["ref_text"].strip() + " ", [it["text"]], rl, [[("pl", it["text"])]], "ipa_v6", tok,
        model, voc, ids, nfe_step_value=it.get("steps", 32), cfg_strength_value=it.get("cfg", 3.0), layered=True, cfg_strength2_value=it.get("cfg2", 4.0),
        fix_duration_value=n + it["dur"] if it.get("dur") else None, post_processing=it.get("post", True), device_name=dev)
    w = w[0] if isinstance(w, list) else w
    sf.write(str(f), w, sr, subtype="FLOAT")  # not 16 bit: the model goes over 1.0 and the peaks were cut off (clicks), found 2026-12-29
    print(it["out"], "audio", round(len(w) / sr, 2), "s, took", round(time.time() - t, 2), "s", flush=True)
print("max VRAM MB", torch.cuda.max_memory_allocated() // 2**20 if dev == "cuda" else 0)
