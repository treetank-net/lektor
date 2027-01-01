"""X-Voice (Polish text spoken directly in the actor's cloned voice, no voice conversion) from a manifest, on jmpc.
(venv/xv) xvoice_run.py IN_DIR OUT_DIR
IN_DIR/manifest.json: {"items": [{ref, ref_text, ref_lang, text, dur (s, speech length or null), seed, out, cfg?, cfg2?}]}  cfg = pull towards the sample, cfg2 = towards the text, steps (32), layered (true) = three passes a step, false = two and one pull, cfg; post (true) = its limiter on loud high tones, sketch + keep = say it anew from a rough clip (24 kHz, starts where the speech starts): the work starts at time keep (0-1) from noise mixed with the sketch, so melody and timing come from it and the fine detail from the model
Libraries used only for training or for Asian languages are replaced with stubs. espeak-ng is a private build of the
commit X-Voice pins (ext/espeak); its own prepare_ipa.sh is not used: it needs root and deletes the system copy."""
import json, os, sys, time, types
from pathlib import Path
from unittest.mock import MagicMock
B = Path.cwd() if (Path.cwd() / "ext/espeak").exists() else Path.home() / ".cache/lektor-bench"  # the program starts it in its own folder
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
U.chunk_text_by_chars = lambda text, max_chars=0: [text]  # one line = one piece: with a sample near 22 s it cut the line into scraps and gave each the whole ordered length (found 2026-12-31)
U.chunk_text_by_units = lambda text, lang, max_units=0: [text]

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
plain_tok, now = U.get_ipa_tokenizer_cache("ipa_v6", True), {}


def tok(lang):  # item field stress = [words], how = low | none | long: the generator reads stress marks (espeak writes a full one on nearly every word), so the ordered words keep theirs and the others lose it BEFORE anything is said
    from ipa_stress import mark
    T = plain_tok(lang)
    if now.get("base_lang"):  # the sample's text up to "‖" is in another language (item field base_lang): the actor's film lines first, then our own Polish recording
        one, base = T, plain_tok(now["base_lang"])
        def T(text, **k):
            if "‖" not in text: return one(text, **k)
            a, b = text.split("‖"); r = base(a.strip(), **k).strip() + " " + one(b.strip() + " ", **k); print("sample in two languages:", r[:300], flush=True); return r
    if now.get("ipa") and lang == "pl":  # item field ipa = {word as espeak writes it, without marks: how to say it}: espeak writes "trzech" like "Czech"
        from ipa_stress import bare
        plain, seen = T, now["ipa"]
        def T(text, **k):
            r = " ".join(seen.get(bare(w), w) for w in plain(text, **k).split(" ")); print("ipa:", r, flush=True); return r
    return T if lang != "pl" or not now.get("stress") else lambda text, **k: mark(T(text, **k), [T([w]) for w in now["stress"]], now.get("how") or "none")


print("dtype", next(model.parameters()).dtype, "pl id", ids.get("pl"))
cfm = sys.modules[type(model).__module__]
plain_ode, plain_sample = cfm.odeint, model.sample


def ode(fn, y0, t, **k):
    if now.get("mel") is not None:
        a, m = now["keep"], now["mel"].to(y0)[:, :y0.shape[1]]
        m = torch.nn.functional.pad(m, (0, 0, 0, y0.shape[1] - m.shape[1]), value=float(m.min()))
        y0, t = (1 - a) * y0 + a * m, torch.cat([t.new_tensor([a]), t[t > a + 1e-3]])
    return plain_ode(fn, y0, t, **k)


def sample(cond, *a, **k):
    now["mel"] = None
    if now.get("sketch") is not None:
        ref, s = now["ref"], now["sketch"]  # the program may have made the sample louder: the sketch gets the same gain
        s = s.to(cond) * cond.pow(2).mean().sqrt() / ref.to(cond).pow(2).mean().sqrt()
        c, z = (model.mel_spec(v.reshape(1, -1)).permute(0, 2, 1) for v in (cond, s))
        now["mel"] = torch.cat([c, z], 1)
    return plain_sample(cond, *a, **k)


cfm.odeint, model.sample = ode, sample
for it in json.load(open(src / "manifest.json"))["items"]:
    f = out / it["out"]
    if f.exists():
        continue
    cool()
    rl = it.get("ref_lang", "en")
    n = sf.info(str(src / it["ref"])).duration
    now.update(sketch=torch.tensor(sf.read(str(src / it["sketch"]), dtype="float32")[0]) if it.get("sketch") else None,
               ref=torch.tensor(sf.read(str(src / it["ref"]), dtype="float32")[0]), keep=it.get("keep"), stress=it.get("stress"), ipa=it.get("ipa"), base_lang=it.get("base_lang"), how=it.get("how"))
    t = time.time()
    for again in range(3):  # a silent take is redone at once with another seed and more time (too little time gives silence: "Nie." at 1.2 s, found 2026-12-30)
        torch.manual_seed(it["seed"] + 100 * again)
        w, sr, _ = U.infer_xvoice_process(
            str(src / it["ref"]), it["ref_text"].strip() + " ", [it["text"]], rl, [[("pl", it["text"])]], "ipa_v6", tok,
            model, voc, ids, nfe_step_value=it.get("steps", 32), cfg_strength_value=it.get("cfg", 3.0), layered=it.get("layered", True), cfg_strength2_value=it.get("cfg2", 4.0),
            fix_duration_value=n + it["dur"] * (1 + .3 * again) if it.get("dur") else None, post_processing=it.get("post", True), device_name=dev)
        w = w[0] if isinstance(w, list) else w
        if abs(w).max() > .02: break
        print(it["out"], "SILENT, again" if again < 2 else "SILENT, given up", flush=True)
    sf.write(str(f), w, sr, subtype="FLOAT")  # not 16 bit: the model goes over 1.0 and the peaks were cut off (clicks), found 2026-12-29
    print(it["out"], "audio", round(len(w) / sr, 2), "s, took", round(time.time() - t, 2), "s", flush=True)
print("max VRAM MB", torch.cuda.max_memory_allocated() // 2**20 if dev == "cuda" else 0)
