"""Lines spoken in Polish by Chatterbox Multilingual (MIT) in the voice of a sample, from text alone. Usage (venv/cbx): cbx_run.py IN_DIR OUT_DIR
IN_DIR/manifest.json: {"items": [{ref, text, out, seed?, cfg?, feel?}]}; cfg = pull towards the sample's way of speaking (.5; the authors advise 0 when the sample is in another language, against a foreign accent), feel = exaggeration (.5). The length cannot be ordered. Finished files are skipped.
What of the sample is used (read in its code, 2026-12-30): the way of speaking = its first 6 s, the timbre = its first 10 s, the voice print = all of it. They can come from different files: manner = a Pole's clip (first 6 s), print = voice print for the speaking part, ref = the actor himself for the timbre; pull = how hard the timbre is put on (.7).
More (2026-12-31): manner_s = seconds of the manner (6; the model learnt on 6, its build takes more), voice = a long file of the real actor whose timbre vector is averaged over 10 s pieces, while the sound the timbre stage continues from stays ref (so ref can be Polish). manner, print and voice take a list: manner is joined in order, print and voice are averaged with equal weight."""
import json, sys, time
from pathlib import Path
import librosa, numpy as np, perth, soundfile as sf, torch
if perth.PerthImplicitWatermarker is None: perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
torch.set_grad_enabled(False)  # else the averaged timbre keeps everything for learning and 4 GB is not enough
I, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
todo = [i for i in json.load(open(I / "manifest.json"))["items"] if not (O / i["out"]).exists()]
m = ChatterboxMultilingualTTS.from_pretrained(device=dev) if todo else None
vec = {}; many = lambda v: v if isinstance(v, list) else [v]
for i in todo:
    m.prepare_conditionals(str(I / i["ref"]), exaggeration=i.get("feel", .5)); m.s3gen.flow.decoder.inference_cfg_rate = i.get("pull", .7)
    if "manner" in i: x = np.concatenate([librosa.load(I / v, sr=16000)[0] for v in many(i["manner"])])[:int(16000 * i.get("manner_s", 6))]; m.conds.t3.cond_prompt_speech_tokens = torch.atleast_2d(m.s3gen.tokenizer.forward([x], max_len=int(25 * i.get("manner_s", 6)))[0]).to(dev)
    if "voice" in i:
        for v in many(i["voice"]):
            if v not in vec: w = librosa.load(I / v, sr=24000)[0]; e = [m.s3gen.embed_ref(w[a:a + 240000], 24000, device=dev)["embedding"] for a in range(0, max(1, len(w) - 120000), 240000)]; vec[v] = torch.stack(e).mean(0)
        m.conds.gen["embedding"] = torch.stack([vec[v] for v in many(i["voice"])]).mean(0)
    if "print" in i: m.conds.t3.speaker_emb = torch.from_numpy(m.ve.embeds_from_wavs([librosa.load(I / v, sr=16000)[0] for v in many(i["print"])], sample_rate=16000)).mean(0, keepdim=True).to(dev)
    torch.manual_seed(i.get("seed", 0)); t = time.time(); y = m.generate(i["text"], language_id=i.get("lang", "pl"), cfg_weight=i.get("cfg", .5), exaggeration=i.get("feel", .5))
    tmp = O / (i["out"] + ".part.wav"); sf.write(tmp, y[0].cpu().numpy(), m.sr, subtype="FLOAT"); tmp.rename(O / i["out"]); print(i["out"], "%.1f s of sound in %.1f s" % (y.shape[-1] / m.sr, time.time() - t), flush=True)
