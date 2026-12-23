"""How well does Whisper believe the EXPECTED Polish text of each clip? (jmpc, venv/cbx) stt_score.py IN_DIR OUT_DIR [MODEL]
Teacher forcing: log-prob of every token of the known text, so there is no word matching and no free guessing.
-> OUT_DIR/stt.json {clip: {mean, min, words: [[word, logp of its worst token]]}} (closer to 0 = surer)"""
import json, sys
from pathlib import Path
import librosa, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
src, out = Path(sys.argv[1]), Path(sys.argv[2])
name = sys.argv[3] if len(sys.argv) > 3 else "openai/whisper-small"
P = WhisperProcessor.from_pretrained(name, language="pl", task="transcribe")
M = WhisperForConditionalGeneration.from_pretrained(name).to("cuda").eval()
pre = P.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|pl|>", "<|transcribe|>", "<|notimestamps|>"])
R = {}
for it in json.load(open(src / "manifest.json"))["items"]:
    x, _ = librosa.load(str(out / it["out"]), sr=16000)
    f = P.feature_extractor(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    ids, own = [], []
    for n, w in enumerate(it["text"].split()):
        t = P.tokenizer(" " + w, add_special_tokens=False).input_ids
        ids += t
        own += [n] * len(t)
    with torch.inference_mode():
        lp = torch.log_softmax(M(input_features=f, decoder_input_ids=torch.tensor([pre + ids], device="cuda")).logits[0], -1)
    v = [float(lp[len(pre) - 1 + k, t]) for k, t in enumerate(ids)]
    ws = [[w, round(min(a for a, o in zip(v, own) if o == n), 2)] for n, w in enumerate(it["text"].split())]
    R[it["out"]] = {"mean": sum(v) / len(v), "min": min(a for _, a in ws), "words": ws}
(out / "stt.json").write_text(json.dumps(R, ensure_ascii=False))
print("scored", len(R))
