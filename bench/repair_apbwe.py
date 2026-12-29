"""AP-BWE (MIT, trained on English VCTK): keeps a clip under 8 kHz, makes up everything above. Usage: (venv/od) x BENCH IN_DIR OUT_DIR -> 48 kHz float wavs. Input is cut to 16 kHz first, as the model was trained."""
import json, sys, time
from pathlib import Path
B = Path(sys.argv[2]); sys.path.insert(0, str(B / "ext/AP-BWE"))
import soundfile as sf, torch, torchaudio.functional as aF
from safetensors.torch import load_file
from env import AttrDict
from datasets.dataset import amp_pha_stft, amp_pha_istft
from models.model import APNet_BWE_Model

if __name__ == "__main__":
    torch.set_num_threads(4); h = AttrDict(json.load(open(B / "models/apbwe/config.json"))); m = APNet_BWE_Model(h); s = load_file(str(B / "models/apbwe/g_16kto48k.safetensors")); s = {k.removeprefix("generator."): v for k, v in s.items()}; print(m.load_state_dict(s)); m.eval(); O = Path(sys.argv[4]); O.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(sys.argv[3]).glob("*.wav")):
        x, sr = sf.read(f, dtype="float32"); x = torch.from_numpy(x)[None]; n = round(x.shape[1] * 48000 / sr); t = time.time()
        with torch.no_grad():
            y = aF.resample(aF.resample(x, sr, 16000), 16000, 48000)[:, :n]; P = (h.n_fft, h.hop_size, h.win_size); a, p, _ = m(*amp_pha_stft(y, *P)[:2]); z = amp_pha_istft(a, p, *P)
        sf.write(O / f.name, z[0].numpy(), 48000, subtype="FLOAT"); print(f.name, "%.1f s of sound in %.1f s" % (n / 48000, time.time() - t))
