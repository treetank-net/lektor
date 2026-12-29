"""The emotion model's description of whole clips, every layer (13 x 1024 numbers, mean over time). Usage (jmpc, card): x BENCH crema|nemo|dulska -> out/heard_WHAT.npz: h, emo, who, text
crema = CREMA-D, 91 English-speaking actors, 12 sentences each in 6 emotions (ODbL); nemo = Polish, only for checking the instrument; dulska = the judged places first, then every piece of the play."""
import io, json, subprocess, sys, tarfile, time, wave
import numpy as np, torch
from emo_ready import C, DEV, model
SR = 16000; ROOT = C.parent
def dec(b):
    """Plain 16 kHz mono wav is read directly (ffmpeg started for each file was most of the time), anything else by ffmpeg."""
    try:
        w = wave.open(io.BytesIO(b))
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2): return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    except (wave.Error, EOFError): pass
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], input=b, capture_output=True, check=True).stdout, np.float32)


def crema():
    with tarfile.open(ROOT / "crema/crema_d.tar.gz") as t:
        for m in t:
            if m.isfile() and m.name.lower().endswith(".wav") and not m.name.split("/")[-1].startswith("._"): a, s, e = m.name.split("/")[-1].split("_")[:3]; yield t.extractfile(m).read(), e, a, s


def nemo():
    for r in map(json.loads, open(ROOT / "nEMO/meta.jsonl")):
        p = ROOT / f"nEMO/wav/{r['file_id']}.wav"
        if p.exists(): yield p.read_bytes(), r["emotion"], r["speaker_id"], r["raw_text"]


def dulska():
    from play_embed import load
    W = [load(a) for a in range(3)]; cut = lambda a, p, q: W[int(a)][max(0, int((p - .05) * SR)):int((q + .1) * SR)]
    for a, p, q, l in json.load(open(C / "places.json")): yield cut(a, p, q), str(l), "", ""
    for u in json.load(open(C / "unclear.json")): yield cut(u["act"], u["t0"], u["t1"]), "", u["who"], ""


if __name__ == "__main__":
    m = model(); H, K = [], []; t0 = time.time(); save = lambda: np.savez(ROOT.parent / f"out/heard_{sys.argv[3]}.npz", h=np.array(H), emo=np.array([k[0] for k in K]), who=np.array([k[1] for k in K]), text=np.array([k[2] for k in K]))
    with torch.inference_mode():
        for x, *k in globals()[sys.argv[3]]():
            try: x = dec(x) if isinstance(x, bytes) else x
            except subprocess.CalledProcessError: print("unreadable", k); continue
            if len(x) < 4000: continue
            x = x[:12 * SR]; x = (x - x.mean()) / (x.std() + 1e-7); h = m.wav2vec2(torch.tensor(x, dtype=torch.float32, device=DEV)[None], output_hidden_states=True).hidden_states; H.append(torch.stack([q[0].mean(0) for q in h]).cpu().numpy().astype(np.float16)); K.append(k)
            if len(K) % 1000 == 0: print(len(K), f"{time.time() - t0:.0f} s", flush=True); len(K) % 3000 or save()
    save(); print(sys.argv[3], len(H), "clips")
