"""What a big speech model (MMS_FA, wav2vec2, 1024 numbers per 20 ms) hears at every letter of the acted lines. Usage: x BENCH PART OF -> corpora/play/embed_dulska.PART.npz
Lines of one character run together (gaps under .8 s) up to 12 s go in whole. For each letter: mean of the 3 frames around its time, layers LAY, float16. Same order in keys: act, word start, letter, place in word."""
import subprocess, sys
import numpy as np, torch, torchaudio
from play_openers import C, F, words
SR = 16000
LAY = [6, 10, 14, 18]

def load(a): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(C.parent / f"dulska/{F['dulska'][a]}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)


if __name__ == "__main__":
    part, of = int(sys.argv[3]), int(sys.argv[4]); torch.set_num_threads(3); DEV = "cuda" if torch.cuda.is_available() else "cpu"; M = torchaudio.pipelines.MMS_FA.get_model(with_star=False).eval().to(DEV); X, _ = words("dulska"); X.sort(key=lambda w: (w["act"], w["t0"])); G = [[]]
    for w in X:
        g = G[-1]
        if g and (w["act"] != g[0]["act"] or w["who"] != g[0]["who"] or w["t0"] - g[-1]["t1"] > .8 or w["t1"] - g[0]["t0"] > 12): G.append([]); g = G[-1]
        g.append(w)
    G = sorted((g for g in G if g), key=lambda g: g[-1]["t1"] - g[0]["t0"])[part::of]; W = [load(a) for a in range(3)]; E, K = [], []
    with torch.inference_mode():
        for g in G:
            a, b = g[0]["t0"] - .1, g[-1]["t1"] + .2; x = torch.tensor(W[g[0]["act"]][int(a * SR):int(b * SR)], dtype=torch.float32, device=DEV)[None]; x = torch.nn.functional.layer_norm(x, x.shape); H = M.model.extract_features(x, num_layers=max(LAY))[0] if hasattr(M, "model") else M.extract_features(x, num_layers=max(LAY))[0]; H = torch.stack([H[l - 1][0] for l in LAY], 1).cpu().numpy()
            for w in g:
                for i, (c, t) in enumerate(zip([c for c in w["w"].lower() if c.isalpha()], w["let"])): j = int((t - a) / .02); E.append(H[max(0, j - 1):j + 2].mean(0).astype(np.float16)); K.append((w["act"], w["t0"], t, c, i, w["who"], w["w"]))
    np.savez(C / f"embed_dulska.{part}.npz", e=np.array(E), k=np.array([k[:3] for k in K]), c=np.array([k[3] for k in K]), i=np.array([k[4] for k in K]), who=np.array([k[5] for k in K]), w=np.array([k[6] for k in K])); print(part, len(E), "letters")
