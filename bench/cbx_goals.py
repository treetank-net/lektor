"""The quick voice generator, Chatterbox (MIT): the program's recording orders (out/run_in/manifest.json, made by script_goals.py) turned into orders for cbx_run.py. The way the owner chose by ear (way c of cbx_fast_try.py, 2027-01-01): the way of SPEAKING from the character's own Polish lines, spoken once per project by X-Voice and checked word by word (out/match/bank.json); the TIMBRE and the voice print from the film, this very line first, because Chatterbox reads the START of a sample (6 s and 10 s), not its end.
A character without a clear Polish line gets the film sample for both (an accent is then likelier); this is printed. The length cannot be ordered: fit_scene.py does what is left.
Usage (venv/od, from bench/): cbx_goals.py orders PROJECT [SECONDS of the film sample, 14] -> out/cbx_in/{manifest.json, texts.json, *.wav}"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf


def join(files, to, most):  # one loudness, .2 s between, as many as fit; the first always goes in
    y, s, r0 = [], 0, None
    for f in files:
        x, r = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); r0 = r0 or r; assert r == r0, f
        if y and s + len(x) / r > most: continue
        x = x * .08 / (np.sqrt((x[abs(x) > .02 * abs(x).max()] ** 2).mean()) + 1e-9); y += [x, np.zeros(r // 5, "float32")]; s += len(x) / r + .2
    y = np.concatenate(y); sf.write(to, y * min(1, .9 / abs(y).max()), r0); return s


if __name__ == "__main__":
    P = Path(sys.argv[2]).expanduser(); MOST = float(sys.argv[3]) if len(sys.argv) > 3 else 14; sys.argv = ["x", "x", str(P)]
    import scene_full, direction, voice_match as M
    row = {t[0]: t for t in scene_full.T}; G = direction.GROUPS; F = M.film(P, G, row); I = P / "out/cbx_in"; I.mkdir(parents=True, exist_ok=True); bank = M.load(P / "out/match/bank.json") or []; film = lambda k: P / f"out/match/clean_film/{k:04d}.wav"; items, alone, none = [], set(), set()
    done = {}
    for i in json.load(open(P / "out/run_in/manifest.json"))["items"]:
        k = int(i["out"][:4])
        if k not in done:
            w = row[G[k][0]][1]; hz = (F.get(k) or {}).get("hz"); far = lambda h: abs(np.log2(h / hz)) if h and hz else 0
            own = [k] if k in F and F[k]["off"] <= M.LOST else []; other = sorted((j for j, q in F.items() if j != k and q["who"] == w and q["off"] <= M.CLEAR and q["s"] >= 1.2), key=lambda j: far(F[j]["hz"])) or [j for j, q in F.items() if j != k and q["who"] == w]
            pol = [q["file"] for q in sorted(bank, key=lambda q: far(q["hz"])) if q["who"] == w and q["k"] != k]; d = {}
            if own + other: join([film(j) for j in own + other], I / f"{k:04d}-film.wav", MOST); d = dict(ref=f"{k:04d}-film.wav")
            if d and pol: join(pol, I / f"{k:04d}-pol.wav", 10); d["manner"] = f"{k:04d}-pol.wav"
            done[k] = d; d or none.add(k); d and not pol and alone.add(w)
        if done[k]: items.append(dict(done[k], text=i["text"], seed=i["seed"], out=i["out"]))
    if none: sys.exit(f"no film line to take the voice from: {sorted(none)}")
    if alone: print("WARNING: no clear Polish line of", sorted(alone), "- the way of speaking comes from the film, an accent is likelier")
    (I / "manifest.json").write_text(json.dumps(dict(items=items), ensure_ascii=False)); (I / "texts.json").write_text(json.dumps({i["out"][:-4]: i["text"] for i in items}, ensure_ascii=False)); print(len(items), "takes ordered from Chatterbox")
