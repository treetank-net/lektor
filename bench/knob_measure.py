"""Does X-Voice's pull towards the sample (cfg) steer the likeness to the actor? Ben, five lines, way F, the same draw. And: does a clear base repair his words? Usage (venv/od, from bench/): knob_measure.py BENCH"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from heard import heard
from voice_like import embed, hz
B = Path(sys.argv[1]).expanduser(); P = B / "projects/cellar-match"; O = B / "out/ben2/takes"; R = B / "out/reg"; N = []
before = lambda n: next(f for f in (B / "out/ben2/before" / n, P / "out/run_raw" / n) if f.exists())  # takes a later stage has replaced
for i in json.load(open(P / "out/ben2_in/manifest.json"))["items"]:
    if (O / i["out"]).exists(): a, b = heard(before(i["out"]), i["text"]), heard(O / i["out"], i["text"]); print(i["out"][:6], i["text"][:40], "| mumbled base", a["off"], a["heard"][:50], "| clear base", b["off"], b["heard"][:60]); N.append((a["off"] > .12, b["off"] > .12))
print("broken: mumbled base", sum(a for a, _ in N), "clear base", sum(b for _, b in N), "of", len(N)); T = {i["out"][:4]: i["text"] for i in json.load(open(B / "out/knob/manifest.json"))["items"]}; u = lambda m: m / np.linalg.norm(m); e = lambda f: embed(*sf.read(f, dtype="float32")); film = {f.stem: e(f) for f in sorted((R / "sidon").glob("*.wav"))}; m = u(np.mean(list(film.values()), 0))
for c in ("10", "20", "30", "45", "60"):
    F = {k: (R / f"clean/{k}-f0.wav" if c == "30" else B / f"out/knob/clean/{k}-c{c}.wav") for k in T}; F = {k: f for k, f in F.items() if f.exists()}
    if len(F) < 5: print("pull", c, "missing"); continue
    V = {k: e(f) for k, f in F.items()}; K = list(V); print("pull", c, "| himself %.2f" % (u(np.mean(list(V.values()), 0)) @ m), "| single line to the actor %.2f" % np.mean([v @ m for v in V.values()]), "| to its own film line %.2f" % np.mean([V[k] @ film[k] for k in K]), "| one voice %.2f" % np.mean([V[a] @ V[b] for a in K for b in K if a != b]), "| height off %.1f st" % np.median([abs(12 * np.log2(hz(F[k]) / hz(R / f"sidon/{k}.wav"))) for k in K]), "| words off", [heard(F[k], T[k])["off"] for k in K])
