"""The generator says the line anew from a sketch: its own take with the actress's melody put on (out/repair/mel). keep = where on the way from noise to speech it starts. Usage: (venv/od) x BENCH 0|1|2|4 -> pitch from hers (middle, st), against the sketch; converts to out/repair/sketchNN/N.wav for repair_sidon.py"""
from repair_melody import *

if __name__ == "__main__":
    n = int(sys.argv[3]); torch.set_num_threads(1); s = LINES[n][2]; y = resample_poly(sf.read(O / f"her/{n}.wav")[0], 1, 2)
    for k in ("mel", "sketch20", "sketch35", "sketch50"):
        f = O / k / f"{n}.wav"
        if k.startswith("sk"):
            g = B / f"out/repair_sketch/out/{n}-{k[6:]}.wav"
            if not g.exists(): continue
            f.parent.mkdir(exist_ok=True); sf.write(f, level(resample_poly(sf.read(g)[0], 2, 1)), R, subtype="FLOAT")
        x = level(sf.read(f)[0]); print(f"{n + 1} {k:9} pitch from hers {away(resample_poly(x, 1, 2), y, s):.1f} st", flush=True)
