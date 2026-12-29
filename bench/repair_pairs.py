"""Lines for the paired profile (the owner's process, 2026-12-29 19:05): the generator says the lines the actress has said, then the two are compared moment by moment. Usage: (venv/od) x BENCH -> out/repair_pairs/in, then on jmpc xvoice_run.py out/repair_pairs/in out/repair_pairs/out
40 lines of Dulska spread over the play, 1.6-5 s, her length, the same sample as in robot_actress.py; test lines and the sample left out."""
import json, shutil
from robot_actress import B, C, LINES, SAMPLE, W
if __name__ == "__main__":
    U = [u for u in json.load(open(C / "unclear.json")) if u["who"] == "DULSKA" and 1.6 < u["t1"] - u["t0"] < 5 and len(u["text"].split()) >= 4 and not any(u["act"] == a and abs(u["t0"] - t) < .2 for a, t, *_ in LINES + SAMPLE)]; U = [U[int(i * len(U) / 40)] for i in range(40)]; D = B / "out/repair_pairs/in"; D.mkdir(parents=True, exist_ok=True); shutil.copy(W / "in/wzor.wav", D); json.dump(U, open(D / "lines.json", "w"), ensure_ascii=False)
    json.dump({"items": [dict(ref="wzor.wav", ref_text=" ".join(g[2] for g in SAMPLE), ref_lang="pl", text=u["text"] + ".", dur=round(u["t1"] - u["t0"] + .05, 2), seed=0, out=f"{i}.wav") for i, u in enumerate(U)]}, open(D / "manifest.json", "w"), ensure_ascii=False); print(len(U), "lines", sum(u["t1"] - u["t0"] for u in U), "s")
