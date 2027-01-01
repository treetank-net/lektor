"""The whole scene by the program alone, unattended, on jmpc (the owner, 2026-12-30 01:22). Follows xvoice_run.py: judges every new raw take, and when the generator stops, cleans the best two of every line.
Usage (jmpc, from ~/.cache/lektor-bench): venv/od/bin/python code/bench/night_scene.py x BENCH run HH:MM   (HH:MM = stop waiting for takes) | words FILES (whisper, needs PYTHONPATH=venv/fw-lib) | judge FILE | finish FILE | missing
Judging a RAW take, before any cleaning. Marks 0..1: said (letters whisper heard against the text), jump and climb of pitch (a wobble in the raw take stays after cleaning), long (a stretched vowel), every sentence apart: melody (melody_report.py), main (is the main word of scene_plan.py the strongest). A cut end = out.
total = .6 * the weakest + .4 * the mean. The borders are set by hand and NOT checked against the owner's ear; the scene is the test.
Then the best take through Sidon four times (shifted by 0, 5, 10, 15 ms), sidon_many.py patch, card.py; later the second best; result.json takes the one with the higher total minus blur over .35."""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
A = sys.argv[3:]; B = Path(sys.argv[2]).expanduser(); N = os.environ.get("NIGHT", "night"); I, O = B / f"out/{N}_out", B / f"out/{N}_scene"; HERE = Path(__file__).resolve().parent; PY = sys.executable; SHIFT = (0, 5, 10, 15)
soft = lambda v, bad, good: min(max((v - bad) / (good - bad), 0.), 1.)
sentences = lambda t: re.split(r"(?<=[.?!])\s+", t)
text_of = lambda: {i["out"]: i["text"] for i in json.load(open(B / f"out/{N}_in/manifest.json"))["items"]}


def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub(*a, env=None, limit=1800):
    r = subprocess.run([PY, *map(str, a)], capture_output=True, text=True, timeout=limit, env=os.environ | {"OMP_NUM_THREADS": "1"} | (env or {}), cwd=HERE)
    if r.returncode: raise RuntimeError(r.stderr[-400:])
    return r.stdout


def words(files):
    import difflib, numpy as np, soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    from faster_whisper import WhisperModel
    m = WhisperModel(str(B / "models/whisper-small"), device="cpu", compute_type="int8", cpu_threads=1); T = text_of(); plain = lambda s: re.sub(r"\W", "", s.lower().replace("dżoni", "johnny").replace("pitsburg", "pittsburgh").replace("ó", "u").replace("ż", "rz"))
    for f in files:
        x, sr = sf.read(f, dtype="float32"); x = resample_poly(np.pad(x, sr // 4), 16000 // gcd(sr, 16000), sr // gcd(sr, 16000)).astype("float32"); h = " ".join(s.text for s in m.transcribe(x, language="pl", condition_on_previous_text=False)[0]).strip(); a, b = plain(T[Path(f).name]), plain(h)
        print(json.dumps(dict(f=Path(f).name, heard=h, said=round(difflib.SequenceMatcher(None, a, b, False).ratio(), 2)), ensure_ascii=False), flush=True)


def judge(f):
    f = Path(f); sys.argv = [sys.argv[0], "x", str(B), "0", "1"]; import numpy as np, soundfile as sf, torch, voice_tools
    torch.set_num_threads(1); import defects
    from auto_stress import Sound, words_of
    from detect import describe
    from director import cut
    from melody_report import report
    from scene_plan import PLAN
    global sentences
    if os.environ.get("SCRIPT"): import direction; sentences = direction.split; PLAN = {k: [("up" if d["kind"] == "ask" else "down", d["main"], "") for d in v] for k, v in direction.LLM.items()}
    from waves import MED
    text = text_of()[f.name]; key = int(f.name[:4]); m = defects.measure(f, text); out = dict(cut=bool(cut(f)), jump=m["jump"], climb=m["climb"], long=m["long"], sentences=[]); marks = dict(jump=soft(m["jump"][0], 10, 5), climb=soft(m["climb"][0], 14, 8), long=soft(m["long"][0], 5, 2.6))
    x, sr = sf.read(f); M = voice_tools.Sound(x, float(sr)); h = M.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.).selected_array["frequency"]; MED["X", 1] = float(np.median(h[h > 0])); W = words_of(text); S = Sound(M, "X", W); Q = sentences(text); e = np.convolve(x ** 2, np.ones(sr // 50), "same"); at, n = [0], 0
    for q in Q[:-1]:  # the quietest place between the last vowel of a sentence and the first of the next
        n += len(words_of(q)); k = next(i for i, r in enumerate(S.syl) if r[0] >= n); a, b = int(S.t[S.vow[k - 1][1]] * sr), int(S.t[S.vow[k][0]] * sr); at.append(a + int(np.argmin(e[a:max(b, a + 1)])))
    at.append(len(x)); out["cuts"] = [round(a / sr, 3) for a in at]
    for j, (q, (a, b), (end, main, _)) in enumerate(zip(Q, zip(at, at[1:]), PLAN[key], strict=True)):
        g = O / f"tmp/{f.stem}-{j}.wav"; sf.write(g, x[a:b], sr, subtype="FLOAT"); s = dict(text=q)
        try:
            r = report(g, q, end); s |= dict(melody=r["total"], marks=r["marks"], lines=r["lines"]); marks[f"melody{j}"] = r["total"] if r["marks"] else .4  # no tone in the last syllable: unknown, not bad
        except Exception as z: s["failed"] = repr(z)[:120]; marks[f"melody{j}"] = .4  # one syllable: nothing to compare
        try:
            d = describe(voice_tools.Sound(str(g)), q); o = sorted(d["out"])[::-1]; p = o.index(d["out"][d["words"].index(main)]) + 1; s |= dict(place=p, strongest=d["words"][d["main"]], end=round(d["end"], 1), span=round(d["span"], 1)); marks[f"main{j}"] = {1: 1., 2: .75, 3: .5}.get(p, .3)
        except Exception as z: s["failed2"] = repr(z)[:120]
        out["sentences"].append(s)
    out["marks"] = {k: round(v, 2) for k, v in marks.items()}; (O / f"judged/{f.stem}.json").write_text(json.dumps(out, ensure_ascii=False))


def finish(f):  # four cleanings -> one clip with its card
    f = Path(f); text = text_of()[f.name]; D = O / f"clean/{f.stem}"; print(sub(HERE / "sidon_many.py", "x", B, f, D, text, *(f"{O}/sidon/{f.stem}-{s}.wav:{s}" for s in SHIFT)))
    print(sub(HERE / "card.py", "x", B, D / "patch.wav", text, f))


def rank():
    J = {}; W = {w["f"]: w for w in map(json.loads, open(O / "words.jsonl"))}
    for p in sorted((O / "judged").glob("*.json")):
        j = json.load(open(p)); w = W.get(p.stem + ".wav")
        if w is None: continue
        j.update(take=p.stem, heard=w["heard"], said=w["said"]); J.setdefault(int(p.stem[:4]), []).append(j)
    for k, v in J.items():
        best = max(j["said"] for j in v)  # whisper itself is wrong on some lines: counted from the line's best take
        for j in v: m = [*j["marks"].values(), soft(j["said"] - best, -.25, -.03)]; j["total"] = round(.6 * min(m) + .4 * sum(m) / len(m) - 2 * j["cut"], 3)
        v.sort(key=lambda j: -j["total"])
    return J


def watch(stop):
    T = text_of(); bad = {}
    while True:
        late = time.time() > stop or (B / "out/guard-gen.json").exists() and "done" in json.load(open(B / "out/guard-gen.json")); now = time.time()
        have = [f for f in sorted(I.glob("*.wav"), key=lambda f: f.stem.split("-")[::-1]) if f.name in T and now - f.stat().st_mtime > 10]
        done = {json.loads(l)["f"] for l in open(O / "words.jsonl")} if (O / "words.jsonl").exists() else set(); new = [f for f in have if f.name not in done][:20]
        if new:
            with open(O / "words.jsonl", "a") as o: o.write(sub(__file__, "x", B, "words", *new, env={"PYTHONPATH": str(B / "venv/fw-lib"), "OMP_NUM_THREADS": "1"}, limit=300 + 60 * len(new)))
        new = [f for f in have if not (O / f"judged/{f.stem}.json").exists() and bad.get(f.name, 0) < 2][:20]

        def one(f):
            try: sub(__file__, "x", B, "judge", f)
            except Exception as e: bad[f.name] = bad.get(f.name, 0) + 1; say("judge failed", f.name, str(e)[-300:])
        with ThreadPoolExecutor(1) as p: list(p.map(one, new))
        if new: say("judged", len(list((O / "judged").glob("*.json"))), "of", len(have))
        elif late: return
        else: time.sleep(60)


def run(until):
    import soundfile as sf, numpy as np
    for d in ("tmp", "judged", "sidon-in", "sidon", "clean"): (O / d).mkdir(parents=True, exist_ok=True)
    (B / "listen/fale/tmp").mkdir(parents=True, exist_ok=True); h, m = map(int, until.split(":")); t = time.localtime(); stop = time.mktime((*t[:3], h, m, 0, 0, 0, -1)); stop += 86400 * (stop < time.time() - 43200); watch(stop); J = rank(); (O / "rank.json").write_text(json.dumps(J, ensure_ascii=False)); say("lines", len(J))
    for turn in (0, 1):  # every line once, then the second best
        L = [v[turn] for v in J.values() if len(v) > turn]
        for j in L:
            x, sr = sf.read(I / f"{j['take']}.wav")
            for s in SHIFT:
                g = O / f"sidon-in/{j['take']}-{s}.wav"; g.exists() or sf.write(g, np.r_[np.zeros(sr * s // 1000), x], sr, subtype="FLOAT")
        say("sidon, turn", turn); r = subprocess.run([str(B / "venv/xv/bin/python"), str(HERE / "repair_sidon.py"), str(B), str(O / "sidon-in"), str(O / "sidon"), "cuda"], capture_output=True, text=True, timeout=9000); r.returncode and say("sidon failed", r.stderr[-400:])

        def one(j):
            c = O / f"clean/{j['take']}/patch.card.json"
            try: c.exists() or sub(__file__, "x", B, "finish", I / f"{j['take']}.wav")
            except Exception as e: say("finish failed", j["take"], str(e)[-300:])
        with ThreadPoolExecutor(1) as p: list(p.map(one, L))
        say("result", result(J), "lines after turn", turn)


def result(J):  # of the cleaned takes the better one, minus blur; a sure defect costs half a point
    R = {}
    for k, v in J.items():
        o = []
        for j in v[:2]:
            c = O / f"clean/{j['take']}/patch.card.json"
            if c.exists(): c = json.load(open(c)); b = max([float(q) for q in re.findall(r"rozmył głos \(([\d.]+)\)", " ".join(c["listen"]))] or [0]); o.append((round(j["total"] - max(b - .35, 0) - .5 * bool(c["sure"]), 3), j["take"], b, c["sure"], c["listen"]))
        if o: R[k] = max(o)
    (O / "result.json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); return len(R)


def missing():  # on any machine: finish the cleaned takes which have no card yet, then choose again
    J = {int(k): v for k, v in json.load(open(O / "rank.json")).items()}; L = [j["take"] for v in J.values() for j in v[:2] if not (O / f"clean/{j['take']}/patch.card.json").exists()]; say(len(L), L)

    def one(t):
        try: sub(__file__, "x", B, "finish", I / f"{t}.wav")
        except Exception as e: say("finish failed", t, str(e)[-300:])
    with ThreadPoolExecutor(4) as p: list(p.map(one, L))
    say("result", result(J), "lines")


if __name__ == "__main__": sys.path.insert(0, str(HERE)); c = A[0]; words(A[1:]) if c == "words" else judge(A[1]) if c == "judge" else finish(A[1]) if c == "finish" else missing() if c == "missing" else run(A[1])
