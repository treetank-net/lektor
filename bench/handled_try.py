"""Does handling the sample (Praat's Change gender with NO shift) bring lost words back? "Z Tomem zrobilismy tak, ze zabija sie..." was broken in every take from the plain sample (12:27, four draws) and whole in five of five from handled ones (17:40-19:00). The takes differ in age too, so both are made anew here: a = plain sample, b = handled without a shift; the same draws, lengths, text.
Usage (venv/od, from bench/): handled_try.py make|speak|measure BENCH -> projects/cellar-match/out/handled_*, out/handled/measure.json"""
import importlib.machinery, importlib.util, json, shutil, sys
from pathlib import Path
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/handled_in", B / "out/handled"; LINES = [7, 19, 23, 31, 33, 38, 39]
if C == "make":
    from voice_match import shift
    items = {i["out"][:-4]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}; (I / "ref").mkdir(parents=True, exist_ok=True); M = []
    for k in LINES:
        for r in (0, 2):
            i = items[f"{k:04d}-{r}"]; a = i["ref"]; b = a.replace(".wav", "-b.wav"); shutil.copy(P / "out/run_in" / a, I / a); shutil.copy(I / a, I / b); shift(I / b, 0); M += [i | dict(ref=a, out=f"{k:04d}-{r}a.wav"), i | dict(ref=b, out=f"{k:04d}-{r}b.wav")]
    json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(M), "takes")
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); m.Project(P).gpu("handled", ["venv/xv/bin/python", "code/bench/xvoice_run.py", "{w}/handled_in", "{w}/handled_raw"], ["out/handled_in"], ["out/handled_raw"], 90)
else:
    from heard import heard
    O.mkdir(parents=True, exist_ok=True); R = {}
    for i in json.load(open(I / "manifest.json"))["items"]:
        n = i["out"][:-4]; R[n] = heard(P / "out/handled_raw" / i["out"], i["text"])
        if n[-1] == "a": R[n[:-1] + "old"] = heard(P / f"out/run_raw/{n[:-1]}.wav", i["text"])
    for w, s in (("old", "the takes in the film"), ("a", "plain sample, anew"), ("b", "handled sample")): q = {k: v for k, v in R.items() if k[6:] == w}; print(f"{s:24} broken {sum(v['broken'] for v in q.values())} of {len(q)}, worst phrase in the middle {sorted(v['worst'] for v in q.values())[len(q) // 2]}:", [k for k, v in q.items() if v["broken"]])
    for k, v in sorted(R.items()): print(k, v["worst"], v["heard"][:140])
    json.dump(R, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
