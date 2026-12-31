"""Do words get lost because several lines are spoken in one take? In the cellar scene 6 of 9 recordings of several lines came out broken, 1 of 18 of single ones. The broken five said line by line, each with the very sample and draw of the whole recording, its time shared out by syllables.
Usage (venv/od, from bench/, env as for a project): split_try.py make|speak|measure BENCH -> projects/cellar-match/out/split_*, out/split/measure.json"""
import importlib.machinery, importlib.util, json, re, shutil, sys
from pathlib import Path
C, B = sys.argv[1], Path(sys.argv[2]).expanduser().resolve(); P = B / "projects/cellar-match"; I, O = P / "out/split_in", B / "out/split"; WHOLE = [7, 19, 23, 31, 33]
items = {i["out"][:-4]: i for i in json.load(open(P / "out/run_in/manifest.json"))["items"]}; G = json.load(open(P / "learn/script/groups.json")); S = json.load(open(P / "learn/script/script.json"))["lines"]; say = lambda j: " ".join(q["pl"] for q in S[j]["sentences"]); syl = lambda t: len(re.findall(r"[aeyoóuąę]|i(?![aeoóuąę])", t.lower()))
if C == "make":
    (I / "ref").mkdir(parents=True, exist_ok=True); M = []
    for k in WHOLE:
        for r in (0, 2):
            i = items[f"{k:04d}-{r}"]; shutil.copy(P / "out/run_in" / i["ref"], I / i["ref"]); n = syl(i["text"])
            for j in G[str(k)]: M.append(i | dict(text=say(j), dur=round(max(i["dur"] * syl(say(j)) / n, .8), 2), out=f"{int(j):04d}-{r}.wav"))
    json.dump(dict(items=M), open(I / "manifest.json", "w"), ensure_ascii=False, indent=1); print(len(M), "takes"); [print(m["out"], m["dur"], m["text"]) for m in M if m["out"].endswith("-0.wav")]
elif C == "speak":
    L = importlib.machinery.SourceFileLoader("lek", str(Path(__file__).resolve().parent.parent / "lektor")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader("lek", L)); L.exec_module(m); m.Project(P).gpu("split", ["venv/xv/bin/python", "code/bench/xvoice_run.py", "{w}/split_in", "{w}/split_raw"], ["out/split_in"], ["out/split_raw"], 90)
else:
    from heard import heard
    O.mkdir(parents=True, exist_ok=True); R = {}
    for i in json.load(open(I / "manifest.json"))["items"]: f = P / "out/split_raw" / i["out"]; h = heard(f, i["text"]); R[i["out"][:-4]] = dict(text=i["text"], **h); print("BROKEN" if h["broken"] else "ok    ", i["out"], h["worst"], i["text"], "|", h["heard"], flush=True)
    for k in WHOLE: print(k, {r: [j for j in G[str(k)] if R[f"{int(j):04d}-{r}"]["broken"]] for r in (0, 2)})
    json.dump(R, open(O / "measure.json", "w"), ensure_ascii=False, indent=1)
