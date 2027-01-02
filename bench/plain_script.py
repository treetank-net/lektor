"""The script without an LLM: Polish subtitles laid on the film (lines.json, last field) -> learn/script/script.json, the same form as screenwriter.py writes, so every later stage works unchanged.
What can be read from the text alone: the kind of sentence from its marks and word lists (direction.plain), the stressed word = the last one with a meaning. No irony, no mood: those come only from the actor's own line in the sample. "rules": true lets script_goals.py keep a short subtitle short instead of drawing it out to the actor's length.
Usage (venv/od, from bench/): plain_script.py x PROJECT"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "proto"))
from direction import plain, split
from lektor import normalise_rules
FORM = dict(wh=("wh_question", "ask_plain"), ask=("yesno_question", "ask_yesno"), order=("order", "order"), call=("call", "call"), say=("statement", "plain"))


def sentences(text):
    t = normalise_rules(re.sub(r"[„”\"«»]", "", text)).strip(); t = t if re.search(r"[.?!…,]$", t) else t + "."; Q = [q for q in split(t) if re.search(r"\w", q)]; out = []
    for q in Q:
        d = plain(q)[0]; form, mel = FORM[d["kind"]]
        if d["kind"] == "say" and re.search(r"(\.\.\.|…|,)$", q): form, mel = "unfinished", "unfinished"
        out.append(dict(pl=q, form=form, melody=mel, main=d["main"], strength=.8, emotion="neutral", voice="normal", breath=0, rough=0, say="", tempo="normal", loud=0, pause=.2, cannot="", sure=.7, other=None, take="", why="from the punctuation, no LLM"))
    return out


if __name__ == "__main__":
    B = Path(sys.argv[2]).expanduser(); L = json.load(open(B / "lines.json")); P = json.load(open(B / "project.json")); O = B / "learn/script"; O.mkdir(parents=True, exist_ok=True); bare = [l[0] for l in L if not l[5].strip()]
    if bare: sys.exit(f"lines without a Polish text: {bare}. Without an LLM the film needs Polish subtitles")
    (O / "script.json").write_text(json.dumps(dict(scene="", rules=True, people=P.get("people", {}), lines={l[0]: dict(seen="", to="", heard="", emotion="neutral", detected="no basis", sentences=sentences(l[5])) for l in L}), ensure_ascii=False, indent=1)); print(len(L), "lines written from the subtitles")
