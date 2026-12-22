"""Dub translation with a length budget (owner, 2026-12-22 21:03: "We're not going to be home until after midnight."
vs "W domu będziemy po północy." is 2x shorter; stretching it drew out the "w" and left a pause).

Every line gets a syllable budget: the actor's speech time (forced-aligned words, pauses over 0.3 s left out) times
the Polish voice's own rate (syllables per second of speech, measured on the current Edge renderings of that voice).
An LLM rewrites the Polish line to that budget, seeing the whole scene in order (who speaks to whom, the lines
around it). Then a fit loop: each new line is spoken by Edge, its speech time measured against the actor's, and
lines still more than 15 % off go back once with that feedback.

Usage (venv/edge): length_translate.py VOCALS PLAN.json WP_DIR OUT_DIR [--llm CMD] [--ids 5,6,...]
  WP_DIR: word-prosody output (en_words_fa.json, NNNN-edge.json of the current translation)
Writes OUT_DIR/plan.json (lines with the new "say", old one in "say_old"), OUT_DIR/en_words*.json,
OUT_DIR/length.json (budget, rounds, measured lengths).
"""
import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from melody_translate import syll_en, syll_pl  # noqa: E402

PROMPT = """You are writing the Polish DUB of an old American film (Night of the Living Dead, 1968, opening scene:
siblings Johnny and Barbra drive to their father's grave in a cemetery; Johnny is bored and sarcastic, teases her
because she was scared there as a child; the scene ends when a ghoul attacks). The Polish lines are spoken over the
actors' mouths, so each must take about as long to say as the English line: a SYLLABLE BUDGET is given per line.

Rules:
- same meaning and attitude as the English in this situation (not the old Polish line's wording if it is off);
  natural spoken Polish a dubbing actor would say, colloquial where the English is, no calques, no bookish words;
- hit the budget: within 1 syllable of it (count Polish syllables = vowels; "i" before a vowel is not one);
  fill a long budget with what the English actually says (it is usually longer than the old Polish line), never
  with filler words that add nothing; shorten a too-long line by dropping what the English does not say;
- keep a pause where the English has one (marked "| pause |"): split the Polish there too (comma, full stop);
- speaker's gender in Polish verb forms: Barbra female, Johnny male; Johnny is "Dżoni" when addressed, Barbra is
  "Barbara" (vocative "Barbaro");
- line ending: a question stays a question, an exclamation stays one; a tag question ("huh?", "right?",
  "all right?") stays a question in Polish ("co?", "nie?", "dobra?").

The scene (all lines in order; the ones to rewrite are marked >>, with their budget):
{scene}

Reply with only a JSON array of objects {{"id": int, "say": str, "syllables": int}}."""

FEEDBACK = """Some lines did not fit when spoken (Polish voice, measured). Rewrite only these, same rules, using the
measured result: a line that came out too long needs fewer syllables, too short needs more.
{items}
Reply with only a JSON array of objects {{"id": int, "say": str, "syllables": int}}."""


def speech_time(words, gap=0.3):
    """Seconds of speech: first word start to last word end, silences over `gap` left out."""
    t = words[-1][2] - words[0][1]
    for (_, _, e), (_, s, _) in zip(words, words[1:]):
        if s - e > gap:
            t -= s - e
    return t


def pauses(words, gap=0.3):
    out = []
    for (w, _, e), (_, s, _) in zip(words, words[1:]):
        out.append(w)
        if s - e > gap:
            out.append("| pause |")
    return " ".join(out + [words[-1][0]])


def ask(llm, prompt):
    r = subprocess.run(llm.split(), input=prompt, capture_output=True, text=True, check=True).stdout
    return {str(x["id"]): x for x in json.loads(re.search(r"\[.*\]", r, re.S)[0])}


def edge_time(text, voice, mp3):
    from word_prosody import edge_words
    ws = asyncio.run(edge_words(text, voice, mp3))
    return speech_time([tuple(w) for w in ws]) if ws else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocals"), ap.add_argument("plan"), ap.add_argument("wp"), ap.add_argument("out")
    ap.add_argument("--llm", default="claude -p --model sonnet")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    wp, out = Path(a.wp), Path(a.out)
    (out / "fit").mkdir(parents=True, exist_ok=True)
    plan = json.load(open(a.plan))
    enw = json.load(open(wp / "en_words_fa.json"))
    ids = a.ids.split(",") if a.ids else list(enw)
    lines = {str(ln["id"]): ln for ln in plan["lines"]}
    # the actor's own words only, as the build cuts his clip (42 held "It was from", the start of 43, and the first
    # rewrite added "To było z...")
    import word_prosody as wpm
    order = sorted(plan["lines"], key=lambda l_: l_["start"])
    wpm.NEIGHBOURS.update({str(l_["id"]): ((order[k - 1].get("text") or "") if k else "",
                                           (order[k + 1].get("text") or "") if k + 1 < len(order) else "")
                           for k, l_ in enumerate(order)})
    enw = {i: wpm.own_words(a.vocals, lines[i], [tuple(x) for x in w], plan["profiles"][lines[i]["spk"]]["hz"])
           for i, w in enw.items()}

    # the Polish voices' own rate: syllables per second of speech on the current renderings
    rate = {}
    for i in enw:
        ws = json.loads((wp / f"{int(i):04d}-edge.json").read_text())
        rate.setdefault(lines[i]["voice"], []).append((syll_pl(lines[i]["say"]), speech_time(ws)))
    rate = {v: sum(n for n, _ in xs) / sum(t for _, t in xs) for v, xs in rate.items()}
    print("rate (syll/s):", {v.split("-")[-1]: round(r, 2) for v, r in rate.items()}, file=sys.stderr)

    info = {}
    for i in ids:
        en_t = speech_time(enw[i])
        info[i] = {"en_s": round(en_t, 2), "en_syll": sum(syll_en(w) for w, _, _ in enw[i]),
                   "budget": max(2, round(en_t * rate[lines[i]["voice"]])), "say_old": lines[i]["say"],
                   "syll_old": syll_pl(lines[i]["say"])}
    who = lambda ln: "Barbra" if ln["voice"].startswith("pl-PL-Zofia") else "Johnny"
    scene = []
    for ln in sorted(plan["lines"], key=lambda l_: l_["start"]):
        i = str(ln["id"])
        if i in info:
            scene.append(f">> id {i} {who(ln)}: EN \"{pauses(enw[i])}\" (actor speaks {info[i]['en_s']} s) | PL "
                         f"now: \"{ln['say']}\" ({info[i]['syll_old']} syll) | BUDGET {info[i]['budget']} syllables")
        else:
            scene.append(f"   {who(ln)}: EN \"{ln.get('text', '')}\" | PL: \"{ln['say']}\"")
    new = ask(a.llm, PROMPT.format(scene="\n".join(scene)))

    for rnd in (1, 2):
        bad = []
        for i in ids:
            if i not in new:
                continue
            info[i].setdefault("rounds", []).append(new[i]["say"])
            pl_t = edge_time(new[i]["say"], lines[i]["voice"], out / "fit" / f"{int(i):04d}-r{rnd}.mp3")
            info[i].update(say=new[i]["say"], syll=syll_pl(new[i]["say"]), pl_s=round(pl_t, 2),
                           ratio=round(pl_t / max(info[i]["en_s"], 0.1), 2))
            if abs(info[i]["ratio"] - 1) > 0.15:
                bad.append(i)
        print(f"round {rnd}: {len(ids) - len(bad)} of {len(ids)} within 15 %", file=sys.stderr)
        if not bad or rnd == 2:
            break
        items = "\n".join(f"id {i}: EN \"{pauses(enw[i])}\" actor {info[i]['en_s']} s | yours: \"{info[i]['say']}\" "
                          f"spoken {info[i]['pl_s']} s ({'too long' if info[i]['ratio'] > 1 else 'too short'}, "
                          f"x{info[i]['ratio']}), {info[i]['syll']} syll; aim ~"
                          f"{round(info[i]['syll'] / info[i]['ratio'])} syll" for i in bad)
        new.update(ask(a.llm, FEEDBACK.format(items=items)))

    for i in ids:
        if "say" in info[i]:
            lines[i]["say_old"], lines[i]["say"] = lines[i]["say"], info[i]["say"]
    plan["lines"] = [ln for ln in plan["lines"] if str(ln["id"]) in enw]
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    for f in ("en_words.json", "en_words_fa.json"):
        shutil.copy(wp / f, out / f)
    (out / "length.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    for i in ids:
        m = info[i]
        print(f"{i:>3} actor {m['en_s']}s budget {m['budget']} | {m['say_old']} ({m['syll_old']}) -> {m.get('say')} "
              f"({m.get('syll')}, x{m.get('ratio')})")


if __name__ == "__main__":
    main()
