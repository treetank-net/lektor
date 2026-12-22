"""Dub translation with a length budget (owner, 2026-12-22 21:03: "We're not going to be home until after midnight."
vs "W domu będziemy po północy." is 2x shorter; stretching it drew out the "w" and left a pause).

Every line gets a syllable budget: the actor's speech time (forced-aligned words, pauses over 0.3 s left out) times
the Polish voice's own rate (syllables per second of speech, measured on the current Edge renderings of that voice).
An LLM translates the English line afresh for dubbing (the old voice-over Polish is not shown: it was shortened for
a lektor), seeing the whole scene in order, and gives four candidates around the budget. Each candidate is spoken
by Edge (with the trailing " tak" the build uses) and its speech time measured against the actor's; the one closest
to x1.0 wins. Lines still more than 15 % off go back once with all tried candidates and their times.
Known limit (22:10 run): choosing by length alone can drop content (38 lost "Barb" and the tag "nie?", 57 "jeden"),
because Edge speaks slower than the actor; the faithful candidates came out x1.2-1.6.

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
because she was scared there as a child; the scene ends when a ghoul attacks). This is dubbing, not a voice-over:
the Polish lines are acted over the actors' mouths, so each must take about as long to say as the English line, and
sound like something a Polish person would really say in that moment. A SYLLABLE BUDGET is given per line.

Rules:
- translate from the English, for the situation: same meaning, attitude and register (colloquial where the English
  is, "Well," / "Oh, look," carry tone: render the tone, not the word); no calques, no bookish words;
- give FOUR candidates per line, all natural, of different lengths around the budget: about budget-2, budget,
  budget+1, budget+2 syllables (count Polish syllables = vowels; "i" before a vowel is not one); fill length with
  what the English actually says, never with filler that adds nothing;
- keep a pause where the English has one (marked "| pause |"): split the Polish there too (comma, full stop);
- speaker's gender in Polish verb forms: Barbra female, Johnny male; Johnny is "Dżoni" when addressed, Barbra is
  "Barbara" (vocative "Barbaro");
- line ending: a question stays a question, an exclamation stays one; a tag question ("huh?", "right?") stays a
  question in Polish ("co?", "nie?", "dobra?") unless in context it is not really asking.

The scene (all lines in order; the ones to translate are marked >>, with their budget):
{scene}

Reply with only a JSON array of objects {{"id": int, "candidates": [str, str, str, str]}}."""

FEEDBACK = """None of these candidates fitted when spoken (Polish voice, measured against the actor). Give four new
candidates for each, same rules, using the measurements: too long needs fewer syllables, too short needs more.
{items}
Reply with only a JSON array of objects {{"id": int, "candidates": [str, str, str, str]}}."""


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
    """Speech time as the build measures it: Edge says the line with a trailing " tak" (so its last word is not
    sentence-final), word edges up to that word."""
    from word_prosody import edge_words
    ws = asyncio.run(edge_words(text.rstrip(" .!?") + " tak", voice, mp3))
    if len(ws) >= 2 and ws[-1][0].strip(".,") == "tak":
        cut = ws[-1][1]
        ws = ws[:-1]
        ws[-1] = (ws[-1][0], ws[-1][1], min(ws[-1][2], cut))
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
            scene.append(f">> id {i} {who(ln)}: \"{pauses(enw[i])}\" (actor speaks {info[i]['en_s']} s) | BUDGET "
                         f"{info[i]['budget']} syllables")
        else:
            scene.append(f"   {who(ln)}: \"{ln.get('text', '')}\"")
    new = ask(a.llm, PROMPT.format(scene="\n".join(scene)))

    for rnd in (1, 2):
        bad = []
        for i in ids:
            if i not in new:
                continue
            tried = []
            for c, txt in enumerate(new[i].get("candidates") or []):
                pl_t = edge_time(txt, lines[i]["voice"], out / "fit" / f"{int(i):04d}-r{rnd}c{c}.mp3")
                tried.append({"say": txt, "syll": syll_pl(txt), "pl_s": round(pl_t, 2),
                              "ratio": round(pl_t / max(info[i]["en_s"], 0.1), 2)})
            info[i].setdefault("candidates", []).extend(tried)
            best = min(info[i]["candidates"], key=lambda x: abs(x["ratio"] - 1))
            info[i].update(say=best["say"], syll=best["syll"], pl_s=best["pl_s"], ratio=best["ratio"])
            if abs(best["ratio"] - 1) > 0.15:
                bad.append(i)
        print(f"round {rnd}: {len(ids) - len(bad)} of {len(ids)} within 15 %", file=sys.stderr)
        if not bad or rnd == 2:
            break
        items = "\n".join(f"id {i}: EN \"{pauses(enw[i])}\" actor {info[i]['en_s']} s | tried: "
                          + "; ".join(f"\"{x['say']}\" {x['pl_s']} s ({x['syll']} syll)" for x in info[i]["candidates"])
                          for i in bad)
        new = ask(a.llm, FEEDBACK.format(items=items))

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
        print(f"{i:>3} actor {m['en_s']}s budget {m['budget']} | {m['say_old']} -> {m.get('say')} "
              f"({m.get('syll')}, x{m.get('ratio')})  others: "
              + " / ".join(f"{x['say']} x{x['ratio']}" for x in m.get("candidates", []) if x["say"] != m.get("say")))


if __name__ == "__main__":
    main()
