"""From the film to an annotated Polish script: translation and direction in ONE pass by an LLM which sees what the source shows.
Usage (from bench/): brief B -> learn/script/{brief.md, sheetN.jpg}: per line the English words with how the ACTOR said each one (learn/actor/lines.json), times, room for syllables, three film frames | write B [--llm CMD] -> script.json | review B [--llm CMD] = a second reader, a Polish dialogue editor, corrects single lines | check B
script.json: {"scene": .., "people": {..}, "lines": {KEY: {"seen": what the frames show, "to": whom, "sentences": [{"pl", "melody" (a name from melodies.PACK), "main" (word of pl), "strength" 0.6-1.4, "tempo", "loud" dB, "pause" s after, "cannot" what the tools cannot do, "why"}]}}}
The LLM is not shown our earlier Polish text or goals. A person can edit script.json; without an LLM direction.plain() gives the same kind of data from punctuation."""
import json, re, subprocess, sys
from pathlib import Path
from actor_read import lines
from melodies import PACK
from project import conf
B = Path(sys.argv[2]).expanduser(); O = B / "learn/script"; C = conf(B); T0 = C["t0"]; WHO = {k: f"{k}: {v}" if v.startswith(("man,", "woman")) else v for k, v in C["people"].items()}; FORMS = dict(statement="", wh_question="asks with who/what/which/how", yesno_question="", rhetorical="a question which wants no answer", doubt="wonders aloud", echo="repeats what was heard, asks to confirm", order="", call="a name or a shout", exclamation="", unfinished="goes on or is broken off")
WEAK = "się cię mi ci go mu jest są i a w z na do że to".split()
EMO = "neutral amused ironic irritated angry sad tired tender scared alarmed curious bored excited solemn".split(); syl = lambda t: len(re.findall(r"[aeiouyąęó]", re.sub(r"i(?=[aeouyąęó])", "", t.lower()))); words = lambda t: re.sub(r"[^\w ]", " ", t.lower()).split()


def brief():
    O.mkdir(parents=True, exist_ok=True); (O / "f").mkdir(exist_ok=True); L = lines(); A = json.load(open(B / "learn/actor/lines.json")); film = B / C["film"]; out = []
    for j in range(0, len(L), 14):
        P, tile = [], []
        for r, l in enumerate(L[j:j + 14]):
            for c, t in enumerate((l[2] + .1, (l[2] + l[3]) / 2, l[3] - .1)):
                f = O / f"f/{int(l[0]):04d}-{c}.jpg"; P.append(["ffmpeg", "-y", "-v", "error", "-ss", f"{t - T0:.2f}", "-i", str(film), "-frames:v", "1", "-vf", f"scale=256:-1,drawtext=text='line {l[0]}':x=5:y=5:fontsize=20:fontcolor=yellow:box=1:boxcolor=black", str(f)]); tile.append((f, c + 3 * (r % 2), r // 2))
        for i in range(0, len(P), 3): assert all(p.wait() == 0 for p in [subprocess.Popen(["nice", "-n", "19", *c]) for c in P[i:i + 3]])
        a = [x for f, *_ in tile for x in ("-i", str(f))]; subprocess.run(["ffmpeg", "-y", "-v", "error", *a, "-filter_complex", f"xstack=inputs={len(tile)}:layout={'|'.join(f'{c * 256}_{r * 192}' for _, c, r in tile)}:fill=black", "-q:v", "4", str(O / f"sheet{j // 14}.jpg")], check=True)
    for j, l in enumerate(L):
        a = A[l[0]]; room = (L[j + 1][2] if j + 1 < len(L) else l[3] + 1) - l[2]; w = [f"{q['w']}{'' if q['sure'] >= .6 else ' [heard badly]'}({'?' if q['hi'] is None else '%+.0f' % q['hi']},{q['db']:.0f},x{q['long']:.1f})" + (f" <pause {q['pause']}s>" if (q["pause"] or 0) > .18 else "") for q in a["words"]]
        out.append(f"### {l[0]} | {WHO[l[1]]} | speaks {l[3] - l[2]:.1f} s from {l[2] - T0:.1f} s, next line starts {room:.1f} s after its start | Polish: about {round((l[3] - l[2]) * 5)} syllables, never over {round(min(room, l[3] - l[2] + .6) * 6)}\n{l[4]}\n" + (f"detected mood: {a['feel']['mood']} (certainty {a['feel']['sure']}; arousal {a['feel']['arousal']:+.1f}, dominance {a['feel']['dominance']:+.1f}, valence {a['feel']['valence']:+.1f}, loudness {a['feel']['loudness']:+.1f}, tempo {a['feel']['tempo']:+.1f})\n" if "feel" in a else "") + "actor: " + (f"voice {a.get('level'):+.0f} st against own usual, range {a.get('range'):.0f} st; " + " ".join(w) if a.get("level") is not None else "not measured"))
    pack = "\n".join(f"- {n}: {p['when']}" for n, p in PACK.items())
    (O / "brief.md").write_text(f"""You are the translator AND the dubbing director of a film scene. Write the Polish dubbing script, with a note for every sentence on how it is to be said. A speech program will carry the notes out.

Scene: {C["title"]}. {C["about"]} First open the frames: {', '.join(f'sheet{i}.jpg' for i in range((len(L) + 13) // 14))} (three frames per line: beginning, middle, end; the number is the line's). See who is speaking, to whom, how close, what they do. Who speaks was found by a program from the voices (S0, S1 ... = one voice each): when the frames, the names or the sense of the talk show it is wrong for a line, give the right one in "who". If a line is said off screen, say so.

"actor" = measured on the original voice, for every word: (height in semitones against the middle of the line, loudness in dB against the loudest word, length against the line's tempo). Numbers can be wrong where music plays (a lone +10 or more is suspect). Use them to find WHICH word the actor stresses and how strongly, the ending, the pauses, the mood. Do not copy the English melody: Polish stresses other syllables and has its own endings. Move the stress onto the Polish word with the same meaning, unless Polish wants another one.

"detected mood" = a program's guess from the voice, each number against the same speaker's other lines (0 = usual, +1 = one spread more). Valence below 0 = unpleasant. It is a hint: low certainty means little, and it does not hear irony, teasing or a joke at all. Correct it from the picture and the meaning. The English text and the word list can also be wrong ("heard badly"): correct them the same way and say so in "heard".

Melodies you can order, by name (nothing else exists):
{pack}

Rules: natural spoken Polish of today, short, as a person would say it, meaning and jokes kept, the whole scene consistent; each line answers the one before it. Spell foreign names so that a Polish speech program says them right (Johnny = Dżoni, Cooper = Kuper), and inflect them. A rhetorical, doubtful or echoed question is not an ordinary question: choose its melody by what the speaker wants. You are the last person to decide: nobody corrects the script after you, a program only makes several recordings and picks the one nearest to your notes. So check each decision against the picture, the actor and the lines around it. "sure" is honest: below 0.7 give "other", the second best way, and both will be recorded. "main" is ONE word. Do not give every line a strong emotion; plain lines are plain. If something is needed that the melodies cannot give (whisper, laughter, crying, a changed voice), write it in "cannot".

Answer with ONLY a JSON object:
{{"scene": "2-3 sentences: the situation and how the mood changes", "people": {{{", ".join(f'"{k}": "who this is"' for k in WHO)}}}, "lines": {{"<line number>": {{"seen": "what the frames show, short", "to": "to whom", "who": "only if the given speaker is wrong: the right one, {"|".join(WHO)}", "heard": "corrected English, or empty", "emotion": "one of: {" ".join(EMO)}", "detected": "agree|corrected|no basis", "sentences": [{{"pl": "one Polish sentence with punctuation", "form": "one of: {" ".join(FORMS)}", "melody": "name", "main": "the stressed word exactly as in pl, lower case", "strength": 0.6-1.4, "tempo": "slow|normal|fast", "loud": -4..4, "pause": seconds of pause after it, "cannot": "", "sure": 0-1, "other": {{"melody": "name", "main": "word"}} or null, "take": "what to listen for when choosing among several recordings", "why": "few words"}}]}}}}}}
All {len(L)} lines, in order.

## Lines
""" + "\n".join(out)); print(len(L), "lines", (O / "brief.md").stat().st_size, "bytes")


def check():
    s = (O / "script.json").read_text(); D = json.loads(s[s.index("{"):s.rindex("}") + 1]); bad, use, long = [], {}, []
    for l in lines():
        x = D["lines"].get(l[0])
        if not x or not x.get("sentences"): bad.append((l[0], "missing")); continue
        for q in x["sentences"]:
            for n, d, lo, hi in (("strength", 1., .6, 1.4), ("loud", 0., -4., 4.), ("pause", .2, 0., 1.5), ("sure", .7, 0., 1.)): v = q.get(n); q[n] = min(max(v, lo), hi) if isinstance(v, (int, float)) else d  # an LLM writes "normal" now and then
            use[q["melody"]] = use.get(q["melody"], 0) + 1
            if q.get("form") not in FORMS: bad.append((l[0], "no such form", q.get("form")))
            if q.get("sure", 1) < .7 and not q.get("other"): bad.append((l[0], "unsure without a second way", q["pl"]))
            if q["melody"] not in PACK: bad.append((l[0], "no such melody", q["melody"]))
            for m, name in ((q["main"], "main"), *([((q.get("other") or {}).get("main", ""), "other.main")] if q.get("other") else [])):
                w = words(q["pl"]); m = m.lower()
                if m not in w: bad.append((l[0], f"{name} is not a word of the sentence", m, q["pl"])); continue
                n = w[w.index(m) + 1:][:1]
                if m == "nie" and n and syl(n[0]) > 1: bad.append((l[0], f"{name} is 'nie' before a verb of two or more syllables: Polish stresses the verb there", q["pl"]))
                if m in WEAK and len(w) > 2: bad.append((l[0], f"{name} is a word Polish leaves unstressed", m, q["pl"]))
            if (q.get("other") or {}).get("melody", "plain") not in PACK: bad.append((l[0], "no such melody in other", q["other"]["melody"]))
        if x.get("who") and x["who"] not in WHO: x.pop("who")
        if x.get("emotion") not in EMO: bad.append((l[0], "no such emotion", x.get("emotion")))
        n = sum(syl(q["pl"]) for q in x["sentences"]); d = l[3] - l[2]; n / d > 7 and (long.append((l[0], f"{n} syl in {d:.1f} s")), bad.append((l[0], f"too long: {n} syllables in {d:.1f} s, make it shorter")))
    print("faults", bad, "\ntoo fast (>7 syl/s of the actor's time)", long, "\nmelodies", dict(sorted(use.items(), key=lambda t: -t[1]))); return D, bad


def ask(text, limit=900):
    llm = sys.argv[sys.argv.index("--llm") + 1].split() if "--llm" in sys.argv else ["claude", "-p", "--model", "sonnet", "--tools", "Read", "--allowedTools", "Read", "--strict-mcp-config", "--setting-sources", ""]
    r = subprocess.run(llm, input=text, capture_output=True, text=True, cwd=O, timeout=limit); print(r.stderr[-300:]); return r.stdout


NAMES = f"Melodies: {', '.join(PACK)}. Forms: {', '.join(FORMS)}. Emotions: {', '.join(EMO)}. main = one word exactly as in pl, lower case."


def merge(D, r):  # corrected lines into the script, the order of the film kept
    new = json.loads(r[r.index("{"):r.rindex("}") + 1]); new = new.get("lines", new); D["lines"] |= {k: v for k, v in new.items() if k in D["lines"] or k in {l[0] for l in lines()}}; D["lines"] = {l[0]: D["lines"][l[0]] for l in lines() if l[0] in D["lines"]}; (O / "script.json").write_text(json.dumps(D, ensure_ascii=False, indent=1)); return list(new)


def fix(D, bad, rounds=2):  # only the faulty lines go back
    for _ in range(rounds):
        if not bad: break
        ks = {b[0] for b in bad}; merge(D, ask("Correct these lines of a Polish dubbing script. Faults found by a program:\n" + "\n".join(map(str, bad)) + f"\n\n{NAMES}\nAnswer with ONLY a JSON object {{line number: corrected line in the same form}}.\n\n" + json.dumps({k: D["lines"].get(k) for k in ks}, ensure_ascii=False), 300)); D, bad = check()
    return D


def keep():
    import shutil
    if (O / "script.json").exists(): shutil.copy(O / "script.json", O / f"script-{len(list(O.glob('script-*.json')))}.json")


def write():
    keep(); (O / "script.json").write_text(ask((O / "brief.md").read_text() + f"\n\nThe frame sheets are in {O}/ .")); fix(*check())


def review():
    keep(); D, _ = check(); en = {l[0]: (l[4], WHO[l[1]].split(" (")[0], l[3] - l[2]) for l in lines()}
    r = ask("You are the Polish dialogue editor of a dubbing studio, a native speaker with a good ear. Below is a finished dubbing script of one scene. Read it aloud in your head from beginning to end, as a conversation. Change ONLY lines where a Pole would not speak like that in this situation, where the meaning or the joke of the original is lost, where the line does not answer the one before it, where the stressed word is wrong for a Polish speaker, or where the melody contradicts the emotion. Leave good lines alone. Keep the length close to the actor's time (at most 6 syllables per second). " + NAMES + f"\nScene: {D['scene']}\n\n" + "\n".join(f"{k} | {en[k][1]} {en[k][2]:.1f} s | {en[k][0]} | {v['emotion']} | " + json.dumps([{x: q.get(x) for x in ('pl', 'form', 'melody', 'main', 'sure', 'other')} for q in v["sentences"]], ensure_ascii=False) for k, v in D["lines"].items()) + '\n\nAnswer with ONLY a JSON object {"line number": {"emotion": .., "reason": "why changed", "sentences": [{"pl","form","melody","main","strength","tempo","loud","pause","cannot","sure","other","take","why"}]}} holding just the changed lines.')
    new = json.loads(r[r.index("{"):r.rindex("}") + 1])
    for k, v in new.items(): print(k, "|", " ".join(q["pl"] for q in D["lines"][k]["sentences"]), "->", " ".join(q["pl"] for q in v["sentences"]), [(q["melody"], q["main"]) for q in v["sentences"]], "|", v.get("reason"))
    merge(D, json.dumps({k: D["lines"][k] | v for k, v in new.items()}, ensure_ascii=False)); fix(*check())


if __name__ == "__main__": globals()[sys.argv[1]]()
