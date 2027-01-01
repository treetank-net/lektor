"""From the film to an annotated Polish script: translation and direction in ONE pass by an LLM which sees what the source shows.
Usage (from bench/): brief B -> learn/script/{brief.md, sheetN.jpg}: per line the English words with how the ACTOR said each one (learn/actor/lines.json), times, room for syllables, three film frames | write B [--llm CMD] -> script.json | review B [--llm CMD] = a second reader, a Polish dialogue editor, corrects single lines | check B
script.json: {"scene": .., "people": {..}, "lines": {KEY: {"seen": what the frames show, "to": whom, "sentences": [{"pl", "melody" (a name from melodies.PACK), "main" (word of pl), "strength" 0.6-1.4, "tempo", "loud" dB, "pause" s after, "cannot" what the tools cannot do, "why"}]}}}
The LLM is not shown our earlier Polish text or goals. A person can edit script.json; without an LLM direction.plain() gives the same kind of data from punctuation."""
import json, re, subprocess, sys
from pathlib import Path
from actor_read import lines
from melodies import PACK
from project import conf
B = Path(sys.argv[2]).expanduser(); O = B / "learn/script"; C = conf(B); T0 = C["t0"]; WHO = {k: f"{k}: {v}" if v.startswith(("man,", "woman", "usual voice")) else v for k, v in C["people"].items()}; FORMS = dict(statement="", wh_question="asks with who/what/which/how", yesno_question="", rhetorical="a question which wants no answer", doubt="wonders aloud", echo="repeats what was heard, asks to confirm", order="", call="a name or a shout", exclamation="", unfinished="goes on or is broken off")
WEAK = "się cię mi ci go mu jest są i a w z na do że to".split()
EMO = "neutral amused ironic irritated angry sad tired tender scared alarmed curious bored excited solemn".split(); VOICE = "whisper half_whisper soft normal raised shout".split(); syl = lambda t: len(re.findall(r"[aeiouyąęó]", re.sub(r"i(?=[aeouyąęó])", "", t.lower()))); words = lambda t: re.sub(r"[^\w ]", " ", t.lower()).split()


def sheets(): return ", ".join(sorted(p.name for p in [*O.glob("film*.jpg"), *O.glob("sound*.png")]))


def everything(L):  # nothing is held back because WE think it is of no use (the owner, 2026-12-30 13:16) -> text for the brief; pictures beside it
    """film every .5 s (filmN.jpg), the sound of every line as a picture (soundN.png: spectrogram, the voice's height, loudness of voice and of background), the curves as numbers, who else could be speaking, what a program heard, the raw emotion numbers, subtitles of the whole film"""
    import numpy as np, voice_tools, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from actor_read import V
    lo, hi = max(L[0][2] - T0 - 2, 0), L[-1][3] - T0 + 2; film = str(B / C["film"]); subprocess.run(["nice", "-n", "19", "ffmpeg", "-y", "-v", "error", "-threads", "2", "-ss", f"{lo:.2f}", "-to", f"{hi:.2f}", "-i", film, "-vf", f"fps=2,scale=240:-1,drawtext=text='%{{pts\\:flt\\:{lo:.2f}}}':x=4:y=4:fontsize=18:fontcolor=yellow:box=1:boxcolor=black,tile=6x6", "-q:v", "4", str(O / "film%02d.jpg")], check=True)
    rd = lambda p: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(float); v, g = rd(V), rd(V.with_name("no_vocals.wav")); D = json.load(open(B / "learn/read/doubts.json")) if (B / "learn/read/doubts.json").exists() else {}; W = json.load(open(B / "learn/actor/words.json")); f = B / "learn/actor/emotion.json"; E = json.load(open(f)) if f.exists() else {}; f = B / "learn/actor/style.json"; Y = json.load(open(f)) if f.exists() else {}; out = {}
    rms = lambda x, a, b, s: [round(float(10 * np.log10(np.mean(x[int(t * 16000):int((t + s) * 16000)] ** 2) + 1e-9))) for t in np.arange(a, b, s)]
    for j in range(0, len(L), 6):
        fig, ax = plt.subplots(3, 2, figsize=(15, 10))
        for l, p in zip(L[j:j + 6], ax.flat):
            a, b = max(l[2] - .2, 0), l[3] + .3; x = v[int(a * 16000):int(b * 16000)]; h = voice_tools.Sound(x, 16000.).to_pitch_ac(time_step=.01, pitch_floor=65., pitch_ceiling=500.); y = h.selected_array["frequency"]; t = h.xs() + a; p.specgram(x + 1e-6 * np.random.default_rng(0).standard_normal(len(x)), 512, 16000, noverlap=384, cmap="Greys", xextent=(a, b), vmin=-120); p.set_ylim(0, 4000); q = p.twinx(); q.plot(t, np.where(y > 0, y, np.nan), "r.", ms=4); q.set_ylim(50, 500); q.set_yscale("log"); p.set_title(f"line {l[0]} {l[1]}: {l[4][:70]}", fontsize=10)
            for w in W[l[0]]: p.text(w[1], 3700, w[0], fontsize=8, color="blue", rotation=30)
            m = np.median(y[y > 0]) if (y > 0).any() else 1; c = " ".join("." if not (z := y[(t >= s) & (t < s + .1)])[z > 0].size else f"{12 * np.log2(np.median(z[z > 0]) / m):+.0f}" for s in np.arange(l[2], l[3], .1)); d = D.get(l[0], {})
            out[l[0]] = f"height every .1 s, st, middle {m:.0f} Hz: {c}\nvoice dB every .2 s: {rms(v, l[2], l[3], .2)}\nbackground dB every .2 s: {rms(g, l[2], l[3], .2)}" + (f"\nraw emotion model, 0-1: arousal, dominance, valence {E[l[0]]}" if l[0] in E else "") + ("\nway of speaking, by phrases (0 = this speaker's usual, +1 = one spread more): " + " / ".join(f"\"{p['words']}\" {p['z']}" + (f" = {p['says']}" if p["says"] else "") for p in Y[l[0]]["parts"]) + "".join(f"\nCHANGES before \"{t['before']}\": {t['change']}" for t in Y[l[0]]["turns"]) if l[0] in Y else "") + (f"\nlikeness of the voice to every speaker: {d['voices']}\na program heard: {d['heard']}" if d else "")
        fig.tight_layout(); fig.savefig(O / f"sound{j // 6:02d}.png", dpi=75); plt.close(fig)
    a = C.get("all_subs"); whole = ""
    if a:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "proto")); from lektor import parse_subs
        at = C.get("at", 0.); whole = f"\n\n## Subtitles of the WHOLE film (time - {at:.0f} s = time in this passage)\n" + "\n".join(f"{q['start']:.0f} {q['text']}" for q in parse_subs(a))
    return out, whole


def brief():
    O.mkdir(parents=True, exist_ok=True); (O / "f").mkdir(exist_ok=True); L = lines(); A = json.load(open(B / "learn/actor/lines.json")); film = B / C["film"]; out = []; more, whole = everything(L)
    for j in range(0, len(L), 14):
        P, tile = [], []
        for r, l in enumerate(L[j:j + 14]):
            for c, t in enumerate((l[2] + .1, (l[2] + l[3]) / 2, l[3] - .1)):
                f = O / f"f/{int(l[0]):04d}-{c}.jpg"; P.append(["ffmpeg", "-y", "-v", "error", "-ss", f"{t - T0:.2f}", "-i", str(film), "-frames:v", "1", "-vf", f"scale=256:-1,drawtext=text='line {l[0]}':x=5:y=5:fontsize=20:fontcolor=yellow:box=1:boxcolor=black", str(f)]); tile.append((f, c + 3 * (r % 2), r // 2))
        for i in range(0, len(P), 3): assert all(p.wait() == 0 for p in [subprocess.Popen(["nice", "-n", "19", *c]) for c in P[i:i + 3]])
        a = [x for f, *_ in tile for x in ("-i", str(f))]; subprocess.run(["ffmpeg", "-y", "-v", "error", *a, "-filter_complex", f"xstack=inputs={len(tile)}:layout={'|'.join(f'{c * 256}_{r * 192}' for _, c, r in tile)}:fill=black", "-q:v", "4", str(O / f"sheet{j // 14}.jpg")], check=True)
    for j, l in enumerate(L):
        a = A[l[0]]; room = (L[j + 1][2] if j + 1 < len(L) else l[3] + 1) - l[2]; w = [f"{q['w']}{'' if q['sure'] >= .6 else ' [heard badly]'}({'?' if q['hi'] is None else '%+.0f' % q['hi']},{q['db']:.0f},x{q['long']:.1f})" + (f" <pause {q['pause']}s>" if (q["pause"] or 0) > .18 else "") for q in a["words"]]
        out.append(f"### {l[0]} | {WHO[l[1]]} | speaks {l[3] - l[2]:.1f} s from {l[2] - T0:.1f} s, next line starts {room:.1f} s after its start | Polish: about {round((l[3] - l[2]) * 5)} syllables, never over {round(min(room, l[3] - l[2] + .6) * 6)}\n{l[4]}\n" + (f"detected mood: {a['feel']['mood']} (certainty {a['feel']['sure']}; arousal {a['feel']['arousal']:+.1f}, dominance {a['feel']['dominance']:+.1f}, valence {a['feel']['valence']:+.1f}, loudness {a['feel']['loudness']:+.1f}, tempo {a['feel']['tempo']:+.1f})\n" if "feel" in a else "") + "actor: " + (f"voice {a.get('level'):+.0f} st against own usual, range {a.get('range'):.0f} st; " + " ".join(w) if a.get("level") is not None else "not measured") + "\n" + more[l[0]])
    pack = "\n".join(f"- {n}: {p['when']}" for n, p in PACK.items())
    (O / "brief.md").write_text(f"""You are the translator AND the dubbing director of a film scene. Write the Polish dubbing script, with a note for every sentence on how it is to be said. A speech program will carry the notes out.

Scene: {C["title"]}. {C["about"]} First open the frames: {', '.join(f'sheet{i}.jpg' for i in range((len(L) + 13) // 14))} (three frames per line: beginning, middle, end; the number is the line's). See who is speaking, to whom, how close, what they do. Who speaks was found by a program from the voices (S0, S1 ... = one voice each): when the frames, the names or the sense of the talk show it is wrong for a line, give the right one in "who". If a line is said off screen, say so.
Then open {", ".join(sorted(p.name for p in O.glob("film*.jpg")))}: the whole passage every half second with its time, so that you see gestures, reactions and who listens; and {", ".join(sorted(p.name for p in O.glob("sound*.png")))}: the sound of every line (grey = spectrogram, red = height of the voice, blue = words). You have everything the programs know, their doubts included. You decide what matters.

"actor" = measured on the original voice, for every word: (height in semitones against the middle of the line, loudness in dB against the loudest word, length against the line's tempo). Numbers can be wrong where music plays (a lone +10 or more is suspect). Use them to find WHICH word the actor stresses and how strongly, the ending, the pauses, the mood. Do not copy the English melody: Polish stresses other syllables and has its own endings. Move the stress onto the Polish word with the same meaning, unless Polish wants another one.

"detected mood" = a program's guess from the voice, each number against the same speaker's other lines (0 = usual, +1 = one spread more). Valence below 0 = unpleasant. It is a hint: low certainty means little, and it does not hear irony, teasing or a joke at all. Correct it from the picture and the meaning. The English text and the word list can also be wrong ("heard badly"): correct them the same way and say so in "heard".

"way of speaking" = voiced (low = whisper), hnr (low = breathy or hoarse), tilt (high = effort, low = soft), jitter (high = rough), loud, height, breath (high = air in the voice, said on the breath out; the best single sign of it), each phrase against the same speaker's other phrases. Weak where music plays. A person can change inside one speech: drops to a half-whisper, hardens when he suspects a betrayal, runs out of breath. When the actor or the sense changes, begin a NEW entry in "sentences" at that word (a part of a sentence is allowed, with a comma or ... at its end) and give it its own emotion, voice and tempo.

Melodies you can order, by name (nothing else exists):
{pack}

Rules: natural spoken Polish of today, short, as a person would say it, meaning and jokes kept, the whole scene consistent; each line answers the one before it. Spell foreign names so that a Polish speech program says them right (Johnny = Dżoni, Cooper = Kuper), and inflect them. A rhetorical, doubtful or echoed question is not an ordinary question: choose its melody by what the speaker wants. You are the last person to decide: nobody corrects the script after you, a program only makes several recordings and picks the one nearest to your notes. So check each decision against the picture, the actor and the lines around it. "sure" is honest: below 0.7 give "other", the second best way, and both will be recorded. "main" is ONE word. Do not give every line a strong emotion; plain lines are plain. If something is needed that neither the melodies nor "voice", "breath", "rough" can give (laughter, crying, another accent), write it in "cannot". "say" = one plain English sentence for a speech generator which takes instructions, as you would tell an actor: mood, volume, breath, roughness, pace, what changes and on which word.

Answer with ONLY a JSON object:
{{"scene": "2-3 sentences: the situation and how the mood changes", "people": {{{", ".join(f'"{k}": "who this is"' for k in WHO)}}}, "lines": {{"<line number>": {{"seen": "what the frames show, short", "to": "to whom", "who": "only if the given speaker is wrong: the right one, {"|".join(WHO)}", "heard": "corrected English, or empty", "emotion": "of the whole line, one of: {" ".join(EMO)}", "detected": "agree|corrected|no basis", "sentences": [{{"pl": "one Polish sentence with punctuation", "form": "one of: {" ".join(FORMS)}", "melody": "name", "main": "the stressed word exactly as in pl, lower case", "strength": 0.6-1.4, "emotion": "of this sentence, same list", "voice": "{"|".join(VOICE)}", "breath": 0-3 (0 = usual, 3 = panting), "rough": 0-3 (0 = clean, 3 = hoarse), "say": "instruction to the actor", "tempo": "slow|normal|fast", "loud": -4..4, "pause": seconds of pause after it, "cannot": "", "sure": 0-1, "other": {{"melody": "name", "main": "word"}} or null, "take": "what to listen for when choosing among several recordings", "why": "few words"}}]}}}}}}
All {len(L)} lines, in order.

## Lines
""" + "\n".join(out) + whole); print(len(L), "lines", (O / "brief.md").stat().st_size, "bytes")


def check():
    s = (O / "script.json").read_text(); D = json.loads(s[s.index("{"):s.rindex("}") + 1]); bad, use, long = [], {}, []
    for l in lines():
        x = D["lines"].get(l[0])
        if not x or not x.get("sentences"): bad.append((l[0], "missing")); continue
        for q in x["sentences"]:
            for n, d, lo, hi in (("strength", 1., .6, 1.4), ("loud", 0., -4., 4.), ("pause", .2, 0., 1.5), ("sure", .7, 0., 1.), ("breath", 0., 0., 3.), ("rough", 0., 0., 3.)): v = q.get(n); q[n] = min(max(v, lo), hi) if isinstance(v, (int, float)) else d  # an LLM writes "normal" now and then
            q["emotion"] = q.get("emotion") if q.get("emotion") in EMO else x.get("emotion"); q["voice"] = q.get("voice") if q.get("voice") in VOICE else "normal"; q["tempo"] = q.get("tempo") if q.get("tempo") in ("slow", "normal", "fast") else "normal"; q["say"] = q.get("say") or ""; q["melody"] = q.get("melody") or "plain"; q["main"] = q.get("main") or ""; use[q["melody"]] = use.get(q["melody"], 0) + 1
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
    (O / "script.json").write_text(json.dumps(D, ensure_ascii=False, indent=1))  # with what was missing filled in: the other tools read the file
    print("faults", bad, "\ntoo fast (>7 syl/s of the actor's time)", long, "\nmelodies", dict(sorted(use.items(), key=lambda t: -t[1]))); return D, bad


def ask(text, limit=1800):
    llm = sys.argv[sys.argv.index("--llm") + 1].split() if "--llm" in sys.argv else ["claude", "-p", "--model", "sonnet", "--tools", "Read", "--allowedTools", "Read", "--strict-mcp-config", "--setting-sources", ""]
    r = subprocess.run(llm, input=text, capture_output=True, text=True, cwd=O, timeout=limit); print(r.stderr[-300:]); return r.stdout


NAMES = f"Melodies: {', '.join(PACK)}. Forms: {', '.join(FORMS)}. Emotions: {', '.join(EMO)}. voice: {', '.join(VOICE)}. breath, rough: 0-3. main = one word exactly as in pl, lower case."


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
    r = ask("You are the Polish dialogue editor of a dubbing studio, a native speaker with a good ear. Below is a finished dubbing script of one scene. Read it aloud in your head from beginning to end, as a conversation. Change ONLY lines where a Pole would not speak like that in this situation, where the meaning or the joke of the original is lost, where the line does not answer the one before it, where the stressed word is wrong for a Polish speaker, or where the melody contradicts the emotion. Leave good lines alone. Keep the length close to the actor's time (at most 6 syllables per second). " + NAMES + f"\nScene: {D['scene']}\n\n" + "\n".join(f"{k} | {en[k][1]} {en[k][2]:.1f} s | {en[k][0]} | {v['emotion']} | " + json.dumps([{x: q.get(x) for x in ('pl', 'form', 'emotion', 'voice', 'breath', 'rough', 'tempo', 'say', 'melody', 'main', 'sure', 'other')} for q in v["sentences"]], ensure_ascii=False) for k, v in D["lines"].items()) + '\n\nAnswer with ONLY a JSON object {"line number": {"emotion": .., "reason": "why changed", "sentences": [{"pl","form","emotion","voice","breath","rough","say","melody","main","strength","tempo","loud","pause","cannot","sure","other","take","why"}]}} holding just the changed lines.')
    new = json.loads(r[r.index("{"):r.rindex("}") + 1])
    for k, v in new.items(): print(k, "|", " ".join(q["pl"] for q in D["lines"][k]["sentences"]), "->", " ".join(q["pl"] for q in v["sentences"]), [(q["melody"], q["main"]) for q in v["sentences"]], "|", v.get("reason"))
    for k, v in new.items():  # what the editor left out stays as it was, sentence by sentence
        o = D["lines"][k]["sentences"]; v["sentences"] = [(next((p for p in o if p["pl"] == q["pl"]), None) or (o[i] if len(o) == len(v["sentences"]) else {})) | {a: b for a, b in q.items() if b is not None or a == "other"} for i, q in enumerate(v["sentences"])]
    merge(D, json.dumps({k: D["lines"][k] | v for k, v in new.items()}, ensure_ascii=False)); fix(*check())


def listen():  # BEFORE anything else: the LLM may rewrite the transcript itself: who speaks, where lines begin and end, what is said, lines nobody noticed
    O.mkdir(parents=True, exist_ok=True); L = lines(); more, whole = everything(L); W = json.load(open(B / "learn/read/words.json"))
    r = ask(f"""You prepare a film passage for dubbing: {C['title']}. {C['about']}
A program made the list of lines below from {'subtitles laid over recognized speech' if (B / 'subs.srt').exists() else 'recognized speech alone (no subtitles exist)'} and guessed the speakers from their voices. It makes mistakes: speakers mixed up, two people in one line, one person split into two voices, words misheard, speech missed or invented. Correct it. Open every picture in this folder first ({sheets()}): the film every half second (time in the picture) and the sound of every line (grey spectrogram, red = height of the voice, blue = recognized words).
Voices: {json.dumps(C['people'], ensure_ascii=False)}. You may join two voices, or make a new one (S{len(WHO)}, ...).
Cut lines so that one line = one person's thought, at most 8 s; the times must follow the recognized words.

## Lines
""" + "\n".join(f"{l[0]} | {l[1]} | {l[2]:.2f}-{l[3]:.2f} | {l[4]}\n{more[l[0]]}" for l in L) + "\n\n## All recognized words (word, from, to, certainty)\n" + " ".join(f"{w[0]}[{w[1]:.2f}-{w[2]:.2f},{w[3]:.2f}]" for w in W) + whole + '\n\nAnswer with ONLY a JSON object: {"people": {"S0": "name, sex, age, role; how he or she speaks", ...}, "changed": "what you corrected and how sure you are", "lines": [["S0", from, to, "what is said"], ...]} with ALL lines in order of time, also the unchanged ones.')
    X = json.loads(r[r.index("{"):r.rindex("}") + 1]); N = sorted([[str(w), round(float(a), 2), round(float(b), 2), str(t)] for w, a, b, t in X["lines"] if float(b) - float(a) > .1 and t.strip()], key=lambda l: l[1])
    for p, q in zip(N, N[1:]):
        if q[1] < p[2]: p[2] = round(max(q[1], p[1] + .15), 2)
    if len(N) < len(L) / 2: sys.exit(f"the LLM gave back only {len(N)} of {len(L)} lines, not used")
    import shutil; shutil.copy(B / "lines.json", B / "learn/read/lines-program.json"); json.dump([[str(i), *l, ""] for i, l in enumerate(N)], open(B / "lines.json", "w"), ensure_ascii=False, indent=0); P = json.load(open(B / "project.json")); P["people"] = {k: X["people"].get(k, k) for k in sorted({l[0] for l in N})}; json.dump(P, open(B / "project.json", "w"), ensure_ascii=False, indent=1); print("changed:", X.get("changed"))


def mix():  # after the first mix: the LLM is the sound engineer
    D, _ = check(); R = json.load(open(B / "learn/fit/report.json")); f = B / "voice.json"; now = json.load(open(f)) if f.exists() else {}; Z = json.load(open(B / "dossier.json"))["lines"] if (B / "dossier.json").exists() else {}
    r = ask(f"""You mix the Polish dubbing of a film passage: {C['title']}. A program has placed every line at the moment the actor starts, given it the sound of the original recording (spectrum, room, roughness, loudness) and rebuilt the background. Look at the film and at the sound of the original lines ({sheets()}; sheet*.jpg = three frames a line) and at its measurements, and correct what does not suit the scene: somebody far away or behind a door, a radio, a whisper, a shout, a line that should wait for a gesture or start sooner, two people talking over each other, music covering words.
Per line you may give: gain (dB), shift (s, later > 0), strength (0-2, how much of the original's sound; 0 = clean), noise (dB against the voice, e.g. -20), room ([decay s, direct against room dB]: [0.5, 6] = far, the most allowed), low and high (Hz, e.g. 300 and 3400 = telephone), dirt (0-2.5, squeezing and roughness: 1 = gentle, the default; more for a radio or a bad line), "*" = all lines, with back (dB of the background) and hiss (film noise under speech, default -3 dB). Given now: {json.dumps(now)}
Every automatic step can be refused for a line: clean false = without the cleaning which makes the voice anew with more highs, pauses false = pauses as recorded, strength 0 = nothing taken from the film. The report lines say what was found and what the program did about it; "left" = found, not corrected.

""" + "\n".join(f"{l[0]} {l[1]} actor {l[2]:.2f}-{l[3]:.2f} | {l[4]} | {' '.join(q['pl'] for q in D['lines'][l[0]]['sentences'])} | {D['lines'][l[0]].get('seen', '')} | {json.dumps({k: v for k, v in R['lines'].get(l[0], {}).items() if k != 'eq'}, ensure_ascii=False)}" + ''.join(f"\n   {e['state']}: {e['found']} -> {e['did']}" for e in Z.get(l[0], {}).get('report', []) if e['state'] != 'cannot') for l in lines()) + '\n\nAnswer with ONLY a JSON object {"line number or *": {"gain": .., "why": ".."}, ...}, only what you change.')
    X = json.loads(r[r.index("{"):r.rindex("}") + 1])
    for k, q in X.items(): now.setdefault(k, {}).update(q); print(k, q)
    f.write_text(json.dumps(now, ensure_ascii=False, indent=1))


def second():  # the director hears about the recordings: ALL lines, ALL takes and versions, ALL marks; answers with decisions, learn/script/decisions.json (carried out by `lektor`)
    D, _ = check(); R = B / "learn/run"; A = json.load(open(R / "all.json")); Y, Z = [json.load(open(f)) if f.exists() else {} for f in (B / "learn/actor/style.json", R / "style.json")]; N = json.load(open(R / "choice.json")); G = json.load(open(B / "learn/script/groups.json")); L = {l[0]: l for l in lines()}; out = []; K = {t: r for f in R.glob("clips-*.json") for t, r in json.load(open(f)).items()}
    for k, ks in G.items():
        out.append(f"### recording {k} = lines {', '.join(ks)}")
        for j in ks: out.append(f"line {j} {L[j][1]} {L[j][3] - L[j][2]:.1f} s | {L[j][4]} | {json.dumps(D['lines'][j], ensure_ascii=False)}" + (f"\nthe actor's way of speaking: {[(p['words'], p['z'], p['says']) for p in Y[j]['parts']]}" if j in Y else ""))
        c = N.get(k); out.append(f"the program chose: {c['take']}:{c['who']}:{c['g']} score {c['score']}" if c else "NO usable recording")
        for v in A.get(k, []): out.append(f"- {v['take']}:{v['who']}:{v['g']} {v['seconds']} s, heard ({v['said']}): {v['heard']} | does as told {v['fit']} {json.dumps(v['marks'], ensure_ascii=False)} | clean {v['clean']} {json.dumps(v['cleans'])} | speaks like the actor {v.get('style')} | tempo mark, our seconds, the actor's seconds {v.get('tempo')} | moved {v['change']} st | melody {' / '.join(v['melody'])}" + (f" | way of speaking {Z[v['take']]['z']} {Z[v['take']]['says']}" if v['take'] in Z else ""))
        for t in dict.fromkeys(v["take"] for v in A.get(k, [])):
            if t in K and "clip" in K[t]: c, a = K[t]["clip"], K[t]["actor"]; out.append(f"  what take {t} sounds like before correction: the words take {c['spoken']} s (actor {a['spoken']} s), {c['tempo']} syllables/s; stands out: {', '.join(c['stress'])} (you wanted: {', '.join(K[t]['wanted_stress'])}); moves over {c['range']} st, ends {c['end']:+} st; silences inside {c['pauses']} (actor {a['pauses']}); " + ("SUSPECT: " + " | ".join(K[t]["wrong"]) if K[t]["wrong"] else "nothing suspect"))
    r = ask(f"""You are the director of a Polish dubbing. You wrote the script; a program recorded several takes of every recording and corrected their melody. Now decide on the final version. You see everything the program knows. Its marks (0-1, higher = better) were set by hand and are often wrong: they are hints. Weigh them against the scene.
A take is named TAKE:WAY:STRENGTH. WAY llm = your first way, other = your second way; STRENGTH 0 = the recording untouched, .6 and 1 = melody corrected, 2 and 3 = corrected harder. melody = per syllable (start>top>end in semitones against the middle of the sentence, ? = no voice there). heard = what a speech recognizer understood (it misspells names). way of speaking = voiced (low = whisper), hnr (low = breathy), tilt (high = effort), jitter (high = rough), breath (high = air in the voice), loud, height: 0 = usual for this speaker, for the actor against his other phrases, for a take against the other takes; the tempo matters: a slow, drawn-out line said twice as fast is wrong however good its melody; prefer the take which departs from the usual the way the script and the actor do.
In this folder: sheet*.jpg (three frames a line), film*.jpg (every half second), sound*.png (sound of the ACTOR's lines), brief.md (all you had when writing).
For every recording choose one: keep the program's choice (leave it out of the answer), "pick" another take, or "set" fields of a line (pl, melody, main, strength, tempo, form, who) when no take can serve: a new pl or tempo is recorded again, a new melody or main is only corrected again. The Polish must not be longer than the actor's time.
{NAMES}

""" + "\n".join(out) + '\n\nAnswer with ONLY a JSON object {"recordings": {"<number>": {"pick": "TAKE:WAY:STRENGTH", "why": ".."} or {"set": {"<line>.<sentence from 1>": {"melody": "..", "main": ".."}}, "why": ".."}}, "overall": "what is weak in this scene"}')
    json.dump(json.loads(r[r.index("{"):r.rindex("}") + 1]), open(O / "decisions.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__": globals()[sys.argv[1]]()
