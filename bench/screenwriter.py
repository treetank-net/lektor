"""From the film to an annotated Polish script: translation and direction in ONE pass by an LLM which sees what the source shows.
Usage (from bench/): brief B -> learn/script/{brief.md, sheetN.jpg}: per line the English words with how the ACTOR said each one (learn/actor/lines.json), times, room for syllables, three film frames | write B [--llm CMD] -> script.json | check B
script.json: {"scene": .., "people": {..}, "lines": {KEY: {"seen": what the frames show, "to": whom, "sentences": [{"pl", "melody" (a name from melodies.PACK), "main" (word of pl), "strength" 0.6-1.4, "tempo", "loud" dB, "pause" s after, "cannot" what the tools cannot do, "why"}]}}}
The LLM is not shown our earlier Polish text or goals. A person can edit script.json; without an LLM direction.plain() gives the same kind of data from punctuation."""
import json, re, subprocess, sys
from pathlib import Path
from actor_read import lines
from melodies import PACK
B = Path(sys.argv[2]).expanduser(); O = B / "learn/script"; T0 = 12.; WHO = dict(S0="Barbra (woman, about 20)", S1="Johnny (man, about 25, her brother)", R="a radio announcer"); syl = lambda t: len(re.findall(r"[aeiouyąęó]", re.sub(r"i(?=[aeouyąęó])", "", t.lower()))); words = lambda t: re.sub(r"[^\w ]", " ", t.lower()).split()


def brief(frames=True):
    O.mkdir(parents=True, exist_ok=True); (O / "f").mkdir(exist_ok=True); L = lines(); A = json.load(open(B / "learn/actor/lines.json")); film = B / "learn/hand/mix/acc/obraz.mp4"; out = []
    for j in range(0, len(L), 14):
        P, tile = [], []
        for r, l in enumerate(L[j:j + 14]):
            for c, t in enumerate((l[2] + .1, (l[2] + l[3]) / 2, l[3] - .1)):
                f = O / f"f/{int(l[0]):04d}-{c}.jpg"; P.append(["ffmpeg", "-y", "-v", "error", "-ss", f"{t - T0:.2f}", "-i", str(film), "-frames:v", "1", "-vf", f"scale=256:-1,drawtext=text='line {l[0]}':x=5:y=5:fontsize=20:fontcolor=yellow:box=1:boxcolor=black", str(f)]); tile.append((f, c + 3 * (r % 2), r // 2))
        for i in range(0, len(P), 3): assert all(p.wait() == 0 for p in [subprocess.Popen(["nice", "-n", "19", *c]) for c in P[i:i + 3]])
        a = [x for f, *_ in tile for x in ("-i", str(f))]; subprocess.run(["ffmpeg", "-y", "-v", "error", *a, "-filter_complex", f"xstack=inputs={len(tile)}:layout={'|'.join(f'{c * 256}_{r * 192}' for _, c, r in tile)}:fill=black", "-q:v", "4", str(O / f"sheet{j // 14}.jpg")], check=True)
    for j, l in enumerate(L):
        a = A[l[0]]; room = (L[j + 1][2] if j + 1 < len(L) else l[3] + 1) - l[2]; w = [f"{q['w']}({'?' if q['hi'] is None else '%+.0f' % q['hi']},{q['db']:.0f},x{q['long']:.1f})" + (f" <pause {q['pause']}s>" if (q["pause"] or 0) > .18 else "") for q in a["words"]]
        out.append(f"### {l[0]} | {WHO[l[1]]} | speaks {l[3] - l[2]:.1f} s from {l[2] - T0:.1f} s, next line starts {room:.1f} s after its start | Polish: about {round((l[3] - l[2]) * 5)} syllables, never over {round(min(room, l[3] - l[2] + .6) * 6)}\n{l[4]}\nactor: " + (f"voice {a.get('level'):+.0f} st against own usual, range {a.get('range'):.0f} st; " + " ".join(w) if a.get("level") is not None else "not measured"))
    pack = "\n".join(f"- {n}: {p['when']}" for n, p in PACK.items())
    (O / "brief.md").write_text(f"""You are the translator AND the dubbing director of a film scene. Write the Polish dubbing script, with a note for every sentence on how it is to be said. A speech program will carry the notes out.

Scene: "Night of the Living Dead" (1968), the opening: a brother and a sister drive to a cemetery and look for their father's grave. First open the frames: {', '.join(f'sheet{i}.jpg' for i in range((len(L) + 13) // 14))} (three frames per line: beginning, middle, end; the number is the line's). See who is speaking, to whom, how close, what they do. If a line is said off screen, say so.

"actor" = measured on the original voice, for every word: (height in semitones against the middle of the line, loudness in dB against the loudest word, length against the line's tempo). Numbers can be wrong where music plays (a lone +10 or more is suspect). Use them to find WHICH word the actor stresses and how strongly, the ending, the pauses, the mood. Do not copy the English melody: Polish stresses other syllables and has its own endings. Move the stress onto the Polish word with the same meaning, unless Polish wants another one.

Melodies you can order, by name (nothing else exists):
{pack}

Rules: natural spoken Polish of today, short, as a person would say it, meaning and jokes kept, the whole scene consistent; each line answers the one before it. Names for speech: Dżoni, Barbara (vocative Barbaro). A rhetorical, doubtful or echoed question is not an ordinary question: choose its melody by what the speaker wants. Do not give every line a strong emotion; plain lines are plain. If something is needed that the melodies cannot give (whisper, laughter, crying, a changed voice), write it in "cannot".

Answer with ONLY a JSON object:
{{"scene": "2-3 sentences: the situation and how the mood changes", "people": {{"Barbra": "..", "Johnny": ".."}}, "lines": {{"<line number>": {{"seen": "what the frames show, short", "to": "to whom", "sentences": [{{"pl": "one Polish sentence with punctuation", "melody": "name", "main": "the stressed word exactly as in pl, lower case", "strength": 0.6-1.4, "tempo": "slow|normal|fast", "loud": -4..4, "pause": seconds of pause after it, "cannot": "" , "why": "few words"}}]}}}}}}
All {len(L)} lines, in order.

## Lines
""" + "\n".join(out)); print(len(L), "lines", (O / "brief.md").stat().st_size, "bytes")


def check():
    s = (O / "script.json").read_text(); D = json.loads(s[s.index("{"):s.rindex("}") + 1]); bad, use, long = [], {}, []
    for l in lines():
        x = D["lines"].get(l[0])
        if not x or not x.get("sentences"): bad.append((l[0], "missing")); continue
        for q in x["sentences"]:
            use[q["melody"]] = use.get(q["melody"], 0) + 1
            if q["melody"] not in PACK: bad.append((l[0], "no such melody", q["melody"]))
            if q["main"].lower() not in words(q["pl"]): bad.append((l[0], "main word not in the sentence", q["main"], q["pl"]))
        n = sum(syl(q["pl"]) for q in x["sentences"]); d = l[3] - l[2]; n / d > 7 and long.append((l[0], f"{n} syl in {d:.1f} s"))
    print("faults", bad, "\ntoo fast (>7 syl/s of the actor's time)", long, "\nmelodies", dict(sorted(use.items(), key=lambda t: -t[1]))); return D, bad


def write():
    llm = sys.argv[sys.argv.index("--llm") + 1].split() if "--llm" in sys.argv else ["claude", "-p", "--model", "sonnet", "--tools", "Read", "--allowedTools", "Read", "--strict-mcp-config", "--setting-sources", ""]
    r = subprocess.run(llm, input=(O / "brief.md").read_text() + f"\n\nThe frame sheets are in {O}/ .", capture_output=True, text=True, cwd=O, timeout=900); print(r.stderr[-300:]); (O / "script.json").write_text(r.stdout); check()


if __name__ == "__main__": globals()[sys.argv[1]]()
