"""The screenwriter's script.json carried over to the rest of the tools, no hand in between. SCRIPT=path of script.json switches direction.py, scene_full.T and night_scene.py to it; NIGHT=name the folders out/NAME_{in,out,scene}.
Usage (venv/od, from bench/): SCRIPT=.. NIGHT=script script_goals.py manifest BENCH [ROUNDS] -> out/NAME_in/manifest.json for xvoice_run.py | show BENCH
Lines of one speaker with a gap up to .75 s are spoken in one breath (one recording, up to 11 s). Length = the actor's time, but no faster than 6.2 syllables per second; one or two words get at least 1.7 s (at 1.2 s the generator gave silence). Unsure lines (a second way in the script) get one take more in every round.
Melodies the owner has already heard as rules (statement, command, call, both plain questions) keep the rules of direct.py; the other names of the pack go through melodies.shape."""
import json, os, re, shutil, sys
from pathlib import Path
from melodies import PACK
OWN = dict(plain="say", order="order", ask_plain="wh", ask_yesno="ask", call="call"); SAY = {"Pittsburgha": "Pitsburga", "Pittsburgh": "Pitsburg"}  # spelled as it is to be spoken
norm = lambda t: re.sub(r"\s+", " ", re.sub("[„”\"«»]", "", " ".join(SAY.get(w.strip(".,!?…"), w.strip(".,!?…")) + w[len(w.rstrip(".,!?…")):] for w in re.sub("[„”\"«»]", "", t).split())).replace("…", "...")).strip(); syl = lambda t: len(re.findall(r"[aeiouyąęó]", re.sub(r"i(?=[aeouyąęó])", "", t.lower())))
words = lambda t: re.sub(r"[^\w ]", " ", t.lower()).split()


def goal(q, form, other=False):
    m, w = ((q["other"]["melody"], q["other"]["main"]) if other else (q["melody"], q["main"])); w = words(norm(w))[0]; p, c = PACK[m], min(max(q["strength"], .6), 1.4); kind = OWN.get(m, "ask" if form in ("yesno_question", "echo") and m == "disbelief" else "say")
    d = dict(kind=kind, main=w, lift=round(4.5 * c, 1), long=1 + (p.get("long", 1.2) - 1) * c, loud=min(p.get("loud", 0) * c, 4), shift=p.get("shift", 0), no=q.get("cannot", ""), how=f"{p['pl']}. {q.get('why', '')}", strength=c)
    if kind == "order": d["verbs"] = [w]
    return d if m in OWN else d | dict(melody=m)


def load(T, path=None):  # -> texts per line, groups {first key: [keys]}, text per group, goals per group, second way per group, pieces
    D = json.load(open(path or os.environ["SCRIPT"]))["lines"]; text, G, piece = {}, {}, {}
    for t in T: q = [norm(s["pl"]) for s in D[t[0]]["sentences"]]; text[t[0]] = " ".join(q); piece[text[t[0]]] = q
    last = None
    for t in T:
        if last and last[1] == t[1] and t[2] - last[3] <= .75 and t[3] - first[2] <= 11: G[int(first[0])].append(t[0])
        else: first = t; G[int(t[0])] = [t[0]]
        last = t
    full, goals, other = {}, {}, {}
    for k, ks in G.items():
        S = [(s, s["form"]) for j in ks for s in D[j]["sentences"]]; full[k] = " ".join(text[j] for j in ks); piece[full[k]] = [norm(s["pl"]) for s, _ in S]; goals[k] = [goal(*s) for s in S]
        if any(s.get("other") for s, _ in S): other[k] = [goal(s, f, bool(s.get("other"))) for s, f in S]
    return text, G, full, goals, other, piece


def use(T, D):  # T = scene_full.T, D = the module direction: both changed in place
    said = json.load(open(os.environ["SCRIPT"]))["lines"]; T[:] = [(t[0], said[t[0]].get("who") or t[1], *t[2:]) for t in T]  # the screenwriter may correct who speaks
    text, G, full, goals, other, piece = load(T); T[:] = [(*t[:5], text[t[0]]) for t in T]; D.LLM.clear(); D.LLM.update(goals); D.OTHER = other; D.GROUPS, D.FULL = G, full; plain = D.split; D.split = lambda t: piece.get(t) or plain(t)


if __name__ == "__main__":
    B = Path(sys.argv[2]).expanduser(); os.environ.pop("SCRIPT_OFF", None); import scene_full, direction; T = scene_full.T; row = {t[0]: t for t in T}; D = json.load(open(os.environ["SCRIPT"]))["lines"]; I = B / f"out/{os.environ['NIGHT']}_in"; items = []; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    old = {i["ref"]: i for i in json.load(open(B / "out/night_in/manifest.json"))["items"]}
    for r in range(rounds):
        for k, ks in direction.GROUPS.items():
            t = direction.FULL[k]; a, b = row[ks[0]], row[ks[-1]]; n = len(words(t)); slow = sum({"slow": 1.1, "fast": .92}.get(s["tempo"], 1) for j in ks for s in D[j]["sentences"]) / sum(len(D[j]["sentences"]) for j in ks); dur = max((b[3] - a[2]) * slow, syl(t) / 6.2) + .4; dur = max(dur, 1.7 if n < 3 else 1.3); ref = old[f"ref/{a[1]}.wav"]
            for v in range(2 if k in direction.OTHER else 1): items.append(dict(ref=ref["ref"], ref_text=ref["ref_text"], ref_lang=ref["ref_lang"], text=t, dur=round(dur * (1, 1.08, .95, 1.12)[(r + v) % 4] if n > 2 else dur + .15 * r, 2), seed=2000 + 10 * r + v, out=f"{k:04d}-{2 * r + v}.wav"))
    own = {int(i["out"][:4]): i for i in (json.load(open(B / "learn/full/vc-in/manifest.json"))["items"] if (B / "learn/full/vc-in/manifest.json").exists() else []) if i["seed"] == 0}; full = {}  # played lines (scare, tease): extra takes whose sample ends with the ACTOR'S OWN line, so the model copies his acting (rule 2 and 5 of notes/recipe.md; the price: the voice may drift, therefore only here)
    for r in range(rounds):
        full[r] = [i for i in items if (int(i["out"][5:-4])) // 2 == r]
        for k, ks in direction.GROUPS.items():
            if any(d.get("melody") in ("scare", "tease") for d in direction.LLM[k]) and k in own: b = next(i for i in full[r] if i["out"].startswith(f"{k:04d}-")); full[r].append(dict(b, ref=f"ref/own-{k}.wav", ref_text=own[k]["ref_text"], seed=3000 + r, out=f"{k:04d}-{20 + r}.wav")); old[f"ref/own-{k}.wav"] = own[k]
    items = [i for r in range(rounds) for i in full[r]]
    if sys.argv[1] == "manifest": (I / "ref").mkdir(parents=True, exist_ok=True); [shutil.copy(B / ("learn/full/vc-in" if "own-" in x else "out/night_in") / v["ref"], I / x) for x, v in old.items()]; (I / "manifest.json").write_text(json.dumps(dict(items=items), ensure_ascii=False)); print(len(items), "takes,", round(sum(i["dur"] for i in items)), "s of speech")
    for i in items[:sum(2 if k in direction.OTHER else 1 for k in direction.GROUPS)]:
        if i["out"][5] == "0": k = int(i["out"][:4]); a, b = row[direction.GROUPS[k][0]], row[direction.GROUPS[k][-1]]; print(i["out"][:4], a[1], "actor %.1f" % (b[3] - a[2]), "->", i["dur"], direction.split(i["text"]), [(d.get("melody", d["kind"]), d["main"]) for d in direction.LLM[k]])
