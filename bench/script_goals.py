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


def drawl(k, ks, row, D):  # why this recording needs the actor's own line in its sample ("" = it does not)
    S = [q for j in ks for q in D[j]["sentences"]]; pace = sum(syl(q["pl"]) for q in S) / max(row[ks[-1]][3] - row[ks[0]][2], .1)
    return "played" if any(q["melody"] in ("scare", "tease") for q in S) else f"slow, {pace:.1f} syllables a second" if pace < 3.3 and len(words(" ".join(q["pl"] for q in S))) > 2 else next((f"voice {q['voice']}" for q in S if q.get("voice") in ("whisper", "half_whisper", "shout")), "breath" if any((q.get("breath") or 0) >= 2 for q in S) else "rough" if any((q.get("rough") or 0) >= 2 for q in S) else "")


def own_line(B, I, ks, row, ref):  # the speaker's constant sample + a short silence + this very line of his, so that the generator goes on in its tempo and mood -> item fields
    import numpy as np, soundfile as sf; from math import gcd; from scipy.signal import resample_poly
    V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; sr = sf.info(V).samplerate; a, b = row[ks[0]][2], row[ks[-1]][3]; x, _ = sf.read(V, start=int(max(a - .05, 0) * sr), stop=int((b + .08) * sr)); x = x.mean(1) if x.ndim > 1 else x; c, r = sf.read(B / "out/night_in" / ref["ref"]); g = gcd(r, sr); x = resample_poly(x, r // g, sr // g); lv = lambda z: np.sqrt(np.mean(z ** 2)) + 1e-9; x = x * lv(c) / lv(x); y = np.concatenate([c, np.zeros(int(.12 * r)), x]) if len(c) / r + b - a <= 14 else x; f = I / f"ref/own-{int(ks[0])}.wav"; f.parent.mkdir(parents=True, exist_ok=True); sf.write(f, y * min(1, .95 / abs(y).max()), r); en = " ".join(row[j][4] for j in ks)
    return dict(ref=f"ref/{f.name}", ref_text=ref["ref_text"] + " " + en if y is not x else en, ref_lang=ref["ref_lang"], seed=0)


if __name__ == "__main__":
    B = Path(sys.argv[2]).expanduser(); os.environ.pop("SCRIPT_OFF", None); import scene_full, direction; T = scene_full.T; row = {t[0]: t for t in T}; D = json.load(open(os.environ["SCRIPT"])); RULES = D.get("rules"); D = D["lines"];  # rules: a script from subtitles, often shorter than what the actor says: not drawn out to his length
    I = B / f"out/{os.environ['NIGHT']}_in"; items = []; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4; AGAIN = json.load(open(B / "again.json")) if (B / "again.json").exists() else {}  # how many times a recording has been tried again: other draws each time
    old = {i["ref"]: i for i in json.load(open(B / "out/night_in/manifest.json"))["items"]}; u = B / "targets/used.json"; made = set()
    for w, ks in (json.load(open(u)) if u.exists() else {}).items(): (I / "ref").mkdir(parents=True, exist_ok=True); shutil.copy(B / f"targets/{w}.wav", I / f"ref/{w}-scene.wav"); made.add(f"ref/{w}-scene.wav"); old[f"ref/{w}-scene.wav"] = dict(ref=f"ref/{w}-scene.wav", ref_text=" ".join(row[k][4] for k in ks), ref_lang=old[f"ref/{w}.wav"]["ref_lang"])
    for r in range(rounds):
        for k, ks in direction.GROUPS.items():
            t = direction.FULL[k]; a, b = row[ks[0]], row[ks[-1]]; n = len(words(t)); slow = sum({"slow": 1.1, "fast": .92}.get(s["tempo"], 1) for j in ks for s in D[j]["sentences"]) / sum(len(D[j]["sentences"]) for j in ks); dur = max((b[3] - a[2]) * slow, syl(t) / 6.2) + .4; dur = min(dur, syl(t) / 4 + .6) if RULES else dur; dur = max(dur, 1.7 if n < 3 else 1.3); ref = old[f"ref/{a[1]}{'-scene' if r % 2 and f'ref/{a[1]}-scene.wav' in old else ''}.wav"]  # every other round from his most typical lines of this scene: the older samples are calmer and lower than he is here
            for v in range(2 if k in direction.OTHER else 1): items.append(dict(ref=ref["ref"], ref_text=ref["ref_text"], ref_lang=ref["ref_lang"], text=t, dur=round(dur * (1, 1.08, .95, 1.12)[(r + v) % 4] if n > 2 else dur + .15 * r, 2), seed=2000 + 10 * r + v + 100 * AGAIN.get(str(k), 0), out=f"{k:04d}-{2 * r + v}.wav"))
    own = {int(i["out"][:4]): i for i in (json.load(open(B / "learn/full/vc-in/manifest.json"))["items"] if (B / "learn/full/vc-in/manifest.json").exists() else []) if i["seed"] == 0}; full = {}  # played lines (scare, tease): extra takes whose sample ends with the ACTOR'S OWN line, so the model copies his acting (rule 2 and 5 of notes/recipe.md; the price: the voice may drift, therefore only here)
    for r in range(rounds):
        full[r] = [i for i in items if (int(i["out"][5:-4])) // 2 == r]
        for k, ks in direction.GROUPS.items():
            why = drawl(k, ks, row, D)
            if (why or r == 0) and k not in own and all(row[j][4] for j in ks): own[k] = own_line(B, I, ks, row, old[f"ref/{row[ks[0]][1]}.wav"]); made.add(f"ref/own-{k}.wav")
            if (why or r == 0) and k in own: r == 0 and print(k, "also with the actor's own line:", why or "one take, for a livelier melody"); b = next(i for i in full[r] if i["out"].startswith(f"{k:04d}-")); full[r].append(dict(b, ref=f"ref/own-{k}.wav", ref_text=own[k]["ref_text"], seed=3000 + r, out=f"{k:04d}-{20 + r}.wav")); old[f"ref/own-{k}.wav"] = own[k]
    items = [i for r in range(rounds) for i in full[r]]
    if os.environ.get("MATCH"):  # the voice-match setting (voice_match.py): every take from a sample which ends with the actor's own line, so the extra own-line takes and the old constant samples are not needed; where he has no line of his own the old sample stays
        import voice_match; M = voice_match.samples(B, direction.GROUPS, row, os.environ["MATCH"], I); [i.update({q: M[k][q] for q in ("ref", "ref_text", "ref_lang", "base_lang") if q in M[k]}, dur=round(i["dur"] - .1, 2), **voice_match.WORK[os.environ["MATCH"]]) for i in items if (k := int(i["out"][:4])) in M]; items = [i for i in items if int(i["out"][:4]) not in M or int(i["out"][5:-4]) < 20]; made |= {q["ref"] for q in M.values()}
    if sys.argv[1] == "manifest": (I / "ref").mkdir(parents=True, exist_ok=True); [shutil.copy(B / ("learn/full/vc-in" if "own-" in x else "out/night_in") / v["ref"], I / x) for x, v in old.items() if x not in made]; (I / "manifest.json").write_text(json.dumps(dict(items=items), ensure_ascii=False)); print(len(items), "takes,", round(sum(i["dur"] for i in items)), "s of speech")
    for i in items[:sum(2 if k in direction.OTHER else 1 for k in direction.GROUPS)]:
        if i["out"][5] == "0": k = int(i["out"][:4]); a, b = row[direction.GROUPS[k][0]], row[direction.GROUPS[k][-1]]; print(i["out"][:4], a[1], "actor %.1f" % (b[3] - a[2]), "->", i["dur"], direction.split(i["text"]), [(d.get("melody", d["kind"]), d["main"]) for d in direction.LLM[k]])
