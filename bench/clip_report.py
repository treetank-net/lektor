"""What a clip SOUNDS like, in plain words, beside the actor's own line: tempo, where the stress falls, melody, pauses, ending, way of speaking, and what is wrong. For whoever chooses clips or builds a page: an LLM or a person who cannot hear (the owner, 2026-12-30 14:21: if you with all my remarks missed the tempo, how is another LLM to look for it).
Usage (venv/od, from bench/): clip_report.py set BENCH OUT.json PART OF FILE=LINE[+LINE..] ... | takes BENCH PART OF -> $DIRECT/clips-PART.json (every take of the script's recordings) | again BENCH CLIPS_DIR = judge once more without measuring | page BENCH CLIPS_DIR = the check every listening page of a scene must pass: NNNN.wav against the lines, worst first
`heard` = what speech recognition hears without being told the text (heard.py).
Text: with SCRIPT= the script's own, else scene_full.T. RULE: nobody puts a clip before the owner without having read its report.
Numbers: tempo in syllables a second (Polish ones for ours, English for the actor) and seconds from first to last sound. `stress` = the word which stands out by height, length and loudness (detect.describe; it named the owner's wanted word in most but not all golden clips, so a hint). The limits (1.25 x too fast or slow, under 5 st where the actor moves over more than 7; the actor's range is read through music and often comes out too big) are set by hand."""
import json, os, re, sys
from pathlib import Path
import numpy as np
_a = sys.argv[:]; B = Path(sys.argv[2]).expanduser(); sys.argv = ["x", "x", str(B), "0", "1"]
import voice_tools, soundfile as sf, scene_full, direction
from project import lines
from script_goals import syl
from voice_like import like
T = {t[0]: t for t in scene_full.T}; EN = {l[0]: l for l in lines(B)} if (B / "lines.json").exists() else {k: t for k, t in T.items()}; load = lambda p: json.load(open(p)) if Path(p).exists() else {}
ACT, STY, S = load(B / "learn/actor/lines.json"), load(B / "learn/actor/style.json"), load(os.environ.get("SCRIPT", "none")).get("lines", {}); en_syl = lambda t: max(sum(max(len(re.findall(r"[aeiouy]+", re.sub(r"e$", "", w))), 1) for w in re.findall(r"[a-z']+", t.lower())), 1)


def actor(ks):  # the same facts about the original, from actor_read.py and voice_style.py
    a, b = EN[ks[0]][2], EN[ks[-1]][3]; W = [w for k in ks for w in ACT.get(k, {}).get("words", [])]; t = " ".join(EN[k][4] for k in ks); g = [q for q in (ACT.get(k, {}).get("range") for k in ks) if q]; P = [(w["w"], w["pause"]) for w in W if (w.get("pause") or 0) > .18]; e = ACT.get(ks[-1], {}).get("end")
    sp = max(b - a - sum(p for _, p in P), .1); return dict(text=t, seconds=round(b - a, 2), spoken=round(sp, 2), tempo=round(en_syl(t) / sp, 1), stress=[w["w"].strip(".,!?") for w in sorted(W, key=lambda w: -w["weight"])[:2]], longest=[f"{w['w']} x{w['long']}" for w in sorted(W, key=lambda w: -w["long"])[:2] if w["long"] > 1.4], range=max(g) if g else None, pauses=P, end=e, way=[p["says"] for k in ks for p in STY.get(k, {}).get("parts", []) if p["says"]])


def ears(M, text, n):  # the learned half of the stress mark (ear.py): with detect.py's hand weights it named the owner's word in 13 of 16 clips, alone 10, detect.py alone 12
    try:
        from ear import look
        W, X = look(M, text); u = np.nan_to_num(X @ np.array(load(Path(__file__).parent / "ear-weights.json")["w"])); return u if len(u) == n else np.zeros(n)
    except Exception as e: print("ear.py could not read it:", repr(e)[:80]); return np.zeros(n)


def clip(f, text):
    from detect import describe
    x, r = sf.read(f); x = x.mean(1) if x.ndim > 1 else x; h = r // 100; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); on = e > e.max() - 30; v = np.flatnonzero(on); sec = (v[-1] - v[0] + 1) / 100; gaps = [round(float(b - a) / 100, 2) for a, b in zip(v, v[1:]) if b - a > 18]; d = describe(voice_tools.Sound(np.asarray(x, float), float(r)), text); o = np.array(d["out"]); o = o + ears(voice_tools.Sound(np.asarray(x, float), float(r)), text, len(o)); rank = np.argsort(-o)
    word = lambda j: "/".join("%+.0f" % h_ for h_, s in zip(d["h"], d["syl"]) if s["word"] == j)
    return dict(seconds=round(float(sec), 2), spoken=round(float(sec - sum(gaps)), 2), tempo=round(syl(text) / max(sec - sum(gaps), .1), 1), stress=[d["words"][j] for j in rank[:2] if o[j] > -9], strength={d["words"][j]: round(float(o[j]), 1) for j in rank if o[j] > -9}, melody=" ".join(f"{w}({word(j)})" for j, w in enumerate(d["words"])), range=round(d["span"], 1), end=round(d["end"], 1), pauses=gaps)


def compare(c, a, want=(), syllables=9):  # -> list of plain sentences, the worst first; [] = nothing stands out
    out = []; q = a["spoken"] / max(c["spoken"], .05)  # without the pauses: silence must not hide fast speech
    if abs(a["spoken"] - c["spoken"]) > .2 and not 1 / 1.25 < q < 1.25: out.append((abs(np.log(q)) * 3, f"TEMPO: {'too fast' if q > 1 else 'too slow'}, the words take {c['spoken']} s, the actor's {a['spoken']} s ({q:.1f} x)"))
    if c["pauses"] and max(c["pauses"]) > max([p for _, p in a["pauses"]] + [.2]) + .3: out.append((1, f"HOLE: a silence of {max(c['pauses'])} s inside, the actor has {max([p for _, p in a['pauses']], default=0)} s"))
    want = [w.lower() for w in want if w]; heard = [w.lower() for w in c["strength"]]
    if want and len(c["strength"]) > 1:
        lost = [w for w in want if w not in heard[:len(want) + (len(want) > 1)]]
        if lost: out.append((1.2, f"STRESS: wanted on \"{', '.join(lost)}\", stands out: \"{', '.join(c['stress'])}\" {c['strength']}"))
    if a["range"] and syllables > 3 and a["range"] > 7 and c["range"] < 5: out.append((.3, f"FLAT? moves over {c['range']} st, the actor over {a['range']} (weak hint: the owner liked two clips marked so)"))
    if a["pauses"] and not c["pauses"] and a["seconds"] > 1.5: out.append((.5, "PAUSES: the actor pauses after " + ", ".join(f"\"{w}\" ({p} s)" for w, p in a["pauses"]) + ", ours does not"))
    if a["end"] is not None and abs(c["end"]) > 2 and abs(a["end"]) > 2 and a["end"] * c["end"] < 0: out.append((.4, f"ENDING: goes {'up' if c['end'] > 0 else 'down'}, the actor's {'up' if a['end'] > 0 else 'down'} (may be right in Polish)"))
    h = c.get("words")
    if h and h.get("broken", h["off"] > .12): out.append((3, f"WORDS: a broken phrase{' near ' + repr(h['phrase']) if h.get('phrase') else ''}: speech recognition hears \"{h['heard']}\" ({h['off']:.0%} of the letters differ from the text)"))
    elif h and h["off"] > 0: out.append((.6, f"WORDS?: speech recognition hears \"{h['heard']}\" (a small difference: a word said unclearly, or its spelling)"))
    for w, kind, want_, got in ((c.get("sounds") or {}).get("faults") or []): got > .5 and out.append((1.5 if kind.endswith("of r") else .8, f"SOUND: \"{w}\", {kind} (heard sound by sound, sure {got:.0%})"))
    if h and h["extra"] > .35: out.append((.8, f"EXTRA: {h['extra']} s of sound before the first or after the last word (a scrap of the sample or a tail)"))
    v = c.get("voice")
    low = .07 if c.get("cleaned") else 0.  # Sidon lowers the number (ours by .04-.07, the real actor by .13) without making it somebody else
    if v and v["like"] < .38 - low: far = v["like"] < .24 - low; out.append((1.5 if far and c["seconds"] >= 1.2 else .5, f"VOICE{'' if far else '?'}: {'sounds like somebody else' if far else 'doubtful, between the actor and somebody else'}, likeness {v['like']} (himself .56-.65, another man .19-.23{', short clip: unsure' if c['seconds'] < 1.2 else ''})"))
    return [t for _, t in sorted(out, reverse=True)], round(float(sum(w for w, _ in out)), 2)


GR = getattr(direction, "GROUPS", None) or {int(k): [k] for k in T}


def wanted(ks):  # the words the stress was ordered on: the script, else the hand-made direction of the first scene
    if S: return [q["main"] for k in ks for q in S.get(k, {}).get("sentences", []) if q.get("main")]
    d = getattr(direction, "LLM", {}).get(int(ks[0])) if len(ks) == 1 else None; t = re.findall(r"\w+", T[ks[0]][5].lower()); return [p["main"] for p in d or [] if p.get("main") and p["main"].lower() in t]


def one(f, ks):
    text = " ".join(T[k][5] for k in ks); want = wanted(ks); a = actor(ks)
    try: c = clip(f, text)
    except Exception as e: return dict(file=str(f), lines=ks, text=text, wrong=[f"could not be read: {e!r}"[:120]], weight=9)
    c["cleaned"] = "pick-" in str(f) or "/clean/" in str(f)
    try: c["voice"] = like(B, S.get(ks[0], {}).get("who") or T[ks[0]][1], f)
    except Exception as e: c["voice"] = None; print("voice not compared:", repr(e)[:80])
    try: from heard import heard; c["words"] = heard(f, text)
    except Exception as e: c["words"] = None; print("words not checked:", repr(e)[:80])
    try: import sounds; c["sounds"] = sounds.sounds(f, text) if sounds.MODEL.exists() else None
    except Exception as e: c["sounds"] = None; print("sounds not checked:", repr(e)[:80])
    w, n = compare(c, a, want, syl(text)); return dict(file=str(f), lines=ks, text=text, wanted_stress=want, clip=c, actor=a, wrong=w, weight=n)


def listen(V, lines, n=4):  # the n best versions of every line are measured as they sound (clip_report: tempo, word that stands out, holes, ending against the actor) before one is taken; the report used to be written only after the choice
    from multiprocessing import get_context
    F = [(v, k) for k, c in V.items() for v in sorted(c, key=lambda q: -q["score"])[:n]]
    with get_context("fork").Pool(3) as p: R = p.starmap(one, [(Path(v["file"]), lines[k]) for v, k in F], 2)
    for (v, _), r in zip(F, R): w = r["wrong"]; v.update(heard_wrong=w, score=round(v["score"] * (.75 if any(q.startswith("STRESS") for q in w) else 1) * (.8 if any(q.startswith(("TEMPO", "HOLE", "could")) for q in w) else 1) * (.5 if any(q.startswith("WORDS:") for q in w) else 1), 3))
    for (v, _), r in zip(F, R): v["voice_like"] = ((r.get("clip") or {}).get("voice") or {}).get("like")
    for c in V.values():  # the same actor: a version clearly less like him than the best of the line pays for it
        top = max([v["voice_like"] for v in c if v.get("voice_like") is not None], default=None)
        for v in c:
            if top is not None and v.get("voice_like") is not None: v["score"] = round(v["score"] * (.6 + .4 * float(np.clip((v["voice_like"] - top + .15) / .12, 0, 1))), 3)
    seen = {id(v) for v, _ in F}
    for c in V.values():
        for v in c: id(v) in seen or v.update(score=round(v["score"] * .75, 3))  # not listened to: no better than one with a fault


def say(r):  # one clip in a few lines, for a prompt or a terminal
    if "clip" not in r: return f"{'+'.join(r['lines'])} {r['text']}: {r['wrong'][0]}"
    c, a = r["clip"], r["actor"]; return f"{'+'.join(r['lines'])} \"{r['text']}\"\n   ours : {c['seconds']} s, {c['tempo']} syl/s, stands out: {', '.join(c['stress'])}" + (f" (wanted: {', '.join(r['wanted_stress'])})" if r["wanted_stress"] else "") + f", moves over {c['range']} st, ends {c['end']:+} st, pauses {c['pauses']}, voice like the actor's {(c.get('voice') or {}).get('like')} at {(c.get('voice') or {}).get('hz')} Hz | {c['melody']}" + (f"\n   heard: {c['words']['heard']}" + (f" (unclear: {', '.join(c['words']['unclear'])})" if c["words"]["unclear"] else "") if c.get("words") else "") + f"\n   actor: {a['seconds']} s, {a['tempo']} syl/s, stands out: {', '.join(a['stress'])}, drawn out: {a['longest'] or '-'}, moves over {a['range']} st, ends {a['end']}, pauses {a['pauses']}, {'; '.join(a['way']) or 'usual voice'}\n   " + ("WRONG? " + " | ".join(r["wrong"]) if r["wrong"] else "nothing stands out")


def main(do, A):
    import torch; torch.set_num_threads(1)
    if do == "set": o, n, k = A[0], int(A[1]), int(A[2]); R = [one(Path(f), l.split("+")) for f, l in (x.rsplit("=", 1) for x in A[3:][n::k])]; json.dump(R, open(o, "w"), ensure_ascii=False, indent=1); [print(say(r)) for r in R]
    elif do == "takes":
        n, k = map(int, A[:2]); D = B / os.environ["DIRECT"]; o = D / f"clips-{n}.json"; R = {q: v for f in D.glob("clips-*.json") for q, v in load(f).items()}; F = [f for f in [f for f in sorted((B / f"out/{os.environ['NIGHT']}_out").glob("*.wav")) if int(f.name[:4]) in GR][n::k] if f.stem not in R]; mine = load(o) | {f.stem: one(f, [str(j) for j in GR[int(f.name[:4])]]) for f in F}; (w := D / f"writing-{n}.json").write_text(json.dumps(mine, ensure_ascii=False, indent=1)); w.replace(o); print(len(F), "clips read")  # in one move: three of these run at once and read each other's files (one was caught half written, 2026-12-31)
    elif do == "page":
        from multiprocessing import get_context; F = [(f, [str(int(f.stem))]) for f in sorted(Path(B / A[0]).glob("[0-9]*.wav")) if str(int(f.stem)) in T]
        with get_context("fork").Pool(min(len(os.sched_getaffinity(0)), 4)) as p: R = p.starmap(one, F, 2)
        show(R, B / A[0], int(A[1]) if len(A) > 1 else 12)
    elif do == "again": f = B / A[0] / "report-clips.json"; R = json.load(open(f)); [r.update(wanted_stress=(w := wanted(r["lines"])), **dict(zip(("wrong", "weight"), compare(r["clip"], r["actor"], w, syl(r["text"]))))) for r in R if "clip" in r]; show(R, f.parent, int(A[1]) if len(A) > 1 else 12)  # only the judging, no measuring


def show(R, d, n0):
    json.dump(R, open(d / "report-clips.json", "w"), ensure_ascii=False, indent=1); bad = sorted((r for r in R if r["wrong"]), key=lambda r: -r["weight"]); [print(say(r)) for r in bad[:n0]]; n = lambda w: sum(any(x.startswith(w) for x in r["wrong"]) for r in R); print(f"{len(R)} clips; tempo {n('TEMPO')}, stress {n('STRESS')}, flat {n('FLAT?')}, pauses {n('PAUSES')}, holes {n('HOLE')}, voice {n('VOICE')}, ending {n('ENDING')}; nothing stands out in {len(R) - len(bad)}")


if __name__ == "__main__": main(_a[1], _a[3:])
