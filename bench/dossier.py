"""Everything known about every line in ONE file, for an LLM, a person or a better speech generator: BENCH/dossier.json (the owner, 2026-12-30 13:58).
Usage (venv/od, from bench/): dossier.py build BENCH | request BENCH -> requests.jsonl: one self-contained order per sentence for a generator that takes instructions
Per line: source = measured on the actor and the film | order = the script | made = the recording, what the program did to it and how it was marked | report = [{found, did, state, change}], state: done = corrected by the program, ordered = asked for in the script, not verified in the sound, left = found and not corrected, cannot = the tools have no means.
"change" says how to order something else (a field of the script, of voice.json, or a pick): every automatic correction can be refused. Missing stages leave their part out. Levels are dB, heights semitones, times seconds of the passage. top_hz = where the sound is 35 dB under its 300-3000 Hz level: the upper limit of the recording."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent)); B = Path(sys.argv[2]).expanduser(); R = B / os.environ.get("DIRECT", "learn/run"); N = os.environ.get("NIGHT", "run"); STEM = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m"
load = lambda p, d=None: json.load(open(p)) if Path(p).exists() else ({} if d is None else d)


def top(x, r):
    x = x.mean(1) if x.ndim > 1 else x; n = int(.04 * r)
    if len(x) < 3 * n or abs(x).max() < 1e-4: return None
    f = x[:len(x) // n * n].reshape(-1, n); e = (f ** 2).mean(1); f = f[e >= np.percentile(e, 60)]; P = (np.abs(np.fft.rfft(f * np.hanning(n))) ** 2).mean(0); q = np.fft.rfftfreq(n, 1 / r); w = max(int(400 / q[1]), 1); P = np.convolve(P, np.ones(w) / w, "same"); return int(q[np.flatnonzero(P > P[(q > 300) & (q < 3000)].mean() * 10 ** -3.5)[-1]])


def read(p, a=None, b=None):
    if not Path(p).exists(): return None, 0
    r = sf.info(p).samplerate; return sf.read(p, start=int((a or 0) * r), stop=None if b is None else min(int(b * r), sf.info(p).frames))


db = lambda x: round(float(10 * np.log10(np.mean(x ** 2) + 1e-12)), 1)


def groups():  # line -> recording; the same rule as script_goals.load, asked from it
    if not os.environ.get("SCRIPT"): return {}
    import script_goals; from project import lines; T = lines(B); S = load(os.environ["SCRIPT"])["lines"]; T = [(t[0], S[t[0]].get("who") or t[1], *t[2:]) for t in T]; G = script_goals.load(T)[1]; return {j: k for k, ks in G.items() for j in ks}


def build():
    from actor_read import lines
    L = lines(); A, Y, W, D = load(B / "learn/actor/lines.json"), load(B / "learn/actor/style.json"), load(B / "learn/actor/words.json"), load(B / "learn/read/doubts.json"); S = load(os.environ.get("SCRIPT", "none")).get("lines", {}); C, ALL, Z = load(R / "choice.json"), load(R / "all.json"), load(R / "style.json"); F = load(B / "learn/fit/report.json").get("lines", {}); V = load(B / "voice.json"); HEARD = {r["lines"][0]: r for r in (load(R / "pick-llm/report-clips.json") or [])}; PZ = load(R / "pick-llm/pauses.json"); G = groups(); I = {i["out"][:-4]: i for i in load(B / f"out/{N}_in/manifest.json").get("items", [])}
    voc, sr = read(STEM / "vocals.wav"); film = top(voc, sr) if voc is not None else None; out = {}
    for l in L:
        k, who, a, b, en = l[:5]; q, s = A.get(k, {}), S.get(k, {}); x = voc[int(a * sr):int(b * sr)] if voc is not None else None; n, _ = read(STEM / "no_vocals.wav", a, b); y = Y.get(k, {}); rep = []; add = lambda found, did, state, change="": rep.append(dict(found=found, did=did, state=state, **(dict(change=change) if change else {})))
        src = dict(who=who, at=a, to=b, text=en, words=q.get("words") or W.get(k), height=dict(level=q.get("level"), range=q.get("range"), end=q.get("end")), mood=q.get("feel"), way=y.get("parts"), changes_inside=y.get("turns"), sound=dict(voice_db=db(x) if x is not None else None, background_db=db(n) if n is not None else None, top_hz=top(x, sr) if x is not None else None, film_top_hz=film))
        if D.get(k): src["program_heard"] = D[k]["heard"]; src["voice_like"] = D[k]["voices"]
        out[k] = o = dict(source=src, order={**{m: v for m, v in s.items() if m != "sentences"}, "sentences": s.get("sentences", [])}, made={}, report=rep); Q = o["order"]["sentences"]
        if s.get("who") and s["who"] != who: add(f"the program took this for the voice {who}", f"the script gives it to {s['who']}", "done", "set who=")
        if s.get("heard"): add("the transcript was wrong", f"read as: {s['heard']}", "done")
        for t in y.get("turns") or []: add(f"the actor changes before \"{t['before']}\": {t['change']}", "the script gives this place its own sentence; whether it is heard in the take is not checked" if len(Q) > 1 else "one way of speaking for the whole line", "ordered" if len({(z.get('emotion'), z.get('voice')) for z in Q}) > 1 else "left", "set emotion= voice= tempo= loud=")
        for z in Q:
            if z.get("voice") not in (None, "normal") or z.get("breath") or z.get("rough"): add(f"wanted for \"{z['pl']}\": voice {z.get('voice')}, breath {z.get('breath', 0):g}, rough {z.get('rough', 0):g}", "the generator copies a sample and takes no such order; only the choice among takes leans to it", "cannot", "another generator: see requests.jsonl")
            if z.get("cannot"): add(z["cannot"], "", "cannot")
        c = C.get(str(G.get(k, k)))
        if not c: continue
        clip = c["clip"]; i = I.get(c["take"], {}); raw, r0 = read(B / f"out/{N}_raw/{c['take']}.wav"); cut, r1 = read(B / f"out/{N}_out/{c['take']}.wav"); cl, r2 = read(R / f"clean/{clip}.wav"); put, r3 = read(R / f"pick-llm/{int(k):04d}.wav"); fin, r4 = read(B / f"learn/fit/voice/{int(k):04d}.wav"); f = F.get(k, {}); v = V.get(k, {}) | {}; keep = any(V.get(j, {}).get("clean") is False for j, g in G.items() if g == G.get(k)); tops = dict(actor=src["sound"]["top_hz"], film=film, raw=raw is not None and top(raw, r0) or None, sidon=cl is not None and top(cl, r2) or None, final=fin is not None and top(fin, r4) or None)
        o["made"] = m = dict(recording=G.get(k, k), take=c["take"], sample=i.get("ref"), asked_seconds=i.get("dur"), way=c["who"], strength=c["g"], heard=c.get("heard"), understood=c.get("said"), score=c["score"], melody_moves_st=c.get("live"), voice_like_actor=c.get("voice_like"), marks=c["marks"], clean_marks=c["cleans"], melody=c["melody"], moved_st=c["change"], speaks=Z.get(c["take"], {}), like_actor=c.get("style"), tempo=c.get("tempo"), top_hz=tops, fit=f, engineer=v, others=[{q_: t.get(q_) for q_ in ("take", "who", "g", "fit", "clean", "said")} for t in ALL.get(str(G.get(k, k)), []) if t["take"] != c["take"]])
        if (h := HEARD.get(k)) and "clip" in h:
            m["sounds"] = h["clip"]; m["actor_sounds"] = h["actor"]
            for w in h["wrong"]: add(w, "the finished clip still has it", "left", "pick another take; tempo= for speed, main= melody= for the stress; the actor's own line as the sample")
        if raw is not None and cut is not None and len(raw) / r0 - len(cut) / r1 > .1: add("silence, hiss or a click at the ends of the raw recording", f"cut off {len(raw) / r0 - len(cut) / r1:.2f} s", "done")
        if c["g"]: add("the recording did not have the ordered melody or stress", f"melody corrected, strength {c['g']}, moved by up to {c['change']} st" + (", second way of the script" if c["who"] == "other" else ""), "done", f"pick {c['take']}:{c['who']}:0 = untouched")
        for n_, e in {**c["marks"], **c["cleans"]}.items():
            if e < .5: add(f"{n_}: mark {e}", "the best of the takes still has it", "left", "pick another take, set main= melody= or pl=")
        if c.get("tempo") and c["tempo"][0] < .5: add(f"said in {c['tempo'][1]} s, the actor takes {c['tempo'][2]} s", "the best of the takes still has it", "left", "set tempo= or pl= , pick another take, or the actor's own line as the sample")
        if c.get("live") is not None and c["live"] < 5.5: add(f"a flat melody: moves over {c['live']} st, nine of ten natural Polish sentences move more", "the liveliest usable take is no better", "left", "pick another take, more rounds, or melody=")
        if (c.get("said") or 0) < .9: add(f"a recognizer heard: {c.get('heard')}", "", "left", "pick another take, or set pl=")
        if tops["raw"] and tops["sidon"]: add(f"the raw voice ends at {tops['raw']} Hz (muffled) and has the generator's hum and hiss", "left as it was, on order" if keep else f"made anew by Sidon, now up to {tops['sidon']} Hz", "done", "voice clean=false = without Sidon")
        if tops["final"]: add(f"the film's voice ends at {tops['actor'] or film} Hz (old recording)", f"highs taken off to {tops['final']} Hz so that the dub does not sound newer than the film", "done", "voice strength=0 (nothing taken from the film) or high=HZ")
        for h, w in PZ.get(k, []):
            if abs(h - w) > .04: add(f"pause inside the line: {h} s", f"set to {w} s from the script", "done", "set pause= , voice pauses=false = as recorded")
        if f and not f.get("silent"):
            if f.get("room", [0])[0]: add("the original has a room", f"room added: {f['room'][0]} s, direct sound {f['room'][1]} dB over it", "done", "voice room=[s,dB]")
            if f.get("drive"): add("the original is squeezed (film sound track)", f"limited softly, {f['drive']}", "done", "voice strength=")
            if f.get("rough"): add("the original voice is rougher than ours", f"roughness {f['rough']} added, on order", "done", "voice rough=0")
            elif f.get("rough_wanted"): add("the original voice is rougher than ours (or music was read as roughness)", "not added: it is heard as static", "left", f"voice rough={min(f['rough_wanted'], .1)}, for a radio or a telephone")
            add(f"the actor's line stands at {f.get('film')} dB, {f.get('was_over_back')} dB over the background", f"ours set to {f.get('level')} dB" + (f" (+{f['help']} dB because the background covered it)" if f.get("help") else ""), "done", "voice gain=")
            late = f.get("at", a) - a
            if late > .15: add(f"the line before it is longer than the actor's", f"starts {late:.2f} s late", "left", "set a shorter pl= for the line before, or voice shift=")
            if f.get("len") and f["len"] > b - a + .5: add(f"{f['len'] - (b - a):.1f} s longer than the actor", "", "left", "set a shorter pl= or tempo=fast")
    X = dict(about="see bench/dossier.py", film=dict(top_hz=film), all_lines=V.get("*", {}), lines=out); json.dump(X, open(B / "dossier.json", "w"), ensure_ascii=False, indent=1, default=float); from collections import Counter
    print(len(out), "lines,", round((B / "dossier.json").stat().st_size / 1e3), "kB, report:", dict(Counter(e["state"] for o in out.values() for e in o["report"]))); return X


def request():  # what a generator with instructions needs, and nothing of ours: text, wish in words, sample, length, and what the result must fit into
    X = build(); n = 0
    with open(B / "requests.jsonl", "w") as w:
        for k, o in X["lines"].items():
            s, Q = o["source"], o["order"]["sentences"]; t = (s["to"] - s["at"]) / max(sum(len(q["pl"]) for q in Q), 1)
            for j, q in enumerate(Q): print(json.dumps(dict(id=f"{k}.{j + 1}", language="pl", text=q["pl"], instruction=q.get("say") or "", emotion=q.get("emotion"), voice=q.get("voice"), breath=q.get("breath"), rough=q.get("rough"), tempo=q.get("tempo"), loud_db=q.get("loud"), pause_after=q.get("pause"), stress=q.get("main"), melody=q.get("melody"), seconds=round(t * len(q["pl"]), 2), speaker=o["order"].get("who") or s["who"], sample=f"out/night_in/ref/{o['order'].get('who') or s['who']}.wav", actor=dict(file=str((STEM / "vocals.wav").relative_to(B)), at=s["at"], to=s["to"], text=s["text"]), context=dict(scene_line=o["order"].get("seen"), to=o["order"].get("to")), afterwards=dict(film_top_hz=X["film"]["top_hz"])), ensure_ascii=False), file=w); n += 1
    print(n, "requests")


if __name__ == "__main__": globals()[sys.argv[1]]()
