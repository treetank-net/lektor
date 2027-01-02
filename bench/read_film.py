"""Stage "read" of a project: who says what and when, and a voice sample for everybody. No hand, no LLM. Usage: (venv/od, from bench/) x PROJECT hear | lines | narrator
hear: whisper over the separated voices -> learn/read/words.json
lines: subtitles laid over the heard words (a cue starts and ends where its words were heard, else the subtitle's own time), a voice print per cue, cues grouped by voice, cues of one sentence and one voice joined -> lines.json, out/night_in/ref/WHO.wav + manifest (samples: up to 10 s of the clearest lines of each voice), people in project.json (man / woman guessed from the pitch only)
Voices nearer than SAME are one person. A cue under .8 s is too short for a print: it goes to the nearest group if that is clear, else to the speaker before it when it follows at once."""
import json, re, subprocess, sys
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
B = Path(sys.argv[2]).expanduser(); O = B / "learn/read"; S = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m"; SAME = .42; SR = 24000
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "proto")); from project import conf  # noqa: E402
norm = lambda t: [w for w in re.sub(r"[^\w' ]", " ", t.lower()).split() if w]


def wav(p, r): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(r), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)


def hear():
    from faster_whisper import WhisperModel
    O.mkdir(parents=True, exist_ok=True); m = WhisperModel(str(B / "models/whisper-small"), device="cpu", compute_type="int8", cpu_threads=2)
    json.dump([(w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 2)) for s in m.transcribe(wav(S / "vocals.wav", 16000), language=conf(B).get("lang", "en"), word_timestamps=True, beam_size=2, condition_on_previous_text=False, initial_prompt=conf(B)["names"] or None)[0] for w in s.words], open(O / "words.json", "w"))


def heard_cues(W):  # what was heard, cut at full stops and pauses: the transcript when there are no subtitles, and speech the subtitles left out
    C = []
    for w in W:
        if C and w[1] - C[-1]["b"] < .7 and not re.search(r"[.?!]$", C[-1]["text"]) and w[2] - C[-1]["a"] < 7: C[-1]["text"] += " " + w[0]; C[-1]["b"] = w[2]; C[-1]["p"].append(w[3])
        else: C.append(dict(a=w[1], b=w[2], text=w[0], name=None, p=[w[3]]))
    return [dict(c, seen=1., sure=float(np.mean(c["p"])), source="heard") for c in C if re.search(r"\w", c["text"])]


def foreign():  # Polish subtitles to a film in another language: the words cannot be compared, subtitles.py lays them by time, length and marks
    import subtitles
    return (B / "subs.srt").exists() and conf(B).get("lang", "en") != "pl" and subtitles.polish(" ".join(c["text"] for c in subtitles.read(B / "subs.srt")[0]))


def laid():  # -> cues with text = the words heard, pl = the subtitle
    import subtitles; from faster_whisper.vad import VadOptions, get_speech_timestamps
    C, out = subtitles.read(B / "subs.srt"); V = [(q["start"] / 16000, q["end"] / 16000) for q in get_speech_timestamps(wav(S / "vocals.wav", 16000), VadOptions(speech_pad_ms=30, min_silence_duration_ms=200))]; C, more = subtitles.lay(C, json.load(open(O / "words.json")), V)
    for a, t, why in sorted(out + more): print(f"left out at {a:.1f} s, {why}: {' '.join(t.split())}")
    print("kept though no word was recognised there:", [(round(c["a"], 1), c["text"]) for c in C if not c["heard"]]); json.dump([(round(a, 2), t, why) for a, t, why in sorted(out + more)], open(O / "left_out.json", "w"), ensure_ascii=False, indent=0)
    return [dict(a=float(c["a"]), b=float(c["b"]), text=c["heard"], pl=c["text"], name=c["who"], seen=float(bool(c["heard"])), sure=float(np.mean(c["p"])), source="laid") for c in C]


def narrator():
    """lines for one narrator and no LLM: no voices are told apart, so the film need not be separated"""
    L = []
    for c in laid():
        p = L[-1] if L else None
        if p and c["a"] - p["b"] < .6 and not re.search(r"[.?!…]\W*$", p["pl"]) and c["b"] - p["a"] < 9: p["text"] += " " + c["text"]; p["pl"] += " " + c["pl"]; p["b"] = c["b"]
        else: L.append(c)
    json.dump([[str(i), "N", round(l["a"], 2), round(l["b"], 2), l["text"], l["pl"]] for i, l in enumerate(L)], open(B / "lines.json", "w"), ensure_ascii=False, indent=0); P = json.load(open(B / "project.json")); P["people"] = dict(N="narrator"); json.dump(P, open(B / "project.json", "w"), ensure_ascii=False, indent=1); print(len(L), "lines for the narrator")


def cues():
    from lektor import parse_subs
    if not (B / "subs.srt").exists(): return heard_cues(json.load(open(O / "words.json")))
    if foreign(): return laid()
    C = [dict(a=c["start"], b=c["end"], text=c["text"], name=c.get("label")) for c in parse_subs(str(B / "subs.srt")) if re.search(r"\w", c["text"])]; W = json.load(open(O / "words.json")); hw = [(norm(w[0]) or [""])[0] for w in W]; cw = [(q, i) for i, c in enumerate(C) for q in norm(c["text"])]; hit = {i: [] for i in range(len(C))}
    for x, y, n in SequenceMatcher(None, [q for q, _ in cw], hw, autojunk=False).get_matching_blocks():
        for k in range(n):
            i = cw[x + k][1]; w = W[y + k]
            if C[i]["a"] - 1.5 < (w[1] + w[2]) / 2 < C[i]["b"] + 1.5: hit[i].append((*w, x + k - next(j for j, q in enumerate(cw) if q[1] == i)))
    for i, c in enumerate(C):  # the first heard word may be the third of the cue: go back by the words missed
        n = len(norm(c["text"])); h = hit[i]; c["seen"] = len(h) / n; c["sure"] = float(np.mean([w[3] for w in h])) if h else 0.
        if len(h) >= max(1, n * .4): per = (h[-1][2] - h[0][1]) / max(h[-1][4] - h[0][4] + 1, 1); c["a"], c["b"] = max(h[0][1] - per * h[0][4], c["a"] - .6), min(h[-1][2] + per * (n - 1 - h[-1][4]), c["b"] + .8)
    extra = [c for c in heard_cues([w for w in W if w[3] >= .5 and not any(c["a"] - .3 < (w[1] + w[2]) / 2 < c["b"] + .3 for c in C)]) if len(c["p"]) > 1 and c["sure"] > .7]; print("speech the subtitles do not have:", [(round(c["a"], 1), c["text"]) for c in extra]); C = sorted(C + extra, key=lambda c: c["a"])
    for p, q in zip(C, C[1:]):
        if q["a"] < p["b"]: m = (q["a"] + p["b"]) / 2; p["b"] = q["a"] = max(m, p["a"] + .2)
    return C


def cast():
    """lines.json was changed (by the LLM or a person): samples of the voices and the words of every line made anew from it"""
    import soundfile as sf
    L = json.load(open(B / "lines.json")); W = json.load(open(O / "words.json")); v = wav(S / "vocals.wav", SR); ref = B / "out/night_in/ref"; I = []; ref.mkdir(parents=True, exist_ok=True)
    json.dump({l[0]: [w for w in W if l[2] - .15 < (w[1] + w[2]) / 2 < l[3] + .15] for l in L}, open(B / "learn/actor/words.json", "w"), ensure_ascii=False)
    for who in sorted({l[1] for l in L}):
        sure = lambda l: float(np.mean([w[3] for w in W if l[2] - .1 < (w[1] + w[2]) / 2 < l[3] + .1] or [0])); use, n = [], 0.
        for l in sorted([l for l in L if l[1] == who], key=lambda l: -(sure(l) + min(l[3] - l[2], 4) / 8)):
            if n + l[3] - l[2] > 11 and n > 3: continue
            use.append(l); n += l[3] - l[2]
        use.sort(key=lambda l: l[2]); cut = lambda l: v[int(max(l[2] - .03, 0) * SR):int((l[3] + .05) * SR)]; x = np.concatenate([q for l in use for q in (cut(l) * (.08 / (np.sqrt(np.mean(cut(l) ** 2)) + 1e-9)), np.zeros(int(.25 * SR)))][:-1]); sf.write(ref / f"{who}.wav", .9 * x / abs(x).max(), SR); I.append(dict(ref=f"ref/{who}.wav", ref_text=" ".join(l[4] for l in use), ref_lang=conf(B).get("lang", "en"), out=who, seed=0)); print(who, "sample %.1f s:" % n, I[-1]["ref_text"])
    json.dump(dict(items=I), open(B / "out/night_in/manifest.json", "w"))


def lines():
    import voice_tools, soundfile as sf; from spk_sim import Spk
    C = cues(); K = Spk(B); v, g = wav(S / "vocals.wav", SR), wav(S / "no_vocals.wav", SR); cut = lambda x, c: x[int(max(c["a"] - .03, 0) * SR):int((c["b"] + .05) * SR)]; unit = lambda e: np.asarray(e) / np.linalg.norm(e)
    for c in C: y = cut(v, c); c["e"] = unit(K.emb(y, SR)); h = voice_tools.Sound(y.astype(float), float(SR)).to_pitch_ac(time_step=.01, pitch_floor=65., pitch_ceiling=500.).selected_array["frequency"]; h = h[h > 0]; c["f0"] = float(np.median(h)) if len(h) > 10 else None; c["clear"] = float(10 * np.log10(np.mean(y ** 2) / (np.mean(cut(g, c) ** 2) + 1e-9) + 1e-9)); c["d"] = c["b"] - c["a"]
    long = [i for i, c in enumerate(C) if c["d"] >= .8]; G = [[i] for i in long]; M = lambda p: unit(np.sum([C[i]["e"] * C[i]["d"] for i in p], 0))
    while len(G) > 1:  # average linkage, the closest two groups first
        s, a, b = max((float(np.mean([C[i]["e"] @ C[j]["e"] for i in p for j in q])), x, y) for x, p in enumerate(G) for y, q in enumerate(G) if x < y)
        if s < SAME: break
        G[a] += G.pop(b)
    big = [p for p in G if sum(C[i]["d"] for i in p) >= 4] or G[:1]; big.sort(key=lambda p: min(p)); cen = [M(p) for p in big]
    for i, c in enumerate(C):
        o = np.array([c["e"] @ z for z in cen]); k = int(o.argmax()); r = np.sort(o)[::-1]; c["near"] = {f"S{j}": round(float(q), 2) for j, q in enumerate(o)}; c["who"] = k; c["gap"] = float(r[0] - r[1]) if len(r) > 1 else 1.
        if c["d"] < .8 and c["gap"] < .1 and i and c["a"] - C[i - 1]["b"] < .3: c["who"] = C[i - 1]["who"]
    L = []
    for c in C:
        p = L[-1] if L else None
        if p and p["who"] == c["who"] and c["a"] - p["b"] < .6 and not re.search(r"[.?!…]\W*$", p["pl"] or p["text"]) and c["b"] - p["a"] < 9: p["text"] += " " + c["text"]; p["pl"] += " " + c.get("pl", ""); p["b"] = c["b"]; p["part"].append(c)
        else: L.append(dict(who=c["who"], a=c["a"], b=c["b"], text=c["text"], pl=c.get("pl", ""), part=[c]))
    ref, people, I = B / "out/night_in/ref", {}, []; ref.mkdir(parents=True, exist_ok=True)
    for k in range(len(big)):
        o = sorted([c for c in C if c["who"] == k and c["d"] >= 1. and c["seen"] >= .8], key=lambda c: -(min(c["clear"], 15) / 15 + c["sure"] + min(c["gap"], .3) * 2 + min(c["d"], 3) / 6)) or sorted([c for c in C if c["who"] == k], key=lambda c: -c["d"]); use, n = [], 0.
        for c in o:
            if n + c["d"] > 10 and n > 4: break
            use.append(c); n += c["d"]
        use.sort(key=lambda c: c["a"]); x = np.concatenate([q for c in use for q in (cut(v, c) * (.08 / (np.sqrt(np.mean(cut(v, c) ** 2)) + 1e-9)), np.zeros(int(.25 * SR)))][:-1]); sf.write(ref / f"S{k}.wav", .9 * x / abs(x).max(), SR); f0 = float(np.median([c["f0"] for c in C if c["who"] == k and c["f0"]] or [0])); n_ = sorted({c["name"] for c in C if c["who"] == k and c["name"]}); people[f"S{k}"] = (n_[0] + ", " if n_ else "") + f"usual voice {f0:.0f} Hz ({'high: a woman, a child, or a man shouting' if f0 > 175 else 'a man'})"
        I.append(dict(ref=f"ref/S{k}.wav", ref_text=" ".join(c["text"] for c in use), ref_lang=conf(B).get("lang", "en"), out=f"S{k}", seed=0)); print(f"S{k}", people[f"S{k}"], "cues", sum(c["who"] == k for c in C), "sample %.1f s:" % n, I[-1]["ref_text"])
    json.dump(dict(items=I), open(B / "out/night_in/manifest.json", "w")); P = json.load(open(B / "project.json")); P["people"] = people | P.get("people_by_hand", {}); json.dump(P, open(B / "project.json", "w"), ensure_ascii=False, indent=1)
    A = {str(i): [] for i in range(len(L))}  # the heard words given to their lines, for actor_read.py (instead of listening a second time)
    for w in json.load(open(O / "words.json")):
        i = min(range(len(L)), key=lambda i: max(L[i]["a"] - (w[1] + w[2]) / 2, (w[1] + w[2]) / 2 - L[i]["b"], 0)); c = (w[1] + w[2]) / 2
        if max(L[i]["a"] - c, c - L[i]["b"]) < .3: A[str(i)].append(w)
    (B / "learn/actor").mkdir(parents=True, exist_ok=True); json.dump(A, open(B / "learn/actor/words.json", "w"), ensure_ascii=False)
    json.dump([[str(i), f"S{l['who']}", round(l["a"], 2), round(l["b"], 2), l["text"].strip(), l["pl"].strip()] for i, l in enumerate(L)], open(B / "lines.json", "w"), ensure_ascii=False, indent=0); json.dump([{q: (round(float(c[q]), 2) if isinstance(c[q], float) else c[q]) for q in ("a", "b", "who", "near", "gap", "seen", "sure", "clear", "f0", "text")} for c in C], open(O / "cues.json", "w"), ensure_ascii=False, indent=0)
    W = json.load(open(O / "words.json")); json.dump({str(i): dict(voices=[(c["text"], c["near"]) for c in l["part"]], heard=" ".join(f"{w[0]}({w[3]:.2f})" for w in W if l["a"] - .2 < (w[1] + w[2]) / 2 < l["b"] + .2)) for i, l in enumerate(L)}, open(O / "doubts.json", "w"), ensure_ascii=False, indent=0)
    print(len(C), "cues ->", len(L), "lines; small voices left out:", [[C[i]["text"][:40] for i in p] for p in G if p not in big])


if __name__ == "__main__": globals()[sys.argv[3]]()
