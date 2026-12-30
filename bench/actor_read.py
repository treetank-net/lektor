"""What the ACTOR does in every line of the scene, read from the separated voice track. The original is the first director; the text only fills the gaps.
words (venv/fw): x B words -> learn/actor/words.json, English words with times, whole scene, given the known text of every line
read (venv/od): x B read -> learn/actor/lines.json: per line, per word: height (st against this speaker's usual voice), loudness (dB against the line), length against the line's tempo, pause after; the end of the line (st over its last .35 s of voice), the range, and the line's own level
weight of a word = height over the line's middle / 3 + loudness / 6 + (length ratio - 1): set by hand, not checked by ear."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
B = Path(sys.argv[2]).expanduser(); O = B / "learn/actor"; V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"


def lines():
    s = (Path(__file__).parent / "scene_full.py").read_text(); i = s.index("T = ["); return eval(s[i + 4:s.index("\n]", i) + 2])


def words():
    from faster_whisper import WhisperModel
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(V), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32); M = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4); L = lines(); o = {l[0]: [] for l in L}
    seg, _ = M.transcribe(x[:int((L[-1][3] + 1) * 16000)], language="en", word_timestamps=True, beam_size=2, condition_on_previous_text=False, initial_prompt="Johnny, Barbra, a cemetery.")  # one pass: a pass per line costs a 30 s window each
    for z in seg:
        for w in z.words:
            c = (w.start + w.end) / 2; l = min(L, key=lambda l: max(l[2] - c, c - l[3], 0)); max(l[2] - c, c - l[3], 0) < .3 and o[l[0]].append((w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 2)))
    json.dump(o, open(O / "words.json", "w"), ensure_ascii=False)


def read():
    import parselmouth, soundfile as sf
    x, r = sf.read(V); x = x.mean(1) if x.ndim > 1 else x; W = json.load(open(O / "words.json")); L = lines(); n = lambda w: max(len(re.findall(r"[aeiouy]+", re.sub(r"e$", "", w.lower()))), 1); cut = {}
    for k, who, a, b, *_ in L:
        s = max(a - .3, 0); p = parselmouth.Sound(x[int(s * r):int((b + .5) * r)], float(r)).to_pitch_ac(time_step=.01, pitch_floor=70., pitch_ceiling=500.); h = p.selected_array["frequency"]; t = p.xs() + s; m = np.median(h[h > 0]) if (h > 0).any() else 1; h = np.where((h > m * 2.2) | (h < m / 2), 0, h); cut[k] = t, h
    base = {w: float(np.median(np.concatenate([12 * np.log2(cut[l[0]][1][cut[l[0]][1] > 0]) for l in L if l[1] == w]))) for w in {l[1] for l in L}}; o = {}
    for k, who, a, b, en, pl in L:
        t, h = cut[k]; ws = [w for w in W[k] if w[2] > a - .15 and w[1] < b + .15]; z = (t >= a) & (t <= b + .1) & (h > 0); st = 12 * np.log2(np.maximum(h, 1)) - base[who]
        if z.sum() < 5 or not ws: o[k] = dict(who=who, en=en, pl=pl, words=[], doubt="no voice or no words"); continue
        mid = float(np.median(st[z])); rms = lambda a, b: 10 * np.log10(np.mean(x[int(a * r):max(int(b * r), int(a * r) + 200)] ** 2) + 1e-10); all_ = max(rms(w[1], w[2]) for w in ws); tempo = sum(w[2] - w[1] for w in ws) / sum(n(w[0]) for w in ws); q = []
        for i, w in enumerate(ws):
            y = st[(t >= w[1]) & (t <= w[2]) & (h > 0)]; hi = float(np.percentile(y, 90)) - mid if len(y) > 3 else None; ln = (w[2] - w[1]) / n(w[0]) / tempo; db = rms(w[1], w[2]) - all_; q.append(dict(w=w[0], hi=None if hi is None else round(hi, 1), db=round(db, 1), long=round(ln, 2), pause=round(ws[i + 1][1] - w[2], 2) if i + 1 < len(ws) else None, sure=w[3], weight=round((hi or 0) / 3 + db / 6 + min(ln, 2.5) - 1, 2)))
        e = np.flatnonzero(z); e = e[t[e] > t[e[-1]] - .35]; c = max(len(e) // 3, 1); o[k] = dict(who=who, en=en, pl=pl, level=round(mid, 1), range=round(float(np.percentile(st[z], 95) - np.percentile(st[z], 5)), 1), end=round(float(np.median(st[e[-c:]]) - np.median(st[e[:c]])), 1), words=q)
    json.dump(o, open(O / "lines.json", "w"), ensure_ascii=False, indent=1)
    for k, v in o.items(): print(k, v["who"], "poziom", v.get("level"), "rozp", v.get("range"), "koniec", v.get("end"), "|", " ".join(f"{q['w']}[{q['hi']},{q['db']:.0f},{q['long']}]" + (f" |{q['pause']}|" if (q["pause"] or 0) > .18 else "") for q in v["words"]), "| TOP", [q["w"] for q in sorted(v["words"], key=lambda q: -q["weight"])[:2]])


if __name__ == "__main__": O.mkdir(parents=True, exist_ok=True); globals()[sys.argv[3]]()
