"""The sample the generator takes a voice from, chosen with care (the owner, 2026-12-30 20:45: a bad Ben comes from a bad sample). Usage (venv/od, from bench/):
voice_sample.py scene PROJECT            every speaker, from the lines of the scene -> out/night_in/ref/WHO.wav + manifest.json + report learn/read/samples.txt (the old samples are kept as WHO.wav.before)
voice_sample.py film PROJECT AUDIO WHO..  the same from the sound of the whole film (or a long piece): whisper finds the lines, the voice print finds the actor -> only a proposal: out/night_in/ref/WHO-film.wav + WHO-film.json
What went wrong before: lines were taken by whisper's certainty and length, so Ben's sample was a whisper at 85 Hz, a shout at 206 Hz and a radio. Now a line counts by
  like  = how near its voice print is to the mean of his other lines (cosine, higher = more typical of him)
  clean = dB between the loud and the quiet moments inside the line (under 18: something plays or hums under the voice; the talk without a radio had 25-29)
  sure  = whisper's certainty of the words (0-1); the text given to the generator must be what is said
and the lines of one sample must lie within SPAN semitones of each other: one way of speaking, not a mix. Limits are set by hand."""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
SPAN, WANT, MOST = 5., 9., 12.  # st between the lowest and the highest line; seconds wanted; seconds at most


def facts(x, r, text, sure):
    import voice_tools; from voice_like import embed
    f = voice_tools.Sound(x.astype(float), float(r)).to_pitch_ac(pitch_floor=60., pitch_ceiling=450.).selected_array["frequency"]; f = f[f > 0]; h = int(.03 * r); e = np.array([10 * np.log10((x[i:i + h] ** 2).mean() + 1e-12) for i in range(0, len(x) - h, h)])
    return dict(sec=round(len(x) / r, 2), hz=round(float(np.median(f))) if len(f) > 8 else 0, clean=round(float(np.percentile(e, 90) - np.percentile(e, 8))), sure=round(float(sure), 2), text=text, e=embed(x, r))


def typical(C):  # against the mean of the OTHERS
    for i, c in enumerate(C): m = np.sum([o["e"] * o["sec"] for j, o in enumerate(C) if j != i], 0) if len(C) > 1 else c["e"]; c["like"] = round(float(c["e"] @ m / np.linalg.norm(m)), 2)


def worth(c): return c["like"] * 2 + min(c["clean"], 28) / 28 + c["sure"] * .7 + min(c["sec"], 4) / 8


def pick(C):  # -> the chosen lines in the order of the film: of all heights to stay at, the one with the best lines
    C = [c for c in C if c["hz"] and c["sec"] >= .9]; best, why = [], -1.
    for low in sorted({c["hz"] for c in C}):
        use, n = [], 0.
        for c in sorted([c for c in C if 0 <= 12 * np.log2(c["hz"] / low) <= SPAN], key=worth, reverse=True):
            if n >= WANT: break
            if n + c["sec"] <= MOST: use.append(c); n += c["sec"]
        v = sum(worth(c) * c["sec"] for c in use) / max(n, 1e-9) * min(n / WANT, 1.) ** .5 if use else -1.
        if v > why: best, why = use, v
    return sorted(best, key=lambda c: c["a"])


def write(f, use, cut, r):
    Y = []
    for c in use:
        y = cut(c).astype(float); k = int(.012 * r); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k); Y += [y * .08 / (np.sqrt((y ** 2).mean()) + 1e-9), np.zeros(int(.25 * r))]
    y = np.concatenate(Y[:-1]); sf.write(f, .9 * y / abs(y).max(), r)


def say(who, C, use):
    s = [f"{who}: {sum(c['sec'] for c in use):.1f} s of {sum(c['sec'] for c in C):.0f} s"]; mark = lambda c: "  *" if any(c is u for u in use) else "   "
    for c in sorted(C, key=worth, reverse=True): s.append(f"{mark(c)} line {c['id']}: like {c['like']}, {c['hz']} Hz, clean {c['clean']} dB, sure {c['sure']}, {c['sec']} s | {c['text'][:70]}")
    if use and np.mean([c["clean"] for c in use]) < 18: s.append("   ! noise or another sound under the whole sample: look for better lines elsewhere in the film (voice_sample.py film)")
    if sum(c["sec"] for c in use) < 6: s.append("   ! short sample")
    return "\n".join(s)


def scene(B):
    L = json.load(open(B / "lines.json")); W = json.load(open(B / "learn/read/words.json")); V = B / "out/laptop-demucs/htdemucs/dialogue-2m-8m/vocals.wav"; r = sf.info(V).samplerate; ref = B / "out/night_in/ref"; ref.mkdir(parents=True, exist_ok=True); lang = json.load(open(B / "project.json")).get("lang", "en"); I, out = [], []
    cut = lambda c: sf.read(V, start=int(max(c["a"] - .03, 0) * r), stop=int((c["b"] + .05) * r), dtype="float32", always_2d=True)[0].mean(1)
    for who in sorted({l[1] for l in L}):
        C = []
        for l in L:
            if l[1] != who or l[3] - l[2] < .6: continue
            p = [w[3] for w in W if l[2] - .1 < (w[1] + w[2]) / 2 < l[3] + .1]; c = dict(id=l[0], a=l[2], b=l[3]); C.append(c | facts(cut(c), r, l[4], np.mean(p) if p else 0.))
        if not C: continue
        typical(C); use = pick(C) or [max(C, key=lambda c: c["sec"])]; f = ref / f"{who}.wav"; old = ref / f"{who}.wav.before"
        if f.exists() and not old.exists(): f.rename(old)
        write(f, use, cut, r); I.append(dict(ref=f"ref/{who}.wav", ref_text=" ".join(c["text"] for c in use), ref_lang=lang, out=who, seed=0)); out.append(say(who, C, use))
    json.dump(dict(items=I), open(B / "out/night_in/manifest.json", "w"), ensure_ascii=False); (B / "learn/read/samples.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))


def film(B, audio, *who):
    from faster_whisper import WhisperModel; from scipy.signal import resample_poly; from voice_like import usual
    r = sf.info(audio).samplerate; x = sf.read(audio, dtype="float32", always_2d=True)[0].mean(1); g = int(np.gcd(r, 16000)); keep = Path(str(audio) + ".words.json")
    if not keep.exists():
        S, _ = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4).transcribe(resample_poly(x, 16000 // g, r // g).astype("float32"), language=json.load(open(B / "project.json")).get("lang", "en"), word_timestamps=True, condition_on_previous_text=False, vad_filter=True); json.dump([(w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 2)) for s in S for w in s.words], open(keep, "w"))
    P = []
    for w in json.load(open(keep)):  # a line ends at a pause; at a full stop only when it is long enough
        q = P[-1] if P else None
        if q and w[1] - q[-1][2] < .3 and w[2] - q[0][1] < 7 and not (re.search(r"[.?!]$", q[-1][0]) and q[-1][2] - q[0][1] > 1.5): q.append(w)
        else: P.append([w])
    cut = lambda c: x[int(max(c["a"] - .04, 0) * r):int((c["b"] + .08) * r)]; A = []
    for i, q in enumerate(P):
        c = dict(id=i, a=q[0][1], b=q[-1][2])
        if c["b"] - c["a"] >= 1.: A.append(c | facts(cut(c), r, " ".join(w[0] for w in q), np.mean([w[3] for w in q])))
    for w in who:
        u = usual(str(B), w)[0]; C = [dict(c, like=round(float(c["e"] @ u), 2)) for c in A]; C = [c for c in C if c["like"] >= .38 and c["clean"] >= 18]; use = pick(C)
        if not use: print(w, "not found there"); continue
        write(B / f"out/night_in/ref/{w}-film.wav", use, cut, r); json.dump(dict(audio=str(audio), ref_text=" ".join(c["text"] for c in use), lines=[[c["a"], c["b"], c["text"]] for c in use]), open(B / f"out/night_in/ref/{w}-film.json", "w"), ensure_ascii=False, indent=1); print(say(w, C, use))


if __name__ == "__main__": _a = sys.argv[:]; B = Path(_a[2]).expanduser(); sys.argv = ["x", "x", str(B)]; globals()[_a[1]](B, *_a[3:])
