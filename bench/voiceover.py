"""Voice-over: Polish read OVER the film, which goes on underneath, quieter. mode narrator = one voice for everything | roles = every character a voice of their own (the actor's, cloned, or samples given by the user) | gender = one voice for the men and one for the women (the samples given, else the man and the woman who say most; who is which is a guess from the pitch: a child counts as a woman).
Usage (venv/od, from bench/): voiceover.py refs PROJECT     -> out/vo_film (from the film, to be cleaned into vo_clean), out/vo_own (the user's)
orders PROJECT TRY  -> out/vo_in/manifest.json for cbx_run.py: lines not yet said, or broken in every try so far. The first TAKES tries ("takes" in project.json, usually 1) are for every line
tool PROJECT TRY    -> the same lines said by the user's own program (voices: "cmd:..." or "openai:...", as in proto/lektor.py make_tts)
judge PROJECT       -> ends cut (out/vo_cut), every take heard by speech recognition (learn/vo.json); the best of each line; prints the number of broken ones
quick PROJECT       -> the same place in the chain for "checks" none or broken (quick_take.py): none = the first take, unheard; broken = only what is plainly broken is found
mix PROJECT         -> learn/vo/voice.wav, gain.wav: lines at the actor's moment, all equally loud, said up to MOST faster when the next one waits; the film DUCK dB down under them
The owner heard -14 dB as right (2026-12-21)."""
import hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
DUCK, MOST, LEAD, SR, CFG = -14., 1.35, .2, 48000, 0.  # CFG: the pull towards the sample's way of speaking; 0 for a sample in another language, as the authors of Chatterbox advise (used only without Piper's manner)
B = Path(sys.argv[2]).expanduser(); P = json.load(open(B / "project.json")); V = P.get("voices", {}); load = lambda p: json.load(open(p)) if Path(p).exists() else {}
L = json.load(open(B / "lines.json")); D = load(B / "learn/script/script.json").get("lines", {}); name = lambda l, t: f"{int(l[0]):04d}-{t}-{key(l)}"
TOOL = ("cmd:", "openai:"); TAKES = P.get("takes", 1); SHORTEST = P.get("sample_length") in ("shortest", "short")


def who(l): return (D.get(l[0]) or {}).get("who") or l[1]
def is_man(w): return "high:" not in str(P.get("people", {}).get(w))
def actor(w):  # whose sample of the film he speaks with when the user gave none: his own, or with mode gender that of the one of his kind who says most
    if P.get("mode") != "gender": return w
    n = {}; [n.__setitem__(who(l), n.get(who(l), 0) + l[3] - l[2]) for l in L if is_man(who(l)) == is_man(w)]; return max(sorted(n), key=n.get)
def voice(w):  # -> what the user gave for this character, or None = the actor himself
    if P.get("mode") == "narrator": return V["all"]
    man = is_man(w); return V.get(w) or V.get("man" if man else "woman") or V.get("all")
def text(l): return " ".join(q["pl"] for q in D[l[0]]["sentences"])
def key(l): return hashlib.md5(f"{text(l)}|{voice(who(l))}|{way(l)}{'|' + actor(who(l)) if P.get('mode') == 'gender' else ''}".encode()).hexdigest()[:6]  # another text or voice = another file, nothing old is taken for new
def ref(w): v = voice(w); return f"{actor(w)}.wav" if not v else re.sub(r"\W", "_", v)[-60:] + ".wav"


def refs():
    for d in ("vo_film", "vo_own"): (B / "out" / d).mkdir(parents=True, exist_ok=True)
    for w in sorted({who(l) for l in L}):
        v = voice(w)
        if v and v.startswith(TOOL): continue
        a = Path(v) if v else B / f"out/night_in/ref/{actor(w)}.wav"; to = B / "out" / ("vo_own" if v else "vo_film") / ref(w); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(a), "-t", "6" if SHORTEST else "30", "-ac", "1", "-ar", "48000", str(to)], check=True); s = sf.info(to).duration; print(w, "speaks with", a.name, f"{s:.1f} s", "- WARNING: a sample under 5 s, the voice will be less alike" if s < 5 else "")
    manner()


def manner():  # a clear Polish way of speaking for the cloned voices, of Chatterbox only the timbre then comes from the film. From an old film alone came "nieplawda" and a lisp (the owner heard it, 2027-01-02): 5 faults in 5 lines, with this 1, with X-Voice's lines 3 (sounds.py)
    base = Path("~/.cache/lektor-bench").expanduser(); py = base / "venv/piper/bin/python"; O = B / "out/vo_own"
    for w in sorted({who(l) for l in L if not voice(who(l))}):
        n = "gosia" if "high:" in str(P.get("people", {}).get(w)) else "darkman"; m = base / f"models/piper/pl_PL-{n}-medium.onnx"; f = O / f"manner-{n}.wav"
        if f.exists(): continue
        if not (py.exists() and m.exists()): print("WARNING: no Piper, so the way of speaking comes from the film too: a lisp and an accent are likelier"); return
        o = subprocess.run([str(py), str(Path(__file__).with_name("piper_say.py")), str(m)], input=json.dumps(dict(text="Wczoraj przyszedł do mnie sąsiad i powiedział, że szuka swojej czarnej rękawiczki. Sprawdziłem w szafie, ale jej nie było.")).encode() + b"\n", capture_output=True, check=True).stdout; sf.write(f, np.frombuffer(o[8:], "<i2"), int(np.frombuffer(o[:4], "<u4")[0]))


def way(l): w = who(l); f = f"manner-{'gosia' if 'high:' in str(P.get('people', {}).get(w)) else 'darkman'}.wav"; return {} if voice(w) or not (B / "out/vo_own" / f).exists() else dict(manner=[f])


def left(t):  # lines to be said in this try
    R = load(B / "learn/vo.json"); return [l for l in L if not (B / "out/vo_raw" / f"{name(l, t)}.wav").exists() and (t < TAKES or R.get(l[0], {}).get("broken", True))]


def orders(t):
    import shutil
    I = B / "out/vo_in"; I.mkdir(parents=True, exist_ok=True); N = [l for l in left(t) if not (voice(who(l)) or "").startswith(TOOL)]
    for f in [*(B / "out/vo_own").glob("*.wav"), *(B / "out/vo_clean").glob("*.wav")]: shutil.copy(f, I / f.name)
    (I / "manifest.json").write_text(json.dumps(dict(items=[dict(ref=ref(who(l)), text=text(l), seed=100 + t, **way(l), cfg=.5 if voice(who(l)) or way(l) else CFG, out=f"{name(l, t)}.wav") for l in N]), ensure_ascii=False)); print(len(N), "lines ordered")


def tool(t):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "proto")); from lektor import make_tts
    M = {}; O = B / "out/vo_raw"; O.mkdir(parents=True, exist_ok=True)
    for l in left(t):
        v = voice(who(l)) or ""
        if v.startswith(TOOL): M.setdefault(v, None); M[v] = M[v] or make_tts(v); f = O / f"{name(l, t)}.wav"; M[v].synth(text(l), 1., f.with_suffix(".part.wav")); f.with_suffix(".part.wav").rename(f); print(f.name, flush=True)


def judge():
    import sounds, tail_cut; from heard import heard
    O = B / "out/vo_cut"; O.mkdir(parents=True, exist_ok=True); f = B / "learn/vo.json"; R = load(f); H = load(B / "learn/vo-heard.json")
    for l in L:
        T = text(l)
        for a in sorted((B / "out/vo_raw").glob(f"{int(l[0]):04d}-*-{key(l)}.wav")):
            if a.stem in H and H[a.stem]["text"] == T and "m" not in H[a.stem]: continue
            x, r = sf.read(a, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
            try: x = tail_cut.cut(x, r, T)[0]
            except Exception as e: print(a.stem, "ends not found:", str(e)[:80])
            sf.write(O / a.name, x, r); q = sounds.sounds(O / a.name, T)["faults"] if sounds.MODEL.exists() else []; q = [z for z in q if z[3] > .5]; h = heard(O / a.name, T); H[a.stem] = dict(h, broken=h["broken"] or any(z[1].endswith("of r") or z[1].endswith("of l") for z in q), sounds=q, text=T, s=round(len(x) / r, 2)); print(a.stem, H[a.stem]["off"], H[a.stem]["heard"], q, flush=True)
        mine = {k: h for k, h in H.items() if k.startswith(f"{int(l[0]):04d}-") and k.endswith(key(l)) and (O / f"{k}.wav").exists()}
        if mine: k = min(mine, key=lambda k: (mine[k]["broken"], len(mine[k].get("sounds", [])), mine[k]["worst"], mine[k]["off"])); R[l[0]] = dict(mine[k], take=k)
        else: R.pop(l[0], None)
    (B / "learn/vo-heard.json").write_text(json.dumps(H, ensure_ascii=False, indent=1)); f.write_text(json.dumps(R, ensure_ascii=False, indent=1)); print("BROKEN", sum(R.get(l[0], {}).get("broken", True) for l in L))


def quick():
    import quick_take as Q
    O = B / "out/vo_cut"; O.mkdir(parents=True, exist_ok=True); H = load(B / "learn/vo-heard.json"); R = {}; look = P.get("checks") == "broken"
    for l in L:
        T = text(l); own = (voice(who(l)) or "").startswith(TOOL); F = [a for a in sorted((B / "out/vo_raw").glob(f"{int(l[0]):04d}-*-{key(l)}.wav"))][:None if look else 1]
        for a in F:
            m = [a.stat().st_mtime_ns, look]
            if H.get(a.stem, {}).get("m") == m and (O / a.name).exists(): continue
            x, r = Q.mono(a); y = Q.ready(x, r, T, tail=not own); sf.write(O / a.name, y, r); f, off = Q.faults(x, y, r, T, None if own else O / a.name) if look else ([], 0.); H[a.stem] = dict(m=m, text=T, faults=f, off=off, broken=bool(f), heard="; ".join(f), worst=off, s=round(len(y) / r, 2)); look and print(a.stem, f or "whole", flush=True)
        if F: k = min((a.stem for a in F), key=lambda k: (len(H[k]["faults"]), H[k]["off"])); R[l[0]] = dict(H[k], take=k)
    (B / "learn/vo-heard.json").write_text(json.dumps(H, ensure_ascii=False, indent=1)); (B / "learn/vo.json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); print("BROKEN", sum(q["broken"] for q in R.values()))


def level(x, r):  # dB of the sounding parts only, 150 Hz and up, so that pauses and rumble do not count
    from scipy.signal import butter, sosfilt
    y = sosfilt(butter(2, 150, "high", fs=r, output="sos"), x); n = r // 50; e = (y[:len(y) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12; return float(10 * np.log10(e[e > e.max() * 10 ** -2.5].mean()))


def mix():
    R = load(B / "learn/vo.json"); O = B / "learn/vo"; O.mkdir(parents=True, exist_ok=True); film = str(B / "film.mp4"); miss = [l[0] for l in L if l[0] not in R]
    if miss: sys.exit(f"no recording of lines {miss}")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", film], capture_output=True, text=True, check=True).stdout); n = int(dur * SR); v = np.zeros(n, "float32"); g = np.ones(int(dur * 100) + 1, "float32")
    orig = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", film, "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout, np.int16); cut = [orig[int(l[2] * 16000):int(l[3] * 16000)] / 32768 for l in L]; want = min(max(float(np.median([level(c, 16000) for c in cut if len(c) > 3200])), -30), -16); end = 0.; rep = {}
    for i, l in enumerate(L):
        x, r = sf.read(B / "out/vo_cut" / f"{R[l[0]]['take']}.wav", dtype="float32"); at = max(l[2] + LEAD, end + .08); room = (L[i + 1][2] + LEAD if i + 1 < len(L) else dur) - at - .08; q = len(x) / r; fast = min(max(q / max(room, .3), 1.), MOST)
        x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(r), "-ac", "1", "-i", "-", "-af", (f"atempo={fast:.3f}," if fast > 1.01 else "") + f"aresample={SR}", "-f", "f32le", "-"], input=x.tobytes(), capture_output=True, check=True).stdout, np.float32); x = x * 10 ** ((want - level(x, SR)) / 20); a = int(at * SR); x = x[:max(n - a, 0)]; v[a:a + len(x)] += x; end = at + len(x) / SR
        g[int(max(l[2] - .05, 0) * 100):int(max(end, min(l[3], end + 1)) * 100) + 1] = 10 ** (DUCK / 20); rep[l[0]] = dict(at=round(at, 2), late=round(at - l[2] - LEAD, 2), faster=round(fast, 2), cut=round(max(0, at + q / fast - dur), 2), broken=R[l[0]]["broken"], heard=R[l[0]]["heard"])
    low = np.flatnonzero(g < 1); [g.__setitem__(slice(a, b), g[a]) for a, b in zip(low, low[1:]) if 1 < b - a < 120]  # gaps under 1.2 s: the film does not jump up and down
    k = np.hanning(41); g = np.convolve(np.pad(g, 20, mode="edge"), k / k.sum(), "valid")
    sf.write(O / "gain.wav", np.interp(np.arange(int(dur * 1000)) / 10, np.arange(len(g)), g).astype("float32"), 1000, subtype="PCM_16"); sf.write(O / "voice.wav", np.clip(v, -1, 1), SR, subtype="PCM_16"); (O / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(len(L), "lines; faster than 1.15:", [k for k, q in rep.items() if q["faster"] > 1.15], "| late over .5 s:", [k for k, q in rep.items() if q["late"] > .5], "| broken words:", [k for k, q in rep.items() if q["broken"]])


if __name__ == "__main__": f = globals()[sys.argv[1]]; f(int(sys.argv[3])) if len(sys.argv) > 3 else f()
