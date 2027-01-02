"""Fast mode: a narrator read over the film in one process, without separation, an LLM, a card or judging (notes/fast-mode.md).
Usage (venv/od; Piper itself runs beside it, venv/piper): fast.py PROJECT OUT.mkv [--plain] [--check=ROUNDS]
PROJECT: film.mp4, subs.srt (Polish), project.json (optional: voices.all = a Piper voice .onnx, or edge:NAME, e.g. edge:pl-PL-MarekNeural, which sends the text to Microsoft; melody = own: the voice keeps its own; lang = language of the film). Writes lines.json, learn/vo/{voice,gain}.wav and learn/fast.json (every line: what was read from the actor, what was done).
From the actor: loudness of the line against the lines around it, made bigger (4 dB were not heard, the owner, 2027-01-02), its height against his own usual (lines with a similar voice print; where it cannot be read, the loudness lifts or lowers our voice instead), and how far the voice moves (x .7 to 1.6). Piper's own jumps in height between lines are mostly taken back. From the text: a yes/no question rises at its end, a statement falls.
--check=1 (preset fast): the finished lines are listened to by speech recognition and the broken ones said again; without it (fastest) the voice is put in and that is all.
--plain: Piper as it is, only at the right moment and tempo. The sound of the mix is that of voiceover.py and `fit_over` in `lektor`."""
import json, os, re, subprocess, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; BASE = Path(os.environ.get("LEKTOR_BASE", "~/.cache/lektor-bench")).expanduser(); sys.path[:0] = [str(HERE)]; sys.path.append(str(HERE.parent / "proto"))
import direction, melody_lay, subtitles, voice_tools as vt
DB, RANGE, SURE, AWAY, GAP, NEAR = 4., (.7, 1.6), .3, 4., .16, 10  # dB under the usual which (with no voice) mean nobody speaks, limits of the movement, least share of voiced frames to trust it, most semitones away from Piper, pause between sentences, lines on each side which make "the usual"
MORE, LOUD, LIFT, HIGH, HOME, PART, LIKE = 1.6, 7., .5, 5., .7, .6, 10.  # the actor's difference in dB is made this many times bigger, at most so many dB; semitones for each dB of it, at most so many; share of Piper's own jump in height (a short line comes out 3-4 st too high) which is taken back; part of the actor's distance from HIS OWN usual height which is taken over (good cloned voices took .39 to .54 by themselves, melody_level_look.py clones; .45 was "better, but still needs work", the owner), how sharply "the same voice" is judged (fast_who.py)
OVER = .35  # s, how far a crowded line may push the next one
SPACE, DOUBT = 12800, .07  # samples of silence (16 kHz) between lines heard together; share of wrong letters from which a line is heard alone
RISE, FALL, TAIL, END = 4., -2., .3, 7.  # semitones over the last TAIL seconds of voice, and the most which is added there
st = lambda hz: 12 * np.log2(np.asarray(hz, float)); spread = lambda s: float(np.percentile(s, 90) - np.percentile(s, 10))


def tools(B):  # voiceover.py reads its project when it is imported
    old, sys.argv = sys.argv, ["x", "x", str(B)]; (B / "lines.json").exists() or (B / "lines.json").write_text("[]")
    try: import voiceover
    finally: sys.argv = old
    return voiceover


def sound(film):
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout, np.int16).astype("float32") / 32768


def speech(x):  # [(from, to)] where somebody speaks
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return [(q["start"] / 16000, q["end"] / 16000) for q in get_speech_timestamps(x, VadOptions(min_silence_duration_ms=200))]


def lay(C, S):  # one shift for the whole file -> cues with the share of speech the detector found under each, shift
    if not S: return C, (0., 1., 0.)
    q = subtitles.shift(C, [("", a, b, 1.) for a, b in S]); C = [dict(c, a=max(c["a"] * q[1] + q[2], 0.), b=c["b"] * q[1] + q[2]) for c in C]; C = [c for c in C if c["b"] > .2]
    for c in C: c["speech"] = round(sum(max(0., min(b, c["b"]) - max(a, c["a"])) for a, b in S) / max(c["b"] - c["a"], .1), 2)
    return C, q


def read(x):  # the actor's line, 16 kHz -> share of voiced frames, height (st), movement (st), height and loudness (dB) of every voiced moment
    if len(x) < 6400: return 0., None, None, None, None
    q = vt.Sound(np.asarray(x, float), 16000.).to_pitch_ac(time_step=.01, pitch_floor=70., pitch_ceiling=500.); f = q.selected_array["frequency"]; v = f[f > 0]
    if len(v) < 10: return 0., None, None, None, None
    e = np.convolve(np.asarray(x, float) ** 2, np.ones(480) / 480, "same")[np.clip((np.array(q.xs())[f > 0] * 16000).astype(int), 0, len(x) - 1)]; return len(v) / len(f), float(np.median(st(v))), spread(st(v)), st(v), 10 * np.log10(e + 1e-9)


def usual(V, i): N = [v for v in V[max(i - NEAR, 0):i + NEAR + 1] if v is not None]; return float(np.median(N)) if N else 0.


class Piper:
    def __init__(s, model):
        py = BASE / "venv/piper/bin/python"
        if not py.exists() or not Path(model).exists(): sys.exit(f"no Piper or no voice {model}: lektor install piper")
        s.p = subprocess.Popen([str(py), str(HERE / "piper_say.py"), str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); s.rate = .065  # seconds a letter, learned on the way
    def sound(s, text, scale):
        s.p.stdin.write((json.dumps(dict(text=text, scale=scale)) + "\n").encode()); s.p.stdin.flush(); h = s.p.stdout.read(8)
        if len(h) < 8: sys.exit("Piper stopped")
        r, n = np.frombuffer(h, "<u4"); return np.frombuffer(s.p.stdout.read(int(n) * 2), "<i2").astype("float32") / 32768, int(r)
    def say(s, text, scale=1.):  # -> sentences [(sound without silence around it, kind)], rate
        out = []; r = 22050
        for d, t in zip(direction.plain(text), direction.split(text)):
            x, r = s.sound(t, scale)
            if not len(x): continue
            e = np.flatnonzero(abs(x) > .02 * abs(x).max()); k = d["kind"] if re.search(r"[.?!]\W*$", t) else "open"
            if len(e): out.append((x[max(e[0] - r // 100, 0):e[-1] + r // 25].astype("float32"), k))  # .04 s after the last sound: a soft consonant is under the limit
        return out, r


class Edge(Piper):  # the same, from Microsoft's service: every sentence of the film is fetched first, several at a time
    def __init__(s, name, texts):
        import hashlib; s.rate, s.name, s.O = .065, name, BASE / "learn/edge"; s.key = lambda t: hashlib.sha1(f"{name}|{t}".encode()).hexdigest()[:16] + ".mp3"; py = BASE / "venv/edge/bin/python"
        if not py.exists(): sys.exit("no Edge: venv/edge is missing")
        if subprocess.run([str(py), str(HERE / "edge_say.py"), name, str(s.O)], input=json.dumps({s.key(q): q for t in texts for q in direction.split(t)}), text=True).returncode: sys.exit("Edge did not give every sentence")
    def sound(s, text, scale): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(s.O / s.key(text)), "-ac", "1", "-ar", "22050", "-f", "s16le", "-"], capture_output=True, check=True).stdout, "<i2").astype("float32") / 32768, 22050


def prints(cut):  # voice prints, so that a line is compared with lines of the same person, though nobody knows who that is
    import sherpa_onnx
    m = BASE / "src/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
    if not m.exists(): print("   no voice-print model: height follows loudness only"); return None
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(m), num_threads=min(len(os.sched_getaffinity(0)), 4))); E = []
    for k in cut:
        if len(k) < 7200: E.append(None); continue
        s = ex.create_stream(); s.accept_waveform(16000, k); s.input_finished(); e = np.array(ex.compute(s)); E.append(e / np.linalg.norm(e))
    return E


def apart(H, E):  # height of every line against the usual height of that voice, st; None = not known
    I = [i for i in range(len(H)) if H[i] is not None and E[i] is not None]; out = [None] * len(H)
    if len(I) < 6: return out
    X = np.array([E[i] for i in I]); h = np.array([H[i] for i in I]); C = np.exp(LIKE * (X @ X.T - 1)); np.fill_diagonal(C, 0); o = np.argsort(h)
    for n, i in enumerate(I): c = np.cumsum(C[n][o]); d = h[n] - h[o][np.searchsorted(c, c[-1] / 2)]; out[i] = float(d) if abs(d) < 12 else None  # an octave away: the reading slipped
    m = np.median([v for v in out if v is not None] or [0.]); return [None if v is None else v - float(m) for v in out]


def inside(P, a):  # sentences of one subtitle: how much higher (st) and louder (dB) the actor says each than the whole. Languages differ in words, so the sentences are laid on his speech by their share of the length
    if len(P) < 2 or a[3] is None or a[0] < SURE: return [(0., 0.)] * len(P)
    c = np.cumsum([0] + [len(x) for x, _ in P]) / sum(len(x) for x, _ in P); n = len(a[3]); out = []
    for u, v in zip(c, c[1:]): k = slice(int(u * n), int(v * n)); out.append((float(np.clip(np.median(a[3][k]) - a[1], -8, 8)), float(np.clip(np.median(a[4][k]) - np.median(a[4]), -5, 5))) if v * n - u * n >= 20 else (0., 0.))
    return out


def curves(P, a):  # the actor's own curve under each sentence, laid as in `inside`
    if a[3] is None or a[0] < SURE: return [None] * len(P)
    c = np.cumsum([0] + [len(x) for x, _ in P]) / sum(len(x) for x, _ in P); n = len(a[3]); return [melody_lay.curve(a[3][int(u * n):int(v * n)]) for u, v in zip(c, c[1:])]


def height(P, r):  # median height of a line in st, None = no voice
    f = vt.Sound(np.concatenate([x for x, _ in P]).astype(float), float(r)).to_pitch_ac(time_step=.01, pitch_floor=70., pitch_ceiling=500.).selected_array["frequency"]; f = f[f > 0]
    return float(np.median(st(f))) if len(f) > 9 else None


def length(P, r): return sum(len(x) for x, _ in P) / r + GAP * (len(P) - 1)


def shape(P, r, tempo=1., move=None, up=0., ends=True, home=None, each=None, songs=None):  # sentences -> one line. tempo: over 1 = faster; move = the actor's movement in st (None = Piper's own); up = semitones higher; home = the usual height of this voice in st; each = (semitones, dB) more for every sentence; songs = a living person's melody for every sentence (melody_lay.choose), which then replaces Piper's own, its range and its ending
    out = []
    for n, (x, kind) in enumerate(P):
        if tempo > 1.01 or ends or up or move:
            m = vt.Manipulation(vt.Sound(np.asarray(x, float), float(r)), .01, 70., 500.)
            if tempo > 1.01: m.duration = vt.DurationTier([0.], [1 / tempo])
            if (ends or up or move) and len(m.pitch.v) > 9:
                t, s0 = np.array(m.pitch.t), st(m.pitch.v); mid = np.median(s0); s = mid + (s0 - mid) * (np.clip(move / max(spread(s0), 1.), *RANGE) if move else 1.); s = np.clip(s, s0 - AWAY, s0 + AWAY); g = melody_lay.lay(melody_lay.syllables(x, r, t, m.pitch.v), songs[n][1], t) if songs and songs[n] else None; s = s if g is None else s0 + g; w = np.clip((t - t[-1] + TAIL) / TAIL, 0, 1)
                if g is None and ends and (w > 0).sum() > 5:
                    d = np.median(s[-3:]) - np.median(s[w > 0][:3]); want = max(RISE - d, 0) if kind == "ask" else min(FALL - d, 0) if kind in ("say", "wh", "order") else 0.; s = s + np.clip(want, -END, END) * w
                m.pitch = vt.PitchTier(t, 2 ** ((s + up + (each[n][0] if each else 0.) + (HOME * (home - mid) if home is not None else 0.)) / 12))
            x = m.resynthesis().values[0].astype("float32")
        if each: x = x * 10 ** (each[n][1] / 20)
        out += [x] if not n else [np.zeros(int(GAP * r), "float32"), x]
    return np.concatenate(out)


def listen(Y, r, T, packed=False):  # finished lines -> [(what is broken, share of letters wrong)], quick_take.faults. packed: several lines in one window of 30 s, which the recogniser counts whole anyway; only the doubtful ones are then heard alone
    import io, heard, soundfile as sf; from concurrent.futures import ThreadPoolExecutor; from quick_take import faults; from scipy.signal import resample_poly
    n = max(min(len(os.sched_getaffinity(0)), 12) // 4, 1)
    if not heard.M: from faster_whisper import WhisperModel; heard.M.append(WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4, num_workers=n, local_files_only=True)); heard.digits(heard.M[0])
    def one(q): f = io.BytesIO(); sf.write(f, q[0], r, format="WAV"); f.seek(0); return faults(q[0], q[0], r, q[1], f)
    def pack(I):
        x, at = [np.zeros(4000, "float32")], []; n = 4000
        for i in I: y = resample_poly(Y[i], 16000, r).astype("float32"); at.append((n / 16000, (n + len(y)) / 16000)); x += [y, np.zeros(SPACE, "float32")]; n += len(y) + SPACE
        g, _ = heard.M[0].transcribe(np.concatenate(x), language="pl", beam_size=1, condition_on_previous_text=False, temperature=0., word_timestamps=True, suppress_tokens=[-1] + heard.digits(heard.M[0])); W = [w for q in g for w in q.words]; out = []
        for i, (a, b) in zip(I, at): t = "".join(w.word for w in W if a - SPACE / 32000 <= (w.start + w.end) / 2 < b + SPACE / 32000); p, q = heard.norm(T[i]), heard.norm(t); out.append((i, heard.dist(p, q) / max(len(p), 1)))
        return out
    Y = [y / max(abs(y).max(), 1e-3) * .8 for y in Y]; F = {}; todo = list(range(len(Y)))
    with ThreadPoolExecutor(n) as W:
        if packed:
            G, n = [[]], 0.
            for i in todo:
                d = len(Y[i]) / r + SPACE / 16000
                if G[-1] and n + d > 29: G.append([]); n = 0.
                G[-1].append(i); n += d
            off = dict(q for g in W.map(pack, G) for q in g); F = {i: (faults(Y[i], Y[i], r, T[i])[0], off[i]) for i in todo}; todo = [i for i in todo if off[i] > DOUBT or F[i][0]]
        F.update(zip(todo, W.map(one, [(Y[i], T[i]) for i in todo])))
    return [F[i] for i in range(len(Y))]


def mend(say, pool, Z, Y, T, rounds):  # preset fast: every finished line is listened to; a broken one is said again and put in with our melody and with the voice's own, the one with the fewest faults goes. Both break words: the voice itself and our melody (2027-01-02). Edge says a sentence always the same, so there only the melody is taken off -> lines, [(line, before, after)]
    r = Z[0][1]; F = listen(Y, r, T, True); Y = list(Y); log = {i: [f] for i, f in enumerate(F) if f[0]}; again = not isinstance(say, Edge)
    for _ in range(rounds):
        bad = [i for i in log if F[i][0]]; N = []
        for i in bad:
            z = Z[i]; P = z[0]
            if again: P = say.say(T[i], z[9])[0]
            if len(P) != len(z[0]): continue
            rest = max(z[2] * length(P, r) / length(z[0], r), 1.) if again else z[2]; N += [(i, (P, r, rest, *z[3:8], songs)) for songs in ([z[8]] if again else []) + ([None] if z[8] and any(z[8]) else [])]
        if not N: break
        X = pool.starmap(shape, [q for _, q in N], 1)
        for (i, _), x, f in zip(N, X, listen(X, r, [T[i] for i, _ in N])):
            if (len(f[0]), f[1]) < (len(F[i][0]), F[i][1]): F[i], Y[i] = f, x
    return Y, [(i, q[0], F[i]) for i, q in log.items()]


def main(B, to, plain=False, rounds=0):
    T = [time.time()]; took = {}
    def step(name): T.append(time.time()); took[name] = round(T[-1] - T[-2], 1); print(f"   {name}: {took[name]} s", flush=True)
    B = Path(B).expanduser(); (B / "project.json").exists() or (B / "project.json").write_text("{}"); conf = json.load(open(B / "project.json")); film = B / "film.mp4"; voice = (conf.get("voices") or {}).get("all") or str(BASE / "models/piper/pl_PL-darkman-medium.onnx")
    from lektor import normalise_rules
    with get_context("fork").Pool(min(len(os.sched_getaffinity(0)), 4)) as pool:  # started before any library has threads of its own
        C, away = subtitles.read(B / "subs.srt"); x = sound(film); dur = len(x) / 16000; step("subtitles and sound")
        S = speech(x); C, shift = lay(C, S); C = [c for c in C if c["a"] < dur - .3]; step("where somebody speaks")
        vo = tools(B); cut = [x[int(c["a"] * 16000):int(c["b"] * 16000)] for c in C]; loud = [vo.level(k, 16000) if len(k) > 3200 and k.any() else None for k in cut]; A = pool.map_async(read, cut, 4); E = None if plain else prints(cut); A = A.get()
        mute = [i for i, c in enumerate(C) if loud[i] is not None and len(cut[i]) >= 6400 and A[i][0] < .03 and c.get("speech", 1.) < .6 and loud[i] < usual(loud, i) - DB]  # audio description: no voice, quiet, and the detector only caught the edge of a neighbour. All three: the detector alone missed two real lines of 56, a whisper has no voice
        if len(mute) > len(C) / 3: print(f"WARNING: nobody seems to speak under {len(mute)} of {len(C)} subtitles: are they of this film? All are read"); mute = []
        none = [C[i] for i in mute]; C, loud, A, E = (V and [q for i, q in enumerate(V) if i not in mute] for V in (C, loud, A, E)); high = [a[1] if a[0] >= SURE else None for a in A]; high = apart(high, E) if E else [None] * len(A)
        print(f"   {len(C)} lines; shift {shift[2]:+.2f} s, rate {shift[1]:.4f}, agreement {shift[0]:.2f}; nobody speaks: {[c['text'] for c in none]}; sounds and description: {len(away)}")
        if not C: sys.exit("no subtitles to read")
        (B / "lines.json").write_text(json.dumps([[str(i), "N", round(c["a"], 2), round(c["b"], 2), "", c["text"]] for i, c in enumerate(C)], ensure_ascii=False, indent=1)); want = min(max(float(np.median([v for v in loud if v is not None] or [-23.])), -30), -16); step("reading the actors")
        edge = voice.startswith("edge:"); say = Edge(voice[5:], [normalise_rules(c["text"]) for c in C]) if edge else Piper(Path(voice.removeprefix("piper:")).expanduser()); step("voice loaded"); end = 0.; J = []; R = []; Q = [] if plain or conf.get("melody") == "own" else melody_lay.load(); used = []
        for i, c in enumerate(C):
            t = normalise_rules(c["text"]); at = max(c["a"] + vo.LEAD, end + .08); room = max((C[i + 1]["a"] + vo.LEAD if i + 1 < len(C) else dur) - at - .08, .3); need = [max(say.rate * len(normalise_rules(C[j]["text"])), .3) if j < len(C) else 0. for j in (i, i + 1)]
            if need[0] > room: free = min(at - max(c["a"], end + .08), need[0] - room); at -= max(free, 0); room += max(free, 0)  # a crowded line: begin with the actor, not .2 s after
            if need[0] > room and i + 2 < len(C): room += min(max(C[i + 2]["a"] - C[i + 1]["a"] - .1 - need[1], 0), OVER, need[0] - room)  # and end a little into the next one, if that has time to spare
            first = 1. if edge else min(max(say.rate * len(t) / room, 1.), vo.MOST); P, r = say.say(t, 1 / first); sec = length(P, r)
            if not P: R.append(None); continue
            say.rate += .2 * (sec * first / len(t) - say.rate); rest = min(max(sec / room, 1.), max(vo.MOST / first, 1.)); end = at + sec / rest; a = A[i]
            d = 0. if plain or loud[i] is None else loud[i] - usual(loud, i); up = 0. if plain else float(np.clip(np.clip(d * LIFT, -3, 3) if high[i] is None else high[i] * PART, -HIGH, HIGH)); each = None if plain else melody_lay.again(t, [(PART * u, v) for u, v in inside(P, a)]); J.append((P, r, rest, a[2] if a[0] >= SURE and not plain else None, up, not plain, each, songs := melody_lay.choose(Q, t, curves(P, a), used), 1 / first)); R.append(dict(line=i, text=c["text"], said=t, at=round(at, 2), late=round(at - c["a"] - vo.LEAD, 2), faster=round(first * rest, 2), db=round(float(np.clip(d * MORE, -LOUD, LOUD)), 1), up=round(up, 1), each=each and [[round(float(w), 1) for w in e] for e in each], voiced=round(a[0], 2), range=a[2] and round(a[2], 1), height=None if high[i] is None else round(high[i], 1), speech=c.get("speech"), kinds=[k for _, k in P], songs=[q and q[2] for q in songs]))
        R = [q for q in R if q]; step("Piper"); H = [] if plain else [h for h in pool.starmap(height, [q[:2] for q in J[::len(J) // 60 + 1]], 2) if h is not None]; home = float(np.median(H)) if H else None; Z = [q[:6] + (home, q[6], q[7]) for q in J]; Y = pool.starmap(shape, Z, 2); step("melody and tempo"); mended = []
        if rounds and Z: Y, mended = mend(say, pool, [z + (q[8],) for z, q in zip(Z, J)], Y, [q["said"] for q in R], rounds); step("words checked"); [R[i].update(broken=[a[0], b[0]]) for i, a, b in mended]; print(f"   broken: {len(mended)}, still broken: {[(R[i]['line'], *b[0]) for i, _, b in mended if b[0]]}")
    v = np.zeros(int(dur * r) + 1, "float32"); g = np.ones(int(dur * 100) + 1, "float32"); O = B / "learn/vo"; O.mkdir(parents=True, exist_ok=True); import soundfile as sf
    for y, q in zip(Y, R):
        k = min(10 ** ((want + q["db"] - vo.level(y, r)) / 20), .95 / max(abs(y).max(), 1e-3)); a = int(q["at"] * r); y = (y * k)[:max(len(v) - a, 0)]; v[a:a + len(y)] += y; c = C[q["line"]]; end = q["at"] + len(y) / r; g[int(max(c["a"] - .05, 0) * 100):int(max(end, min(c["b"], end + 1)) * 100) + 1] = 10 ** (vo.DUCK / 20)
    low = np.flatnonzero(g < 1); [g.__setitem__(slice(a, b), g[a]) for a, b in zip(low, low[1:]) if 1 < b - a < 120]; k = np.hanning(41); g = np.convolve(np.pad(g, 20, mode="edge"), k / k.sum(), "valid")  # as in voiceover.mix
    sf.write(O / "gain.wav", np.interp(np.arange(int(dur * 1000)) / 10, np.arange(len(g)), g).astype("float32"), 1000, subtype="PCM_16"); sf.write(O / "voice.wav", np.clip(v, -1, 1), r, subtype="PCM_16")
    f = "[0:a:0]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo[f];[2:a]aresample=48000,aformat=sample_fmts=fltp,pan=stereo|c0=c0|c1=c0[g];[f][g]amultiply[q];[1:a]aresample=48000,aformat=sample_fmts=fltp,pan=stereo|c0=c0|c1=c0[v];[q][v]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=.95:level=0[m]"; l = conf.get("lang", "en"); l = dict(en="eng", de="ger", fr="fre", es="spa", it="ita", ru="rus", cs="cze").get(l, l)  # as in `fit_over`
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(film), "-i", str(O / "voice.wav"), "-i", str(O / "gain.wav"), "-filter_complex", f, "-map", "0:v", "-map", "[m]", "-map", "0:a:0", "-c:v", "copy", "-c:a:0", "aac", "-b:a:0", "192k", "-c:a:1", "copy", "-metadata:s:a:0", "language=pol", "-metadata:s:a:0", "title=Lektor", "-metadata:s:a:1", f"language={l}", "-disposition:a:0", "default", "-disposition:a:1", "0", str(to)], check=True); step("mix")
    total = round(T[-1] - T[0], 1); (B / "learn/fast.json").write_text(json.dumps(dict(plain=plain, seconds=took, total=total, film=round(dur, 1), shift=shift, left_out=[c["text"] for c in none], lines=R), ensure_ascii=False, indent=1))
    print(len(R), "lines; faster than 1.15:", [q["line"] for q in R if q["faster"] > 1.15], "| late over .5 s:", [q["line"] for q in R if q["late"] > .5]); print(f"ready: {to}, {total} s for {dur:.0f} s of film ({total / dur * 60:.0f} s a minute)")


if __name__ == "__main__": A = [a for a in sys.argv[1:] if not a.startswith("--")]; main(A[0], A[1], "--plain" in sys.argv, next((int(a[8:]) for a in sys.argv if a.startswith("--check=")), 0))
