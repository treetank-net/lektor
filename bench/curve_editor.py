"""Hand editor for the melody and the lengths of finished clips: drag the curve, hear the result, everything is saved.
  venv/od/bin/python bench/curve_editor.py BENCH PORT     (then http://127.0.0.1:PORT)
The page shows straight lines between draggable points. A clip is changed only by the difference between the edited and the first
lines, so an untouched clip stays exactly as it was and the fine detail of the voice is kept. Output: learn/owner/curves/."""
import ast
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
B, PORT = Path(sys.argv[1]).expanduser(), int(sys.argv[2])
import parselmouth  # noqa: E402
from abs_loop import analyse, dur_points, resynth_full, track, words_of  # noqa: E402

O = B / "learn/owner/curves"
O.mkdir(parents=True, exist_ok=True)
CLIPS = {5: "xvb/pick/0005-own", 6: "xvd/vc-out/0006-own-3", 7: "xvd/vc-out/0007-own-4", 10: "xvc/pick/0010-n2", 20: "xve/vc-out/0020-b-5",
         27: "xvd/vc-out/0027-as32-5", 32: "xvb/pick/0032-own", 38: "v2/pick/0038", 42: "xvd/vc-out/0042-own-4", 48: "xvc/pick/0048-n1",
         52: "xvd/vc-out/0052-own-8", 54: "xvb/pick/0054-own", 57: "xvb/pick/0057-own", 59: "xvd/vc-out/0059-own-5"}
TEXT = {int(e.elts[0].value): e.elts[5].value for n in ast.parse((HERE / "scene_full.py").read_text()).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "T" for e in n.value.elts}
LOCK, VCLOCK, MEM, TAKES = threading.Lock(), threading.Lock(), {}, {}
WHO = {i: "S0" if i in (5, 6, 10, 20, 38, 48) else "S1" for i in CLIPS}
VMAX = 2.2  # a vowel is stretched at most this much before the consonants take part


def takes(i):
    """Clips of this line to choose from: the one picked first, then every other X-Voice take. -> [(clip, text)]"""
    if i not in TAKES:
        out, n = [(CLIPS[i], TEXT[i])], len(words_of(TEXT[i]))
        for d in ("one", "xvd", "xvc", "xvb", "xve", "full3", "full2", "full"):
            f = B / f"learn/{d}/vc-in/manifest.json"
            for x in json.loads(f.read_text())["items"] if f.exists() else []:
                c = f"{d}/vc-out/{x['out'][:-4]}"
                if x["out"].startswith(f"{i:04d}-") and (B / f"learn/{c}.wav").exists() and len(words_of(x["text"])) <= 1.5 * n and c != CLIPS[i]:
                    out.append((c, x["text"]))
        TAKES[i] = out
    return TAKES[i]


def parts(s, k):
    """Pieces of a segment and their new lengths -> [(from, to, length)]. k = factor, or seconds for an added pause. curve_editor.html has the same rule."""
    a, b = s["a"], s["b"]
    if s.get("p"):
        return [(a, a, k)]
    if not s["s"] or k <= 1 or s["v"][1] - s["v"][0] < 0.02:
        return [(a, b, (b - a) * k)]
    v0, v1 = max(a, s["v"][0]), min(b, s["v"][1])
    V, rest = v1 - v0, b - a - (v1 - v0)
    want = (b - a) * k - rest  # the vowel takes the whole change, a consonant stays as spoken
    kc = 1.0
    if want > VMAX * V and rest > 0.01:
        want = VMAX * V
        kc = ((b - a) * k - want) / rest
    return [(a, v0, (v0 - a) * kc), (v0, v1, want), (v1, b, (b - v1) * kc)]


def semis(hz, med):
    st = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1) / med), np.nan)
    st[np.abs(st) > 14] = np.nan
    for a, b in runs(st):  # a short piece an octave off is a tracker's slip; edits are relative, so this only fixes the picture
        m = np.median(st[a:b])
        if b - a < 12 and abs(m) > 9:
            st[a:b] -= 12 * np.sign(m)
    for a, b in runs(st):  # single wild frames out
        st[a:b] = [np.median(st[max(a, i - 2):min(b, i + 3)]) for i in range(a, b)]
    return st


def weight(snd, t, near=0.15, fade=14.0):
    """How much each moment carries the melody, 0-1: loudness against the loudest moment within +-0.15 s. A consonant
    closure between two vowels is quiet, so its pitch is measured but hardly heard; a whole quiet word keeps its weight."""
    it = snd.to_intensity(minimum_pitch=100, time_step=0.01)
    db = np.nan_to_num(np.array([it.get_value(x) or -100 for x in t], dtype=float), nan=-100.0)
    top = np.array([db[np.abs(t - x) <= near].max() for x in t])
    return np.clip(1 + (db - top) / fade, 0, 1)


def runs(st):
    v = np.r_[False, np.isfinite(st), False].astype(int)
    return list(zip(np.where(np.diff(v) == 1)[0], np.where(np.diff(v) == -1)[0]))


def simplify(t, y, eps=0.9):
    """Fewest points whose straight lines stay within eps semitones of the curve."""
    keep, todo = {0, len(t) - 1}, [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = np.abs(y[a:b + 1] - np.interp(t[a:b + 1], [t[a], t[b]], [y[a], y[b]]))
        k = int(d.argmax())
        if d[k] > eps:
            keep.add(a + k)
            todo += [(a, a + k), (a + k, b)]
    return sorted(keep)


def line(i, clip=None):
    """Curve, first points and syllables of a clip (computed once)."""
    clip = clip or CLIPS[i]
    if (i, clip) in MEM:
        return MEM[i, clip]
    text = dict(takes(i))[clip]
    snd = parselmouth.Sound(str(B / f"learn/{clip}.wav")).convert_to_mono()
    a = analyse(snd, " ".join(words_of(text)))
    st, t = semis(a["hz"], a["med_hz"]), a["t"]
    pts = []
    for p, q in runs(st):
        if q - p >= 4:
            pts += [[round(float(t[p + k]), 3), round(float(st[p + k]), 2)] for k in simplify(t[p:q], st[p:q])]
    segs, at, w = [], 0.0, 0
    for s in a["syl"]:
        if s["t0"] - at > 0.02:
            segs.append({"a": at, "b": s["t0"], "s": ""})
        else:
            s = {**s, "t0": at}
            if s["w"] != w:  # two words run together: a place where a pause can be added
                segs.append({"a": at, "b": at, "s": "", "p": True})
        w = s["w"]
        segs.append({"a": s["t0"], "b": s["t1"], "s": s["syl"], "v": [s["n0"], s["n1"]], "acc": s["from_end"] == 1})
        at = s["t1"]
    if snd.xmax - at > 0.005:
        segs.append({"a": at, "b": snd.xmax, "s": ""})
    segs = [{**s, "a": round(float(s["a"]), 3), "b": round(float(s["b"]), 3)} for s in segs]
    en = parselmouth.Sound(str(B / f"listen/rezyser/{i:04d}-0-oryginal.wav")).convert_to_mono()
    et, eh, _ = track(en)
    est = semis(eh, float(np.median(eh[eh > 0])))
    ok = np.where(np.isfinite(est))[0]
    e0, e1 = et[ok[0]], et[ok[-1]]
    fin = lambda y: [None if not np.isfinite(v) else round(float(v), 2) for v in y]
    MEM[i, clip] = {"snd": snd, "pub": {"id": i, "clip": clip, "text": text, "med": a["med_hz"], "dur": round(snd.xmax, 3), "t": [round(float(x), 3) for x in t],
                                        "st": fin(st), "w": [round(float(x), 2) for x in weight(snd, t)], "pts": pts, "segs": segs, "takes": [c for c, _ in takes(i)],
                                        "actor": [[round(float((x - e0) / (e1 - e0)), 4), v] for x, v in zip(et, fin(est)) if e0 <= x <= e1]}}
    return MEM[i, clip]


def full(fac, segs):
    """Edits saved before pauses could be added have no entry for them."""
    if len(fac) == sum(not s.get("p") for s in segs) != len(segs):
        q = iter(fac)
        return [0 if s.get("p") else next(q) for s in segs]
    return fac


def render(i, pts, fac, clip=None):
    L = line(i, clip)
    p0, segs = np.array(L["pub"]["pts"]), L["pub"]["segs"]
    pts, fac = np.array(sorted(pts), float), full(fac, segs)
    if len(fac) != len(segs) or len(pts) < 1:
        raise ValueError("bad edit")
    fac = [float(np.clip(f, 0, 2) if s.get("p") else np.clip(f, 0.05, 8 if not s["s"] else 4)) for f, s in zip(fac, segs)]
    long = [(s, f) for s, f in zip(segs, fac) if not s.get("p")]
    same = pts.shape == p0.shape and np.abs(pts - p0).max() < 1e-6
    snd = L["snd"]
    pp = [q for s, f in long for q in parts(s, f) if q[1] - q[0] > 1e-4]
    if not same or any(abs(f - 1) >= 1e-3 for _, f in long):
        d = lambda t: np.interp(t, pts[:, 0], pts[:, 1]) - np.interp(t, p0[:, 0], p0[:, 1])
        dp = dur_points([(a, b, n / (b - a)) for a, b, n in pp]) if any(abs(f - 1) >= 1e-3 for _, f in long) else None
        snd = resynth_full(snd, lambda t, old: float(np.clip(old * 2 ** (d(t) / 12), 60, 800)), dp)
    add = [(s["a"], f) for s, f in zip(segs, fac) if s.get("p") and f > 0.004]
    if add:
        sr, x, out, at = snd.sampling_frequency, snd.values[0].copy(), [], 0
        for t, f in add:
            o = sum(n for a, b, n in pp if b <= t + 1e-6)
            e = lambda q: np.mean(x[max(0, q - int(0.004 * sr)):q + int(0.004 * sr)] ** 2)
            q = min(range(int((o - 0.03) * sr), int((o + 0.03) * sr), int(0.002 * sr)), key=e)  # quietest spot near the word edge
            q = int(np.clip(q, at + 1, len(x) - 1))
            m = min(int(0.012 * sr), q - at, len(x) - q)
            x[q - m:q] *= np.linspace(1, 0, m)
            x[q:q + m] *= np.linspace(0, 1, m)
            out += [x[at:q], np.zeros(int(f * sr))]
            at = q
        snd = parselmouth.Sound(np.concatenate(out + [x[at:]]), sr)
    return snd


class Fresh:
    """The voice changer, kept loaded: makes the sound anew from an edited clip, melody and lengths stay."""
    p = None

    def run(self, i, src, out):
        import subprocess
        with VCLOCK:
            if self.p is None or self.p.poll() is not None:
                self.p = subprocess.Popen([str(B / "venv/cbx/bin/python"), str(HERE / "vc_worker.py"), str(B / "learn/even/vc-in/ref")], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self.p.stdin.write(json.dumps({"src": str(src), "out": str(out), "who": WHO[i]}) + "\n")
            self.p.stdin.flush()
            for ln in self.p.stdout:
                if ln.startswith("OK"):
                    return
                if ln.startswith("BAD"):
                    raise RuntimeError(ln.strip())
            raise RuntimeError("voice changer stopped")


FRESH = Fresh()


def last(i, clip=None):
    """The newest edit of a line, or of one of its clips."""
    f = O / f"{i:04d}.jsonl"
    R = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    R = [x for x in R if clip in (None, x["clip"])]
    return R[-1] if R else None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def out(self, data, kind="application/json", code=200):
        data = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0].strip("/").split("/")
        if p == [""]:
            return self.out((HERE / "curve_editor.html").read_bytes(), "text/html; charset=utf-8")
        if p == ["lines"]:
            return self.out([{"id": i, "text": TEXT[i], "ok": bool((last(i) or {}).get("good"))} for i in CLIPS])
        if len(p) == 2 and p[1].isdigit() and int(p[1]) in CLIPS:
            i = int(p[1])
            if p[0] == "line":
                n = parse_qs(urlparse(self.path).query).get("take", [""])[0]
                T_, v = [c for c, _ in takes(i)], last(i)
                clip = T_[int(n)] if n.isdigit() and int(n) < len(T_) else v["clip"] if v and v["clip"] in T_ else T_[0]
                with LOCK:
                    L, v = line(i, clip)["pub"], last(i, clip)
                    return self.out({**L, "last": {**v, "fac": full(v["fac"], L["segs"])} if v else None})
            if p[0] == "actor":
                return self.out((B / f"listen/rezyser/{i:04d}-0-oryginal.wav").read_bytes(), "audio/wav")
        self.out({"error": "not found"}, code=404)

    def do_POST(self):
        try:
            q = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10 ** 6)))
            i = int(q["id"])
            assert i in CLIPS
            clip = q.get("clip") or CLIPS[i]
            assert clip in dict(takes(i))
            if self.path == "/fresh":
                a, b = O / f"tmp-{i:04d}-in.wav", O / f"{i:04d}-fresh.wav"
                with LOCK:
                    render(i, q["pts"], q["fac"], clip).save(str(a), "WAV")
                FRESH.run(i, a, b)
                return self.out(b.read_bytes(), "audio/wav")
            with LOCK:
                if self.path == "/render":
                    f = O / f"tmp-{i:04d}.wav"
                    render(i, q["pts"], q["fac"], clip).save(str(f), "WAV")
                    return self.out(f.read_bytes(), "audio/wav")
                if self.path == "/save":
                    good = bool(q.get("good"))
                    r = {"time": time.strftime("%F %T"), "clip": clip, "pts": q["pts"], "fac": q["fac"], "note": str(q.get("note", ""))[:2000], "good": good}
                    with open(O / f"{i:04d}.jsonl", "a") as g:  # every version stays
                        g.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if good:
                        render(i, q["pts"], q["fac"], clip).save(str(O / f"{i:04d}-good.wav"), "WAV")
                    return self.out({"ok": True})
            self.out({"error": "not found"}, code=404)
        except Exception as e:  # noqa: BLE001
            self.out({"error": str(e)}, code=400)


if __name__ == "__main__":
    def warm():  # the first look at a line is slow, so do them all ahead
        for i in CLIPS:
            with LOCK:
                line(i, (last(i) or {}).get("clip"))
        print("all lines ready", flush=True)
    threading.Thread(target=warm, daemon=True).start()
    print(f"http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
