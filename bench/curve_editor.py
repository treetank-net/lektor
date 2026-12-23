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
LOCK, MEM = threading.Lock(), {}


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


def line(i):
    """Curve, first points and syllables of a clip (computed once)."""
    if i in MEM:
        return MEM[i]
    snd = parselmouth.Sound(str(B / f"learn/{CLIPS[i]}.wav")).convert_to_mono()
    a = analyse(snd, " ".join(words_of(TEXT[i])))
    st, t = semis(a["hz"], a["med_hz"]), a["t"]
    pts = []
    for p, q in runs(st):
        if q - p >= 4:
            pts += [[round(float(t[p + k]), 3), round(float(st[p + k]), 2)] for k in simplify(t[p:q], st[p:q])]
    segs, at = [], 0.0
    for s in a["syl"]:
        if s["t0"] - at > 0.02:
            segs.append({"a": at, "b": s["t0"], "s": ""})
        else:
            s = {**s, "t0": at}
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
    MEM[i] = {"snd": snd, "pub": {"id": i, "text": TEXT[i], "med": a["med_hz"], "dur": round(snd.xmax, 3), "t": [round(float(x), 3) for x in t], "st": fin(st),
                                  "pts": pts, "segs": segs, "actor": [[round(float((x - e0) / (e1 - e0)), 4), v] for x, v in zip(et, fin(est)) if e0 <= x <= e1]}}
    return MEM[i]


def render(i, pts, fac):
    L = line(i)
    p0, segs = np.array(L["pub"]["pts"]), L["pub"]["segs"]
    pts = np.array(sorted(pts), float)
    fac = [float(np.clip(f, 0.05, 4)) for f in fac]
    if len(fac) != len(segs) or len(pts) < 1:
        raise ValueError("bad edit")
    same = pts.shape == p0.shape and np.abs(pts - p0).max() < 1e-6
    if same and all(abs(f - 1) < 1e-3 for f in fac):
        return L["snd"]
    d = lambda t: np.interp(t, pts[:, 0], pts[:, 1]) - np.interp(t, p0[:, 0], p0[:, 1])
    dp = dur_points([(s["a"], s["b"], f) for s, f in zip(segs, fac)]) if any(abs(f - 1) >= 1e-3 for f in fac) else None
    return resynth_full(L["snd"], lambda t, old: float(np.clip(old * 2 ** (d(t) / 12), 60, 800)), dp)


def last(i):
    f = O / f"{i:04d}.jsonl"
    return json.loads(f.read_text().splitlines()[-1]) if f.exists() else None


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
                with LOCK:
                    return self.out({**line(i)["pub"], "last": last(i)})
            if p[0] == "actor":
                return self.out((B / f"listen/rezyser/{i:04d}-0-oryginal.wav").read_bytes(), "audio/wav")
        self.out({"error": "not found"}, code=404)

    def do_POST(self):
        try:
            q = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10 ** 6)))
            i = int(q["id"])
            assert i in CLIPS
            with LOCK:
                if self.path == "/render":
                    f = O / f"tmp-{i:04d}.wav"
                    render(i, q["pts"], q["fac"]).save(str(f), "WAV")
                    return self.out(f.read_bytes(), "audio/wav")
                if self.path == "/save":
                    good = bool(q.get("good"))
                    r = {"time": time.strftime("%F %T"), "clip": CLIPS[i], "pts": q["pts"], "fac": q["fac"], "note": str(q.get("note", ""))[:2000], "good": good}
                    with open(O / f"{i:04d}.jsonl", "a") as g:  # every version stays
                        g.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if good:
                        render(i, q["pts"], q["fac"]).save(str(O / f"{i:04d}-good.wav"), "WAV")
                    return self.out({"ok": True})
            self.out({"error": "not found"}, code=404)
        except Exception as e:  # noqa: BLE001
            self.out({"error": str(e)}, code=400)


if __name__ == "__main__":
    def warm():  # the first look at a line is slow, so do them all ahead
        for i in CLIPS:
            with LOCK:
                line(i)
        print("all lines ready", flush=True)
    threading.Thread(target=warm, daemon=True).start()
    print(f"http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
