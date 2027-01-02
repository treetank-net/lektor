"""The whole program on 19 s of film, without an LLM: a voice-over with roles, one with a narrator, and when asked for the full dubbing; run by run.py. Three things are changed from outside, nothing in the program: the jobs on the card are done by Piper here (piper_say.py), every part counts as installed, and no other machine can be reached. The cleaner is off by the program's own option.
What is not checked: how anything sounds. Works in the system's temporary folder; after a failure the projects stay there."""
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import fixture, run
HERE = Path(__file__).resolve().parent; m = run.program(); PY = str(m.BASE / "venv/piper/bin/python"); SAY = [PY, str(HERE / "piper_say.py")]; R = 16000; JOBS = []; TIMES = {}


def card(p, job, what, send, get, minutes=170):  # instead of Project.gpu: the same files in, the same files out
    assert Path(what[1]).name in ("cbx_run.py", "xvoice_run.py"), f"a job which the test does not know: {what}"
    here = lambda w: next(p.d / x for x in (*send, *get) if Path(x).name == Path(w).name); I, O = map(here, what[2:4]); O.mkdir(parents=True, exist_ok=True); had = {x.name for x in O.glob("*.wav")}; t = time.time()
    subprocess.run([*NICE, *SAY, str(I), str(O)], check=True); JOBS.append((job, sorted({x.name for x in O.glob("*.wav")} - had))); print(f"    Piper for the job {job}: {len(JOBS[-1][1])} files, {time.time() - t:.0f} s", flush=True)


NICE = ["nice", "-n", "19", "taskset", "-c", m.CFG["cores"]]; m.CFG["gpu_host"] = ""; m.far = lambda c: ["true"]; m.installed = lambda card=True: {*m.PARTS, "torch"}; m.Project.gpu = card


def lektor(*a): JOBS.clear(); sys.argv = ["lektor", *map(str, a)]; m.main()


def sound(f, track=0):  # the left side of one sound track as numbers; `-ac 1` would make stereo 3 dB louder
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-map", f"0:a:{track}", "-af", "aresample=async=1:first_pts=0,pan=mono|c0=c0", "-ar", str(R), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)


def aligned(x, y):  # x moved onto y: the codec and the limiter move sound by some 25 ms, more would be out of step with the picture
    n = min(len(x), len(y)); c = np.fft.irfft(np.fft.rfft(x[:n], 2 * n) * np.conj(np.fft.rfft(y[:n], 2 * n))); k = int(np.r_[c[-R // 20:], c[:R // 20]].argmax()) - R // 20; x = np.r_[np.zeros(max(-k, 0), "float32"), x[max(k, 0):]][:n]; return x, float(np.corrcoef(x, y[:len(x)])[0, 1])


def parts(mix, film, voice, a, b):  # how much of the film and of the new voice is in the finished track between a and b
    c = slice(int(a * R), min(int(b * R), len(mix), len(film), len(voice))); return np.linalg.lstsq(np.stack([film[c], voice[c]], 1), mix[c], rcond=None)[0]


def stamp(d): return {str(x.relative_to(d)): x.stat().st_mtime_ns for x in d.rglob("*") if x.is_file() and x.name not in ("log.txt", "state.json")}


def tracks(out):
    S = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:stream_tags=language:stream_disposition=default", "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)["streams"]; A = [(s["tags"].get("language"), s["disposition"]["default"]) for s in S if s["codec_type"] == "audio"]
    assert A == [("pol", 1), ("eng", 0)], f"sound tracks: {A}"; assert sum(s["codec_type"] == "video" for s in S) == 1


def over(d, out):  # a finished voice-over: every line said, at its time, over a quieter film
    L = json.load(open(d / "lines.json")); G = json.load(open(d / "learn/vo/report.json")); mix, film, old, voice = sound(out), sound(d / "film.mp4"), sound(out, 1), sound(d / "learn/vo/voice.wav")
    assert abs(len(mix) - len(film)) < .1 * R; n = min(len(film), len(voice)); mix = aligned(mix, .2 * film[:n] + voice[:n])[0]; q = aligned(old, film)[1]; assert q > .9, f"the second track is not the original ({q:.2f})"
    assert set(G) == {l[0] for l in L}
    for i, l in enumerate(L):
        g = G[l[0]]; at = g["at"]; end = G[L[i + 1][0]]["at"] if i + 1 < len(L) else at + 1; before = voice[int((at - .06) * R):int((at - .01) * R)]; said = voice[int(at * R):int((at + .4) * R)]
        assert 0 <= g["late"] < 1.5 and abs(at - g["late"] - l[2] - .2) < .03, f"line {l[0]} of {l[2]} s is said at {at} s"; assert abs(said).max() > .02, f"line {l[0]}: silence at {at} s"; assert abs(before).max() < .01, f"line {l[0]}: the one before is still spoken"
        f, v = parts(mix, film, voice, at, min(end, l[3], at + 2)); assert .1 < f < .35 and .8 < v < 1.2, f"line {l[0]}: film x{f:.2f} (wanted .2), voice x{v:.2f}"
    return L


def dubbed(d, out):  # a finished dubbing: every line has its clip at the actor's moment, and the actor is gone
    L = json.load(open(d / "lines.json")); W = json.load(open(d / "learn/run/pick-llm/times.json")); tracks(out); mix, old = sound(out), sound(out, 1)
    for l in L:
        w = W[l[0]]; f = d / f"learn/run/pick-llm/{int(l[0]):04d}.wav"; assert f.exists(), f"line {l[0]} has no clip"; assert abs(w["at"] - l[2]) < 1.5, f"line {l[0]} of {l[2]} s is said at {w['at']} s"
        assert abs(mix[int(w["at"] * R):int((w["at"] + .8) * R)]).max() > .01, f"line {l[0]}: silence"
    return L


def chain(mode, tmp, F):
    d, out = tmp / mode, tmp / f"{mode}.mkv"; (d / m.SEP).mkdir(parents=True); (d / "learn/read").mkdir(parents=True); shutil.copy(F / "words.json", d / "learn/read"); [shutil.copy(F / f"{x}.wav", d / m.SEP) for x in ("vocals", "no_vocals")]
    few = mode == "narrator"; subs = tmp / f"{mode}.srt"; subs.write_text("\n\n".join((F / "subs.srt").read_text(encoding="utf-8").split("\n\n")[:3 if few else None]), encoding="utf-8")  # the narrator gets three lines: the listening to every clip is what takes the time
    how = dict(roles=["--mode", "roles", "--voice", f"S1=cmd:{PY} {HERE / 'piper_say.py'} --one {{text_file}} {{out}}"], narrator=["--mode", "narrator", "--voice", F / "narrator.wav"], dub=["--no-llm", "--engine", "chatterbox", "--takes", 1], gender=["--mode", "gender", "--preset", "fast", "--engine", "chatterbox"], quick=["--mode", "dub", "--preset", "fast", "--engine", "chatterbox"], piper=["--mode", "narrator", "--preset", "fast"])[mode]; broken = mode in ("gender", "quick"); os.environ["LEKTOR_TEST_BREAK"] = "0000-0" if broken else ""
    lektor("dub", F / "film.mp4", "--subs", subs, "-o", out, "--project", d, *([] if broken else ["--cleaner", "off"]), *how); made = [*JOBS]; p = m.Project(d); TIMES[mode] = dict(p.state); assert [*p.state] == p.stages(), p.state
    if mode == "piper": tracks(out); f = json.load(open(d / "learn/fast.json")); assert len(f["lines"]) >= 5 and not made and abs(sound(d / "learn/vo/voice.wav")).max() > .1; return
    if broken: assert [len(n) for _, n in made][1:] == [1] and made[1][1][0].startswith("0000-1" if mode == "gender" else "0000-2"), f"one recording was broken, said again: {made}"; assert not (d / "learn/run/all.json").exists() and not (d / "learn/run/match.json").exists(), "scores were counted"
    check = dubbed if mode in ("dub", "quick") else over; tracks(out); L = check(d, out); assert len(L) >= (3 if few else 5), L; assert all(l[5] for l in L); assert few or "papierosa" not in str(L) and "papierosa" in (d / "learn/read/left_out.json").read_text(), "the audio description was not left out"
    if mode in ("roles", "gender"): assert {l[1] for l in L} == {"S0", "S1"}, L

    was = stamp(d), out.stat().st_mtime_ns; lektor("run", d); assert was == (stamp(d), out.stat().st_mtime_ns) and not JOBS, "a second run did something"

    if mode in ("narrator", "gender"): return  # the same code as in roles
    t = time.time(); k = L[0][0]; raw = d / ("out/cbx_raw" if mode in ("dub", "quick") else "out/vo_raw"); had = {x.name: x.stat().st_mtime_ns for x in raw.glob("*.wav")}; lektor("set", d, k, "pl=Nie żartuj sobie, szefie."); lektor("run", d)
    now = {x.name: x.stat().st_mtime_ns for x in raw.glob("*.wav")}; new = {x[:4] for x in now if now[x] != had.get(x)}; assert new == {f"{int(k):04d}"}, f"line {k} was changed, made again: {sorted(new)}"; check(d, out); TIMES[mode]["one line changed"] = round(time.time() - t)


if __name__ == "__main__":
    modes = sys.argv[1:] or ["roles", "narrator"]; F = m.BASE / "tests/fixture"; (F / "film.mp4").exists() or fixture.build(m.BASE); tmp = Path(tempfile.mkdtemp(prefix="lektor-test-")); wall = tmp / "bin"; wall.mkdir()
    for x in ("ssh", "scp", "rsync"): (wall / x).write_text(f"#!/bin/sh\necho 'the test may not call {x}' >&2; exit 97\n"); (wall / x).chmod(0o755)
    os.environ["PATH"] = f"{wall}:{os.environ['PATH']}"; start = time.time()
    for x in modes:
        t = time.time(); print(f"=== {x}", flush=True)
        try: chain(x, tmp, F)
        except BaseException: print(f"FAILED in {x}; its project: {tmp / x}", flush=True); raise
        print(f"=== {x}: ok, {time.time() - t:.0f} s;", ", ".join(f"{k} {v} s" for k, v in TIMES[x].items()), flush=True)
    shutil.rmtree(tmp); print(f"OK, {time.time() - start:.0f} s")
