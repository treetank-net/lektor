"""The quick tests; run by run.py."""
import contextlib, io, json, os, random, subprocess, sys, tempfile, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "bench"))
sys.path.insert(0, str(HERE)); import plain_script, subtitles as S
SRT = "1\n00:00:01,000 --> 00:00:03,000\nZażółć gęślą jaźń, święta łódź.\n\n2\n00:00:04,000 --> 00:00:06,000\nDrugi wiersz.\n\n3\n00:00:07,000 --> 00:00:09,000\nTrzeci wiersz.\n"  # three lines: with fewer ffmpeg does not recognise the old formats
A, B, C = "Zażółć gęślą jaźń, święta łódź.", "Drugi wiersz.", "Trzeci wiersz."


class Files(unittest.TestCase):
    def setUp(s): t = tempfile.TemporaryDirectory(); s.addCleanup(t.cleanup); s.d = Path(t.name)
    def read(s, text, name="x.srt", code="utf-8"): f = s.d / name; f.write_bytes(text.encode(code)); return S.read(f)
    def same(s, got, *times):
        s.assertEqual([c["text"] for c in got[0]], [A, B, C]); s.assertEqual(got[1], [])
        for c, (a, b) in zip(got[0], times): s.assertAlmostEqual(c["a"], a, delta=.06); b and s.assertAlmostEqual(c["b"], b, delta=.06)
    def test_srt_in_every_coding(s):
        for code in ("utf-8", "utf-8-sig", "utf-16", "cp1250", "iso-8859-2"):
            with s.subTest(code): s.same(s.read(SRT, code=code), (1, 3), (4, 6), (7, 9))
    def test_microdvd(s):
        L = lambda fps: "".join("{%d}{%d}%s\n" % (round(a * fps), round(b * fps), t) for a, b, t in ((10, 12, A), (20, 22, B), (30, 32, C)))
        with s.subTest("fps given in the file"): s.same(s.read("{1}{1}25.000\n" + L(25), "x.sub", "cp1250"), (10, 12), (20, 22), (30, 32))
        with s.subTest("no fps: 23.976"): s.same(s.read(L(23.976), "x.sub", "cp1250"), (10, 12), (20, 22), (30, 32))
    def test_mpl2(s): s.same(s.read(f"[100][120]{A}\n[200][220]{B}\n[300][320]{C}\n", "x.txt", "cp1250"), (10, 12), (20, 22), (30, 32))
    def test_tmplayer(s): s.same(s.read(f"00:00:10:{A}\n00:00:20:{B}\n00:00:30:{C}\n", "x.txt", "cp1250"), (10, None), (20, None), (30, None))  # the format has no ends
    def test_what_is_not_spoken_is_left_out(s):
        T = ["[strzały]", "♪ La la la ♪", "AD: Jan wstaje.", "(śmiech) Dobrze. [kroki]"]; C, out = s.read("\n\n".join(f"{i}\n00:00:{10 * i:02d},000 --> 00:00:{10 * i + 2:02d},000\n{t}" for i, t in enumerate(T, 1)))
        s.assertEqual([c["text"] for c in C], ["Dobrze."]); s.assertEqual([a for a, _, _ in out], [10, 20, 30]); s.assertIn("audio description", out[2][2])
    def test_two_dashes_are_two_people(s):
        C, _ = s.read("1\n00:00:10,000 --> 00:00:14,000\n- Idziesz?\n- Nie idę.\n"); s.assertEqual([c["text"] for c in C], ["Idziesz?", "Nie idę."]); s.assertEqual((C[0]["a"], C[0]["b"], C[1]["b"]), (10, C[1]["a"], 14))


def talk(n, seed=1):  # a made-up film: n sentences at uneven moments -> recognised words, and the subtitles a careful person would write to them
    r = random.Random(seed); t, W, C = 5., [], []
    for i in range(n):
        k = r.randint(2, 11); a = t
        for j in range(k): d = r.uniform(.2, .4); W.append(("word" + ("." if j == k - 1 else ""), round(t, 2), round(t + d, 2), .95)); t += d + .03
        C.append(dict(a=a + r.uniform(-.3, .2), b=t + r.uniform(0, .5), text="x" * int((t - a) * 13) + ".", who=None, i=i, true=a)); t += r.uniform(.8, 5)
    return W, C


class Laying(unittest.TestCase):
    def right(s, W, C, share=.97):
        K, out = S.lay(C, W, log=lambda *_: 0); good = sum(abs(k["a"] - k["true"]) < .35 for k in K); s.assertGreaterEqual(good / len(C), share, f"{good} of {len(C)} cues at their words, left out {len(out)}"); return K
    def test_same_copy(s): s.right(*talk(40))
    def test_file_8_s_late(s): W, C = talk(20); s.right(W, [dict(c, a=c["a"] + 8, b=c["b"] + 8) for c in C])  # under 3 minutes: one move for the whole file, no search for cuts
    def test_film_cut_in_the_middle(s): W, C = talk(120); cut = C[60]["true"] - .5; s.right(W, [dict(c, a=c["a"] + d, b=c["b"] + d) for c in C for d in [7 if c["true"] > cut else 0]], .95)
    def test_a_cue_where_nobody_speaks_is_dropped(s):
        W, C = talk(40); i = max(range(39), key=lambda i: C[i + 1]["true"] - C[i]["b"]); a = C[i]["b"] + .4; C.insert(i + 1, dict(a=a, b=a + 2, text="Jan patrzy w okno.", who=None, i=-1, true=-99)); K, out = S.lay(C, W, log=lambda *_: 0)
        s.assertEqual([t for _, t, _ in out], ["Jan patrzy w okno."]); s.assertEqual(len(K), 40)


class Script(unittest.TestCase):
    def test_kind_from_the_marks_and_numbers_as_words(s):
        for text, want in {"Idziesz?": ["yesno_question"], "Gdzie on jest?": ["wh_question"], "Chodź tutaj!": ["order"], "Nie wiem, ale...": ["unfinished"], "Bzdura. Bywasz naiwny.": ["statement"] * 2, "bez kropki": ["statement"]}.items():
            with s.subTest(text): s.assertEqual([q["form"] for q in plain_script.sentences(text)], want)
        s.assertEqual(plain_script.sentences("Mam 25 lat.")[0]["pl"], "Mam dwadzieścia pięć lat.")


class Choices(unittest.TestCase):  # presets, overrides, the old words; nothing is started
    @classmethod
    def setUpClass(c): import run; c.m = run.program()
    def ask(s, line="", old=None, voices=None):  # the flags of one `dub` -> what would stand in project.json, without the empty entries
        got = {}; keep = s.m.make, sys.argv
        def make(a): s.a = a; s.m.modern_flags(a); got.update({k: v for k, v in s.m.settings(a, s.m.modern(old)[0] if old else {}, voices or {}).items() if v is not None}); raise StopIteration
        s.m.make = make; sys.argv = ["lektor", "dub", "film.mp4", "-o", "out.mkv", *line.split()]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as s.said, s.assertRaises(StopIteration): s.m.main()
        finally: s.m.make, sys.argv = keep
        return got
    def test_what_each_preset_sets(s):
        least = dict(mode="dub", engine="chatterbox", sample_length="shortest", takes=1, cleaner="off", emotion="off", llm="off"); e = "--engine chatterbox "
        s.assertEqual(s.ask(e + "--preset fastest"), least | dict(retries=0, checks="none")); s.assertEqual(s.ask(e + "--preset fast"), least | dict(retries=1, checks="broken"))
        s.assertEqual(s.ask("--preset balanced"), dict(mode="dub", sample_length="medium", checks="all")); s.assertEqual(s.ask(), s.ask("--preset balanced")); s.assertEqual(s.ask("--preset high"), dict(mode="dub", sample_length="long", checks="all"))
        for p, n in (("fastest", 0), ("fast", 1)): s.assertEqual(s.ask(f"--mode narrator --preset {p}"), dict(mode="narrator", engine="piper", retries=n, checks="broken" if n else "none", cleaner="off", emotion="off", llm="off"))  # the quick voice too: fast listens for lost words, fastest does not
        for o, n in (("--preset fastest --rounds 2", 2), ("--preset fast --rounds 0", 0), ("--preset fast --checks none", 0), ("--preset fastest --checks broken", 1), ("--engine piper", 1)): q = s.ask(f"--mode narrator --preset fast {o}" if "--preset" not in o else f"--mode narrator {o}"); s.assertEqual((q["retries"], q["checks"]), (n, "broken" if n else "none"), o)
        s.assertEqual(s.ask("--mode narrator --preset fastest", voices=dict(all="/a.wav"))["engine"], "chatterbox"); s.assertEqual(s.ask("--mode gender")["engine"], "chatterbox")
    def test_an_option_by_hand_wins(s):
        q = s.ask("--preset fast --engine xvoice --sample-length long --rounds 2 --cleaner sidon --emotion on --llm mine"); s.assertEqual(q, dict(mode="dub", engine="xvoice", sample_length="long", takes=1, retries=2, checks="broken", cleaner="sidon", emotion="on", llm="mine"))
        q = s.ask("--preset fastest --engine xvoice --takes 3"); s.assertEqual((q["takes"], q["checks"]), (3, "broken"))  # somebody has to choose
        q = s.ask("--preset fast --engine xvoice --rounds 0"); s.assertEqual(q["checks"], "none")  # nothing would follow from the check
        q = s.ask("--preset high --takes 2"); s.assertEqual((q["takes"], q["sample_length"], q["checks"]), (2, "long", "all"))
    def test_edge_only_when_asked_for(s):  # it sends the text away
        import itertools; M = s.m; voices = (None, dict(all="/a.wav"), dict(all="/a.onnx"), dict(all="cmd:x")); olds = (None, dict(mode="narrator", engine="piper", checks="none"), dict(mode="dub", engine="xvoice"))
        s.ask()
        for m, p, e, v, old in itertools.product((None, *M.MODES), (None, *M.PRESETS), (None, *(x for x in M.ENGINES if x != "edge")), voices, olds):
            try:
                with contextlib.redirect_stdout(io.StringIO()): q = M.settings(type(s.a)(**vars(s.a) | dict(mode=m, preset=p, engine=e)), dict(old or {}), dict(v or {}))
            except SystemExit: continue
            s.assertNotIn("edge", str(q), (m, p, e, v, old))
        keep = M.installed; M.installed = lambda card=True: {"base", "edge"}
        try: s.assertNotEqual(M.usual_engine({}), "edge")
        finally: M.installed = keep
        want = dict(mode="narrator", engine="edge", voices=dict(all="edge:pl-PL-MarekNeural"), checks="broken", llm="off"); s.assertEqual({k: v for k, v in s.ask("--mode narrator --engine edge").items() if k in want}, want); zofia = dict(all="edge:pl-PL-ZofiaNeural")
        for p in M.PRESETS: q = s.ask(f"--mode narrator --preset {p}", voices=zofia); s.assertEqual((q["engine"], q["voices"]), ("edge", zofia))
        old = want | dict(voices=zofia); s.assertEqual(s.ask(old=old)["voices"], zofia)
        for line in ("--engine piper", "--mode roles", "--mode dub", "--engine chatterbox"): s.assertNotIn("edge", str(s.ask(line, old)), line)
        with tempfile.TemporaryDirectory() as t: (Path(t) / "project.json").write_text(json.dumps(old)); P = M.Project(t); s.assertEqual((P.stages(), P.need(P.stages())), (["fit"], {"base", "edge"}))
    def test_a_project_keeps_what_is_not_given(s):
        old = dict(mode="dub", engine="chatterbox", sample_length="shortest", takes=1, retries=0, checks="none", llm="off"); s.assertEqual(s.ask(old=old), old); q = s.ask("--preset balanced", old=old); s.assertEqual((q.get("takes"), q["checks"], q["llm"]), (None, "all", "off"))
    def test_old_flags(s):
        s.assertEqual(s.ask("--mode fast"), s.ask("--mode narrator --preset fastest")); s.ask("--mode fast"); s.assertEqual(s.said.getvalue().count("\n"), 1)
        for x, e, n in (("chatterbox", "chatterbox", "medium"), ("fastest", "xvoice", "shortest"), ("fast", "xvoice", "short"), ("balanced", "xvoice", "medium"), ("high", "xvoice", "long")):
            with s.subTest(x): q = s.ask(f"--voice-sample {x}"); s.assertEqual((q["engine"], q["sample_length"], q["checks"]), (e, n, "all"))
        s.assertTrue(s.ask("--voice-sample off")["changer"])
    def test_old_projects(s):
        for old, want in ((dict(voice_match="half", voice_sample="balanced", rounds=2), dict(voice_match="half", mode="dub", engine="xvoice", sample_length="medium", takes=2)), (dict(voice_match="fast"), dict(mode="dub", engine="xvoice", sample_length="short")), (dict(rounds=2), dict(mode="dub", engine="xvoice", changer=True, takes=2)),
                          (dict(voice_sample="chatterbox", llm="off", retries=1), dict(mode="dub", engine="chatterbox", sample_length="medium", llm="off", retries=1)), (dict(mode="roles", voice_sample="chatterbox", rounds=4), dict(mode="roles", engine="chatterbox")), (dict(mode="fast", voice_sample="chatterbox", plain=True), dict(mode="narrator", engine="piper", checks="none", plain=True))):
            with s.subTest(old): got, note = s.m.modern(old); s.assertEqual(got, want); s.assertTrue(note); s.assertEqual(s.m.modern(got), (got, ""))
    def test_stages_follow_the_choices(s):
        with tempfile.TemporaryDirectory() as t:
            def stages(**c): (Path(t) / "project.json").write_text(json.dumps(c)); return " ".join(s.m.Project(t).stages())
            light = dict(mode="dub", engine="chatterbox", takes=1, llm="off"); s.assertEqual(stages(**light, retries=0, checks="none"), "separate read write speak direct clean voice fit"); s.assertEqual(stages(**light, retries=1, checks="broken"), "separate read write speak direct second clean voice fit")
            s.assertEqual(stages(voice_sample="balanced"), " ".join(s.m.STAGES)); s.assertEqual(stages(mode="fast"), "fit"); s.assertEqual(stages(mode="gender", engine="chatterbox"), stages(mode="roles"))


class Broken(unittest.TestCase):  # what --checks broken finds without listening to the words
    def test_empty_cut_long(s):
        try: import numpy as np, soundfile  # noqa: F401
        except ImportError: s.skipTest("no numpy or soundfile in this Python")
        import quick_take as Q
        r = 24000; hum = lambda sec: (.3 * np.sin(np.arange(int(sec * r)) * .05)).astype("float32"); still = lambda sec: np.zeros(int(sec * r), "float32"); T = "Nie wiem, czy nie zniesie."; look = lambda x: Q.faults(x, Q.ready(x, r, T), r, T)[0]
        s.assertEqual(look(np.r_[still(.2), hum(1.5), still(.5)]), []); s.assertEqual(look(still(2)), ["empty"]); s.assertEqual(look(still(0)), ["empty"]); s.assertEqual(look(np.r_[still(.2), hum(1.5)]), ["cut off"]); s.assertEqual(look(np.r_[hum(.2), still(1)]), ["cut off"]); s.assertEqual(look(np.r_[hum(7), still(.3)]), ["far too long"])
        x = np.r_[hum(1), still(.3), hum(1)]; a = Q.cuts(x, r, ["Nie wiem tego.", "Nie wiem tego."]); s.assertTrue(1 <= a[1] / r <= 1.3, a)


class CommandLine(unittest.TestCase):  # with an empty home: no config, so no other machine, and nothing installed
    def test_wrong_orders_are_told_and_leave_nothing(s):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); (t / "home").mkdir(); (t / "pl.srt").write_text(SRT, encoding="utf-8"); (t / "en.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nThis is not in Polish at all.\n"); (t / "bad.srt").write_text("nothing"); [(t / n).write_bytes(b"") for n in ("film.mp4", "voice.wav")]
            pl = "--subs pl.srt"; one = "--voice voice.wav"
            for order, say in {
                f"film.mp4 {pl} --mode narrator": "one narrator needs one voice", f"film.mp4 {pl} --mode narrator --voice man=voice.wav": "one narrator needs one voice", f"film.mp4 {pl} --mode roles --voice none.wav": "no such sample: none.wav",
                f"film.mp4 {pl} --no-llm {one}": "--voice works with", f"film.mp4 {pl} --mode roles --llm claude": "exclude each other", "film.mp4 --no-llm": "give Polish subtitles", "film.mp4 --preset fastest --engine xvoice": "give Polish subtitles",
                f"film.mp4 {pl} --preset fastest": "--mode dub with --engine piper does not work yet", f"film.mp4 {pl} --mode roles --engine piper": "does not work yet", f"film.mp4 {pl} --mode gender --preset fast": "does not work yet", f"film.mp4 {pl} --mode roles --engine xvoice": "does not work yet", f"film.mp4 {pl} --mode narrator --engine xvoice {one}": "does not work yet",
                f"film.mp4 {pl} --mode narrator --engine piper {one}": "cannot speak with", f"film.mp4 {pl} --mode gender --voice S0=voice.wav": "has two voices", f"film.mp4 {pl} --mode narrator --engine piper --takes 3": "each line once", f"film.mp4 {pl} --checks none --takes 3": "--checks none takes the first", f"film.mp4 {pl} --voice-sample off --preset fast": "voice changer",
                f"film.mp4 {pl} --engine edge": "--mode dub with --engine edge does not work yet", f"film.mp4 {pl} --mode roles --engine edge": "does not work yet", f"film.mp4 {pl} --mode gender --voice man=edge:pl-PL-MarekNeural": "does not work yet", f"film.mp4 {pl} --mode narrator --engine edge {one}": "cannot speak with", f"film.mp4 {pl} --mode narrator --engine piper --voice edge:pl-PL-MarekNeural": "needs --engine edge",
                "film.mp4 --subs en.srt --no-llm": "these are not Polish", "film.mp4 --subs none.srt --no-llm": "none.srt", "film.mp4 --subs bad.srt --no-llm": "cannot read the subtitles", f"none.mp4 {pl} --no-llm": "none.mp4"}.items():
                with s.subTest(order):
                    r = subprocess.run([sys.executable, str(HERE.parent / "lektor"), "dub", *order.split(), "-o", "out.mkv"], cwd=t, env=dict(PATH=os.environ["PATH"], HOME=str(t / "home"), LANG="C.UTF-8"), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20); left = (t / "out.lektor").exists()
                    if left: (t / "out.lektor").rename(t / f"left-{len(list(t.iterdir()))}")
                    s.assertNotEqual(r.returncode, 0); s.assertIn(say, r.stderr); s.assertNotIn("Traceback", r.stderr); s.assertFalse(left, "a project folder was left")


if __name__ == "__main__": unittest.main(warnings="ignore")
