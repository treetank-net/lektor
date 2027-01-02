"""The film for the chain test, built once: the first seconds of a project that already has its separation and recognised words, so that neither is made in the test. No media in the repo.
Usage: fixture.py [PROJECT [SECONDS]] -> BASE/tests/fixture/{film.mp4, subs.srt, narrator.wav, vocals.wav, no_vocals.wav, words.json}
The usual project: a scene of The Pay-Off (1930, public domain). Any other will do if it has Polish subs.srt, two people and at least 4 s of speech of each."""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "bench")); SEP = "out/laptop-demucs/htdemucs/dialogue-2m-8m"


def build(base, project=None, seconds=19.2):
    import subtitles
    P = Path(project).expanduser() if project else base / "projects/dumb-roles"; O = base / "tests/fixture"; O.mkdir(parents=True, exist_ok=True)
    cut = lambda a, *o: subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(a), "-t", str(seconds), *map(str, o)], check=True)
    for n in ("vocals.wav", "no_vocals.wav"): cut(P / SEP / n, O / n)
    (O / "words.json").write_text(json.dumps([w for w in json.load(open(P / "learn/read/words.json")) if w[2] < seconds]))
    C = [b for b in subtitles.load(P / "subs.srt").split("\n\n") if "-->" in b and subtitles.ts(b.split("-->")[0].split("\n")[-1]) < seconds - 1]
    (O / "subs.srt").write_text("\n\n".join(C) + "\n", encoding="utf-8"); (O / "narrator.txt").write_text("Dzień dobry państwu. Dzisiaj opowiem krótką historię o starym domu nad rzeką, w którym od lat nikt nie mieszkał.", encoding="utf-8")
    subprocess.run([str(base / "venv/piper/bin/python"), str(HERE / "piper_say.py"), "--one", str(O / "narrator.txt"), str(O / "narrator.wav")], check=True)
    cut(P / "film.mp4", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", O / "film.mp4"); print("fixture:", O)  # the film last: its presence means that the rest is whole
    return O


if __name__ == "__main__":
    from run import program
    build(program().BASE, *sys.argv[1:2], *map(float, sys.argv[2:3]))
