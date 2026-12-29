"""First look at emotions made by VoxCPM2: the same sentences, the same made-up voice, five styles. Usage (venv vox): x BENCH -> out/vox/*.wav + listen/style/index.html
Runs on the authors' public demo (Hugging Face space openbmb/VoxCPM-Demo, no login); only the made-up sentences below are sent. On the laptop CPU (4 slow cores) one step took about 9 s, so minutes per sentence.
The voice is described once and its calm clip is then the reference for every other clip, so nobody's real voice is copied. The words themselves carry no emotion."""
import html, os, shutil, subprocess, sys, time
from pathlib import Path
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from gradio_client import Client, handle_file
B = Path(sys.argv[2]); O = B / "out/vox"; L = B / "listen/style"
STYLE = {"spokojnie": "calm, neutral, everyday tone", "gniew": "furious, shouting in anger", "tłumiony gniew": "cold suppressed anger, speaking through clenched teeth, quiet but tense", "płaczliwie": "on the verge of tears, trembling voice", "na wydechu": "resigned, breathy, letting the air out, tired"}
TEXT = ["Jutro rano przyjedzie do nas twoja siostra.", "Zostaw te klucze na stole i chodź tutaj."]; REF = "Dzień dobry. Dzisiaj po południu pójdę do sklepu, a potem wrócę do domu i ugotuję obiad."

if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True); L.mkdir(parents=True, exist_ok=True); c = Client("openbmb/VoxCPM-Demo", verbose=False)
    ask = lambda text, style, ref: c.submit(text, style, handle_file(str(ref)) if ref else None, False, "", 2.0, False, False, api_name="/generate")
    def get(job, p, t=time.time()):
        for k in range(3):
            try: shutil.copy(job[0].result(timeout=600), p); print(p.stem, f"{time.time() - t:.0f} s", flush=True); return
            except Exception as e: print(p.stem, "try", k + 1, repr(e)[:200], flush=True); time.sleep(5); job[0] = ask(*job[1])
    ref = O / "ref.wav"; q = (REF, "A Polish woman in her forties, natural clear voice, calm everyday tone", None)
    if not ref.exists(): get([ask(*q), q], ref)
    J = []; h = ""
    for i, x in enumerate(TEXT, 1):
        for j, s in enumerate(STYLE.values(), 1):
            p = O / f"{i}{j}.wav"; q = (x, s, ref)
            if not p.exists(): J.append(([ask(*q), q], p))
    for job, p in J: get(job, p)
    for i, x in enumerate(TEXT, 1):
        h += f"<h2>{html.escape(x)}</h2>"
        for j, n in enumerate(STYLE, 1):
            if (O / f"{i}{j}.wav").exists(): subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(O / f"{i}{j}.wav"), "-b:a", "160k", str(L / f"{i}{j}.mp3")], check=True); h += f"<p>{n}</p><audio controls preload='none' src='{i}{j}.mp3'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Style z generatora</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0}}p{{margin:14px 0 2px}}audio{{width:100%}}</style>
<h1>Style z generatora</h1><p>Ten sam wymyślony głos, nad każdym nagraniem styl, o jaki prosiłem. Czy to brzmi jak prawdziwy gniew, płacz, wydech?</p>{h}""")
