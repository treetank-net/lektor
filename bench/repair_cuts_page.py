"""Usage: (venv/od) x BENCH -> listen/ciecia: the actress / her melody put on by Praat / by our own tool that cuts every vibration at the same point (psola_marks.py) / the line said anew from a sketch, two doses (repair_sketch.py). All through Sidon."""
from repair_own import *
L = B / "listen/ciecia"; V = (("her", "aktorka"), ("mel_sidon", "poprzednio: melodia nałożona starym narzędziem"), ("marks_sidon", "Twój pomysł: każde drganie cięte w tym samym punkcie"), ("sketch20_sidon", "powiedziane od nowa według szkicu z jej melodią (lekko)"), ("sketch35_sidon", "powiedziane od nowa według szkicu z jej melodią (mocniej)"))
if __name__ == "__main__":
    L.mkdir(parents=True, exist_ok=True); h = ""
    for i, n in enumerate([0, 1, 2, 4], 1):
        h += f"<h2>{i}. {LINES[n][2]}</h2>"
        for k, t in V: x = level(sf.read(O / k / f"{n}.wav")[0]); assert abs(x).max() < 1; sf.write(L / f"{i}-{k}.wav", x, R); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Cięcia i szkic</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Melodia aktorki bez piły?</h1><p>We wszystkich wersjach generatora jest melodia aktorki. Która brzmi najczyściej?</p>{h}""")
