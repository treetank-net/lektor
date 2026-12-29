"""Clone against actress with NO melody or timing tool, because that tool alone made even the actress sound bad (the owner, 2026-12-29 18:52). Usage: (venv/od) x BENCH -> listen/generator
Her / the generator as it came (peaks no longer cut) / the same with the missing highs given back (gain learned on the other lines, robot_look.py)."""
from robot_look import *
Q = B / "listen/generator"

if __name__ == "__main__":
    Q.mkdir(parents=True, exist_ok=True); Y = {n: level(cut(*LINES[n][:2])[1]) for n in range(5)}; X = {n: level(sf.read(W / (f"out3/0-{PICK}.wav" if n == 0 else f"out2/{n}.wav"))[0]) for n in range(5)}; G = {n: gain(X[n], Y[n]) for n in range(5)}; h = ""
    for i, n in enumerate(USE, 1):
        b = bright(X[n], np.mean([G[m] for m in G if m != n], 0)); V = (("aktorka", "aktorka", Y[n]), ("generator", "generator, bez żadnych przeróbek", X[n]), ("gora", "generator z oddanymi wysokimi tonami", b)); h += f"<h2>{i}. {LINES[n][2]}</h2>"
        for k, t, v in V: sf.write(Q / f"{i}-{k}.wav", v, SR); h += f"<p>{t}</p><audio controls preload='none' src='{i}-{k}.wav'></audio>"
        top = lambda v: (lambda s: 10 * np.log10(s[:, 240:].mean() / s[:, 3:120].mean()))(spec(v)); print(i, "8-12 kHz against .1-4, dB: her %.0f, generator %.0f, given back %.0f; highest peak %.2f" % (top(Y[n]), top(X[n]), top(b), max(abs(v).max() for _, _, v in V)))
    (Q / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Generator i aktorka</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Generator i aktorka, bez nakładania melodii</h1><p>Tempo i melodia są takie, jakie wymyślił generator, więc różnią się od aktorki. Chodzi tylko o jakość głosu.</p>{h}""")
