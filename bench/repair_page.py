"""Ways of giving the generated voice its highs back, side by side. Usage: (venv/od) x BENCH -> listen/naprawa. Needs out/repair/* (repair_own.py, repair_apbwe.py, repair_sidon.py). 48 kHz, so the actress is heard up to her own 16 kHz (earlier pages cut everything at 12).
Printed: mean distance from the actress's average loudness in 5.5-8, 8-12, 12-16 kHz, dB (0 = like her), and hnr = clean tone against hiss, dB (hers is the target)."""
from repair_own import *
L = B / "listen/naprawa"; USE = [0, 1, 2, 4]
V = [("her", "aktorka"), ("raw", "generator, bez przeróbek"), ("own", "generator + góra wyuczona z nagrań aktorki (nasza naprawa)"), ("own_apbwe", "generator + góra dorobiona gotowym modelem AP-BWE"), ("sidon", "generator przepuszczony przez model Sidon, który tworzy cały głos od nowa")]
C2 = [("her8", "aktorka z obciętą górą"), ("own_her8", "ta sama po naszej naprawie"), ("apbwe_her8", "ta sama po AP-BWE"), ("sidon_her8", "ta sama po Sidonie")]


def hnr(x): h = call(P.Sound(x, float(R)), "To Harmonicity (cc)", .01, 100, .1, 1); return call(h, "Get mean", 0, 0)
def top(x): S = power(x); L0 = bands(S, LO).max(1); return bands(S[L0 > L0.max() - 30].mean(0)[None], np.array([5500, 8000, 12000, 16000.]))[0]


if __name__ == "__main__":
    L.mkdir(parents=True, exist_ok=True); T = {}; aud = lambda n, k, t: f"<p>{t}</p><audio controls preload='none' src='{n + 1}-{k}.wav'></audio>"; h = ""
    for k, _ in V + C2:
        for n in range(5):
            x = level(sf.read(O / k / f"{n}.wav")[0]); T[k, n] = (*top(x), hnr(x)); assert abs(x).max() < 1, (k, n)
            if n in USE and k in dict(V) or n == 1 and k in dict(C2): sf.write(L / f"{n + 1}-{k}.wav", x, R)
        d = np.mean([np.subtract(T[k, n][:3], T["her", n][:3]) for n in range(5)], 0); print(f"{k:11} from her: {d.round(1).tolist()}  hnr {np.mean([T[k, n][3] for n in range(5)]):.1f}")
    for i, n in enumerate(USE, 1): h += f"<h2>{i}. {LINES[n][2]}</h2>" + "".join(aud(n, k, t) for k, t in V)
    h += f"<h2>Sprawdzian narzędzi: sama aktorka, „{LINES[1][2]}”</h2><p>Tu wiemy, jak ma być (oryginał jest w punkcie 2). Obciąłem jej górę i każdy sposób miał ją odtworzyć.</p>" + "".join(aud(1, k, t) for k, t in C2)
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Naprawa góry</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Trzy sposoby na brakujące wysokie tony</h1><p>Która wersja jest najbliżej aktorki i co w niej jeszcze przeszkadza? Melodia i tempo są z generatora.</p>{h}""")
