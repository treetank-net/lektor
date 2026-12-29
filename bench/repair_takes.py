"""Eight takes of each line, the one whose voice breaks up least goes to Sidon. Usage: (venv/od) x BENCH rank [1..4] -> out/repair_takes/rank-N.json | x BENCH pick -> out/repair/{best,worst}/N.wav (then repair_sidon.py on both) | x BENCH page -> listen/ujecia
Score of a take = its worst vowel (repair_breaks.py, 0 = perfectly even). The actress's vowels break too, so the score only compares takes of the same line."""
from repair_breaks import *
D = B / "out/repair_takes"; NS = [0, 1, 2, 4]

if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[3] == "rank":
        n = NS[int(sys.argv[4]) - 1]; r = []
        for s in [s for s in range(11, 19) if (D / f"out/{n}-{s}.wav").exists()]: x, sr = sf.read(D / f"out/{n}-{s}.wav"); v = sorted(vowels(level(resample_poly(x, R, sr)), LINES[n][2]))[::-1]; r.append((v[0][0], s, v[:3]))
        r.sort(); json.dump(r, open(D / f"rank-{n}.json", "w"), ensure_ascii=False); print(n, *[(s, round(q), v[0][1]) for q, s, v in r])
    elif sys.argv[3] == "pick":
        for n in NS:
            r = json.load(open(D / f"rank-{n}.json"))
            for k, (q, s, v) in (("best", r[0]), ("worst", r[-1])): (O / k).mkdir(exist_ok=True); x, sr = sf.read(D / f"out/{n}-{s}.wav"); sf.write(O / k / f"{n}.wav", level(resample_poly(x, R, sr)), R, subtype="FLOAT")
    else:
        L = B / "listen/ujecia"; L.mkdir(parents=True, exist_ok=True); h = ""; aud = lambda f, t, x: (sf.write(L / f, level(x), R), f"<p>{t}</p><audio controls preload='none' src='{f}'></audio>")[1]
        for i, n in enumerate(NS, 1):
            r = json.load(open(D / f"rank-{n}.json")); print(n, len(r), "takes"); h += f"<h2>{i}. {LINES[n][2]}</h2>"
            for k, t in (("her", "aktorka"), ("best_sidon", "wybrane: głos rwie się najmniej"), ("worst_sidon", f"odrzucone: głos rwie się najbardziej, według miernika w „{r[-1][2][0][1]}”")): h += aud(f"{i}-{k}.wav", t, sf.read(O / k / f"{n}.wav")[0])
        (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Wybór ujęcia</title><style>:root{{color-scheme:light dark}}body{{font:18px/1.5 system-ui;margin:24px auto;max-width:800px;padding:0 16px}}h2{{margin:36px 0 0;font-size:22px}}p{{margin:12px 0 4px}}audio{{width:100%}}</style><h1>Kilka ujęć, jedno wybrane</h1><p>Generator powiedział każdą kwestię pięć albo sześć razy. Automat wybrał jedno ujęcie, a potem oba przeszły przez Sidona. Czy w wybranych zostały jeszcze defekty? Wielka litera pokazuje samogłoskę.</p>{h}""")
