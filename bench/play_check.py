"""The pitch reading against places the owner judged by ear (notes/learning/heard-dulska.jsonl). Usage: x BENCH. Run after every change of play_pitch.py or play_creak.py."""
from play_sheet import table, usual
K = table("dulska"); U = usual(K); W = {(round(s["t0"]), w[0].strip(".,!?—…")): w[1] - U[s["who"]][0] for s in K if s["act"] == 0 for w in s["words"]}
g = lambda t, w: next(v for (a, b), v in W.items() if abs(a - t) <= 1 and b == w)
T = [("'trzeba' not above its neighbours", g(1992, "trzeba") < g(1992, "potem") + 5), ("'gazetach' lower than 'publika'", g(1754, "gazetach") < g(1754, "publika") - 1), ("no drop at 'automobile'", g(2054, "automobile") > g(2054, "gumy") - 4), ("second 'tchórzostwo' higher", g(1861, "tchórzostwo") > g(1858, "tchórzostwo") + 4), ("'Wyprowadzę się' level", abs(g(1951, "Wyprowadzę") - g(1950, "Rozumiem")) < 4 if any(k[1] == "Wyprowadzę" for k in W) else abs(g(1951, "Wyprowadzę się") - g(1950, "Rozumiem")) < 4)]
for n, ok in T: print("ok  " if ok else "FAIL", n)
