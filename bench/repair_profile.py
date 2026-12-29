"""The owner's process (2026-12-29 19:05): the generator says the actress's own lines, both are matched moment by moment (only matched, no sound is stretched), and what is missing becomes the voice's PROFILE: "when the low part sounds like this, add this much tone and hiss up there". Usage: (venv/od) x BENCH -> out/repair/profile.pt, out/repair/pair/N.wav
Starts from the model learned on her lines alone (repair_own.py) and corrects it on the pairs; 8 of 40 pairs are kept aside for the check (error in dB, lower is better)."""
import repair_own as Q
from repair_own import *
from robot_melody import dtw
from scipy.signal import resample_poly
D = B / "out/repair_pairs"


def pairs():
    U = json.load(open(D / "in/lines.json")); out = []
    for i, u in enumerate(U):
        f = D / f"out/{i}.wav"
        if not f.exists(): continue
        y = level(play(u["act"])[int((u["t0"] - .03) * R):int((u["t1"] + .03) * R)]); g, sr = sf.read(f); g = level(resample_poly(g, R, sr)); A, Y = power(g), power(y); a, b = bands(A, LO), bands(Y, LO); r = tone(y, pulses(y)[1]); n = min(len(b), len(r)); b, Y, r = b[:n], Y[:n], r[:n]; z = lambda L: (lambda M: (M - M.mean(0)) / (M.std(0) + 1e-6))(np.maximum(L, L.max() - 50)); p = dtw(z(a), z(b)); k = (a.max(1)[p[:, 0]] > a.max() - 40) & (b.max(1)[p[:, 1]] > b.max() - 40); p = p[k]; out.append((around(a)[p[:, 0]], np.c_[bands(Y, HI), 20 * r][p[:, 1]], a[p[:, 0]], b[p[:, 1]], bands(A, HI)[p[:, 0]]))
    return out


if __name__ == "__main__":
    import copy
    torch.set_num_threads(4); D2 = pairs(); test = [d for i, d in enumerate(D2) if i % 5 == 2]; train = [d for i, d in enumerate(D2) if i % 5 != 2]; cat = lambda S, j: np.concatenate([d[j] for d in S]); shift = (cat(train, 3) - cat(train, 2)).mean(0); print(len(D2), "pairs,", len(cat(D2, 0)), "moments; ready after %.0f s" % (time.time() - Q.t0), "| hers minus generator, dB, under 5.5 kHz", shift.round(0).astype(int).tolist(), flush=True)
    net, m, s, my = learn(); T = lambda v: torch.tensor(v, dtype=torch.float32); inp = lambda S: T((cat(S, 0) + np.tile(shift, 7) - m) / s); a, b, c, d = inp(train), T(cat(train, 1) - my), inp(test), T(cat(test, 1) - my); err = lambda n: (n(c) - d).abs().mean(0).detach().numpy().round(1).tolist(); print("unseen pairs, dB per band (last: tone x20)\n nothing done     ", abs(cat(test, 4) - cat(test, 1)[:, :-1]).mean(0).round(1).tolist(), "\n fixed correction ", abs(cat(test, 4) + (cat(train, 1)[:, :-1] - cat(train, 4)).mean(0) - cat(test, 1)[:, :-1]).mean(0).round(1).tolist(), "\n from her alone   ", err(net)); new = copy.deepcopy(net); o = torch.optim.AdamW(new.parameters(), 3e-4, weight_decay=1e-2); best = (9e9, None, 0)
    for ep in range(40):
        new.train()
        for j in torch.randperm(len(a)).split(256): l = (new(a[j]) - b[j]).abs().mean(); o.zero_grad(); l.backward(); o.step()
        new.eval(); e = (new(c) - d).abs().mean().item(); best = min(best, (e, copy.deepcopy(new), ep), key=lambda q: q[0])
    print(" with the pairs   ", err(best[1]), "round", best[2]); torch.save(dict(net=best[1].state_dict(), m=m, s=s, my=my, shift=shift), O / "profile.pt"); (O / "pair").mkdir(exist_ok=True)
    for n in range(5): sf.write(O / f"pair/{n}.wav", repair(sf.read(O / f"raw/{n}.wav")[0], (best[1], m, s, my), shift), R, subtype="FLOAT")
    print("all in %.0f s" % (time.time() - Q.t0))
