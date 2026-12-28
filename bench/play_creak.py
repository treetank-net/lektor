"""Creak told apart from melody. In a creaky voice every second cycle is weaker and the tracker reads half the pitch, though nobody hears the melody fall by an octave. Usage: play_creak.py PITCH_DIR NAME... (after play_voice.py)
Best path over two readings of every frame (f or 2f; f/2 was tried and flattens real high exclamations): jumps cost their size in st (less across a pause), 2f costs a little, and less where the odd harmonics are missing; both cost more the further they stand from the usual height of that voice. Writes NAME.melody.npz: hz, creak (1 = doubled). Lone wild readings are dropped first."""
import json, sys
from pathlib import Path
import numpy as np


def lone(hz, w=30, far=8):
    """Drop readings which stand alone: runs of up to 5 frames further than `far` st from the median of the .3 s on both sides (hissing consonants)."""
    h = hz.copy(); v = np.flatnonzero(h > 0)
    if len(v) < 10: return h
    s = 12 * np.log2(h[v] / 100)
    for r in np.split(np.arange(len(v)), np.flatnonzero((np.diff(v) > 2) | (np.abs(np.diff(s)) > 5)) + 1):
        if len(r) > 5: continue
        q = np.r_[max(0, r[0] - w):r[0], r[-1] + 1:min(len(v), r[-1] + 1 + w)]; q = q[np.abs(v[q] - v[r[0]]) < w + 5]
        if len(q) >= 8 and abs(np.median(s[r]) - np.median(s[q])) > far: h[v[r]] = 0
    return h


def path(hz, odd, ref, prior=.08, top=560, far=.08):
    hz = lone(hz); v = np.flatnonzero(hz > 0); s = 12 * np.log2(hz[v] / 100); L = np.stack([s, s + 12], 1); d = L - ref[v][:, None]
    E = np.stack([.1 * np.clip(odd[v] - 6, 0, 10), prior + 99. * (2 * hz[v] > top)], 1) + far * np.maximum(0, np.maximum(d - 4, -d - 8))  # low speech is common, so more room below
    D = np.zeros((len(v), 2), int); c = E[0].copy(); w = np.exp(-(np.diff(v) - 1) * .01 / .4)
    for i in range(1, len(v)):
        t = c[:, None] + w[i - 1] * np.maximum(0, np.abs(L[i][None] - L[i - 1][:, None]) - .5); D[i] = t.argmin(0); c = t.min(0) + E[i]
    k = np.zeros(len(v), int); k[-1] = c.argmin()
    for i in range(len(v) - 1, 0, -1): k[i - 1] = D[i, k[i]]
    out, cr = hz.copy(), np.zeros(len(hz), np.uint8); out[v] = 100 * 2 ** (L[np.arange(len(v)), k] / 12); cr[v] = k == 1; return out, cr


if __name__ == "__main__":
    O = Path(sys.argv[1])
    for n in sys.argv[2:]:
        play, act = ("dulska", int(n.split("_")[1]) - 1) if "dulsk" in n else ("rozmowy", 0); hz = np.load(O / f"{n}.pitch.npz")["hz"]; ref = np.zeros(len(hz)); G = {}
        for r in map(json.loads, open(O / f"{play}.jsonl")):
            if r["act"] == act and r["words"]: G.setdefault(r["who"] if r["kind"] == "cue" else "narration", []).append((int(r["words"][0][1] * 100), int(r["words"][-1][2] * 100) + 40))
        ref[:] = 12 * np.log2(np.median(hz[hz > 0]) / 100)
        for w, g in G.items():
            v = np.concatenate([hz[a:b] for a, b in g]); v = v[v > 0]
            if len(v) > 100:
                for a, b in g: ref[a:b] = 12 * np.log2(np.median(v) / 100)
        out, cr = path(hz, np.load(O / f"{n}.voice.npz")["odd"], ref); np.savez(O / f"{n}.melody.npz", hz=out, creak=cr); print(n, "doubled %.1f %% of voiced frames" % (100 * cr[hz > 0].mean()))
