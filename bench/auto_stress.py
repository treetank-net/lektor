"""An automat for stress: the rules of notes/recipe.md, learnt with the owner on lines 0, 2, 12, 15, 44, 45, applied to lines nobody has touched, with no correction by hand or ear.
Only PLAN (which words are stressed) is a decision, made from the text before any sound was looked at. Borders of sounds are found from the spectrum.
Usage: x BENCH clips [k n] -> learn/hand/auto | x BENCH base | x BENCH one mix (the word "one" is read by scene_full)"""
import shutil, sys
import numpy as np
import voice_tools
import scene_notes
from abs_loop import words_of
from pl_syl import pl_syllables
from scene_directed import align
from scene_full import B, T
from scene_hand import D, level, nucleus
from scene_notes import VOW, play, source
from waves import MED
# line: (main stress, other stressed words). 37 was "sam" in round 1: "I would never stress that" (owner); now the question word.
PLAN = {28: ("siebie", ["narzekasz", "posłuchać"]), 31: ("kupę", ["roku", "wydajemy", "forsy"]), 37: ("razy", ["kupiliśmy", "sam"]), 41: ("sensu", ["chodził", "kościoła"])}
# 2026-12-28: ten more lines, words again chosen from the text alone, before listening or measuring
PLAN |= {4: ("trzy", ["drogi"]), 23: ("porządku", ["stacja"]), 26: ("późno", ["było", "wcześniej"]), 30: ("zeszłego", ["roku"]), 33: ("usychają", ["dozorca", "wyrzuca"]), 35: ("nowy", []),
         39: ("modlić", ["chodź"]), 40: ("dawno", ["kościele"]), 50: ("nadal", ["boisz"]), 53: ("okropny", [])}
TAKE = {53: "learn/okr/en-4.wav"}  # owner: the scene's take is half whisper ("jhesteś okhropny"), the "full" one has an English r; new takes, a Polish line of hers as the sample, chosen by voice and F3 of the r (takes_r.py)
TOPIC = {23: "radiem"}  # what the sentence is about, against what comes next ("not the radio, the station"): it is high, and the main word only falls calmly.
# With the full stress on "porządku" it meant "yes, it was me who mended the radio" (owner, 2026-12-28)
ALSO = {35: "wyczyści"}  # a second accent before the main one, over the clip's own melody
# Short sentences and opening words around the main one need a movement of their own (owner, 2026-12-28 22:04): heights by syllable, stretch of the first vowel.
SHORT = {33: {"no": ([[1, 2, 3, 3]], 1)},  # a "no" which announces, not one which confirms: it leads up to the next word instead of falling
         35: {"tak": ([[6, 3, -3]], 1.3)}, 39: {"chodź": ([[8, 8, 3, -4]], 1.4)},
         53: {"przestań": ([[3, 6], [0, -6]], 1.5), "jesteś": ([[-1], [0]], 1), "okropny": ([[-3, -6], [2, 5], [-3, -8]], 1)}}  # the take is low as a whole (-6 to -10 st): up to her usual height it fell apart
PAUSE = {39: ("chodź", .4)}  # more silence before this word, s
OTHER = {39: "learn/one/vc-out/0039-one-1.wav"}  # the words from PAUSE on come from this take: in the scene's one "chodź" has almost no clean voice
FINE = {50}  # good as it was, a stress is correct but not needed: the scene's clip stays
GROUP = {37: "ile"}  # said in one breath with the main word, both high: "ile razy" (owner, round 3)
CLOSED = set("pktfsśćcxh")  # voiceless: nothing to lower or lengthen
F, HOP = 1024, .005


class Sound:
    """Energy of the voice band and speed of change every 5 ms, and the places of the vowels."""
    def __init__(s, M, who, W):
        sr = int(M.sampling_frequency); x = np.pad(M.values[0], F); n = int(.025 * sr); s.t = np.arange(0, M.xmax, HOP); w = np.hanning(n)
        P = np.array([np.abs(np.fft.rfft(x[int(t * sr) + F - n // 2:][:n] * w, F)) ** 2 for t in s.t]); f = np.fft.rfftfreq(F, 1 / sr); db = lambda a, b: 10 * np.log10(P[:, (f >= a) & (f < b)].sum(1) + 1e-7)
        s.mid, s.low, s.hiss = db(300, 3500), db(60, 500), db(3500, 7500); e = np.geomspace(150, 6000, 21); m = np.array([db(a, max(b, a + 60)) for a, b in zip(e, e[1:])]).T; m = np.maximum(m, m.max() - 60)
        d = np.zeros(len(s.t)); d[2:-2] = np.sqrt(((m[4:] - m[:-4]) ** 2).mean(1)); s.flux = np.convolve(d, np.ones(3) / 3, "same")
        p = M.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=(2.6 if who == "S1" else 2.) * MED[who, 1]); v = np.array([p.get_value_at_time(t) for t in s.t]); s.voiced = v == v
        L = align(M, W)[1]; s.syl = []  # word, syllable in the word, text, letter of the vowel, aligned time of the vowel, of the first letter
        for j, wd in enumerate(W):
            k = 0
            for q, y in enumerate(pl_syllables(wd)):
                u = [a for a, c in enumerate(y) if c in VOW]
                if u: s.syl.append((j, q, y, k + u[-1], L[j][k + u[-1]], L[j][k]))
                k += len(y)
        pk = []
        for r, nx in zip(s.syl, [*s.syl[1:], None]):  # not further than half the way to the next vowel
            a, b = max(r[4] - .03, pk[-1] + .05 if pk else 0), min(r[4] + .08, (r[4] + nx[4]) / 2 if nx else 1e9); k = np.where((s.t >= a) & (s.t <= max(b, a + .02)))[0]; pk.append(float(s.t[k[np.argmax(s.mid[k])]]))
        i = [int(round(v / HOP)) for v in pk]; s.cons = []; s.vow = []; edges = []
        for a, b in zip(i, i[1:]):  # the consonants between two vowels: where the band is below half of the dip
            m = a + int(np.argmin(s.mid[a:b + 1])); h = (s.mid[m] + min(s.mid[a], s.mid[b])) / 2; c0 = c1 = m
            while c0 > a and s.mid[c0] < h: c0 -= 1
            while c1 < b and s.mid[c1] < h: c1 += 1
            edges.append((c0, c1))
        def side(a, st):
            while 0 < a < len(s.t) - 1 and s.mid[a] > s.mid[i[0 if st < 0 else -1]] - 12: a += st
            return a
        s.vow = list(zip([side(i[0], -1)] + [c[1] for c in edges], [c[0] for c in edges] + [side(i[-1], 1)])); s.cons = edges

    def steady(s, a, b, voiced=False, most=.6):
        """The part of [a, b] in which the sound changes least: at least .015 s, at most `most` of it. None, if there is no voice."""
        k = np.arange(a, b + 1)
        if voiced: k = k[s.voiced[k] & (s.hiss[k] < s.low[k])]
        if len(k) < 4: return None
        k = np.arange(k[0], k[-1] + 1)[1:-1]; m = k[int(np.argmin(s.flux[k]))]; n = max(3, int(most * len(k))); lo = hi = m
        while hi - lo < n:
            L, R = (s.flux[lo - 1] if lo > k[0] else 1e9), (s.flux[hi + 1] if hi < k[-1] else 1e9)
            if min(L, R) > 1e8: break
            if L < R: lo -= 1
            else: hi += 1
        return (float(s.t[lo]), float(s.t[hi])) if hi - lo >= 2 else None


def between(S, W, q):
    """The letters between the vowels of syllables q and q + 1."""
    (j, _, _, a, *_), (m, _, _, b, *_) = S.syl[q], S.syl[q + 1]; return set(W[j][a + 1:b] if j == m else W[j][a + 1:] + W[m][:b])


def recipe(i, S, W, comma, fresh=False):
    """comma = a pause follows the main word; fresh = one comes right before it, so the syllable before belongs to another breath and is left alone."""
    main, minor = PLAN[i]; n = len(S.syl); base = np.linspace(.5, -2, n)
    if comma: q = max(k for k, r in enumerate(S.syl) if r[0] == W.index(main)) + 1; base = np.r_[np.linspace(1, 0, q), np.linspace(1, -2, n - q)]  # every clause starts high again (round 3: "the rest has no melody")
    note = [[round(float(b), 1)] for b in base]; dur, said = [], []; add = lambda r, v: r and dur.append((*r, v))
    at = {}
    for w in [main, *minor]:
        j = W.index(w); s = pl_syllables(w); own = [k for k, r in enumerate(S.syl) if r[0] == j]; v = nucleus(w)[0]
        if w.endswith(("śmy", "ście")) and len(own) > 2: own_st = own[-3]
        else: own_st = next(k for k in own if S.syl[k][3] == v)
        at[w] = own_st, own[-1]
    end = lambda j: j == len(W) - 1
    for w in minor:  # several smaller accents, 2-3 st, each with its own fall after it
        k, l = at[w]; h = (4.5 if comma else 3.5) if W.index(w) < len(W) - 1 else 1.; note[k] = [round(base[k], 1), round(base[k] + h, 1)]
        if end(W.index(w)) and l > k: note[k], note[l] = [3.5, 0] if comma else [-1, -3], [-7.5]  # the end of a statement falls
        elif end(W.index(w)): note[k] = [-1, -5]
        elif l > k: note[l] = [round(base[l] - 1, 1)]
    k, l = at[main]
    if k and not fresh: note[k - 1] = [-2, -4.5]; add(S.steady(*S.vow[k - 1], voiced=True), 2.)  # the syllable before: low and long, but never a whispered vowel: a longer whisper is an "h"
    if end(W.index(main)) and k == l:  # the last word: the peak at the very start of the vowel, then a deep fall
        for q, r in ((k - 2, -1), (k - 3, 0)):
            if q >= 0 and len(note[q]) == 1: note[q] = [r]
        note[k] = [10, 11, 12, 5, -5]; add(S.steady(*S.vow[k]), 1.5)
    elif end(W.index(main)):  # a longer last word, as "w piekle": up on the stressed syllable, the last one falls
        soft = k and between(S, W, k - 1) - CLOSED - {"i"}; note[k], note[l] = [1, 6] if soft else [4, 6], [-1, -6]; add(S.steady(*S.vow[k], voiced=True), 1.8)
        if soft and not between(S, W, k - 1) & set("bdgr"): add(S.steady(*S.cons[k - 1], voiced=True, most=.5), 2.)
    elif comma:  # before a pause ("sensu,"), round 2: no slides, both syllables clear, the stressed one longer and higher, the last one just falls; it is not lengthened ("sensuuuu")
        if k and not fresh: note[k - 1] = [-2]
        note[k], note[l] = [5, 5], [0, -2, -5]; a, b = S.vow[k]; c = b - int(.35 * (b - a))
        if S.syl[k][2][-1] in "mnłlr" and (b - a) * HOP > .12: add(S.steady(a, c, True, .5), 1.7); add(S.steady(c + 1, b, True, .5), 2.2)  # the vowel and the "n" which closes its syllable
        else: add(S.steady(a, b, True), 1.8)
    else:  # inside the sentence: from below, up at the end of the vowel; the last syllable long with a deep fall
        soft = k and between(S, W, k - 1) - CLOSED - {"i"}; note[k] = [-3, 1, 6] if soft else [4, 6]  # the climb needs a voiced consonant to happen in ("win"); in a short vowel alone it blurs ("siuebie")
        if l > k: note[l] = [4.5, 1, round(base[min(l + 1, n - 1)] - 1.5, 1)]; add(S.steady(*S.vow[l]), 1.4)  # down to where the next word starts; the dive to -8 with a 2.2x vowel was heard as a break after the word
        for q in (k - 1, k):  # voiced consonants on both sides of the stressed vowel
            if 0 <= q < len(S.cons) and between(S, W, q) - CLOSED - {"i"}: r = S.steady(*S.cons[q], voiced=True, most=.5); stop = between(S, W, q) & set("bdgr"); add(r, 1.3 if stop else 2.6); said += [] if stop else [(q, r)]  # a long "b" is heard as "m" ("siebie" -> "się mnie")
        if not any(r for _, r in said):  # nothing voiced around it: the vowel itself, as in "piekle", but not over .2 s in all
            r = S.steady(*S.vow[k], voiced=True); add(r, min(2.8, 1 + max(0, .2 - (S.vow[k][1] - S.vow[k][0]) * HOP) / (r[1] - r[0])) if r else 1)
    if i in GROUP:
        o = [q for q, r in enumerate(S.syl) if r[0] == W.index(GROUP[i])]; dur[:] = [d for d in dur if not any(S.t[S.vow[q][0]] <= d[0] <= S.t[S.vow[q][1]] for q in o)]; note[k] = [5, 6.5]
        note[o[0]] = [3.5, 4.5]; [note.__setitem__(q, [3.]) for q in o[1:]]; note[o[0] - 1] = [-1, -3]
    first = (o[0] if i in GROUP else k) - (0 if comma or fresh else 1)  # round 4: everything before the stress (and the low syllable in front of it) keeps the model's own melody
    for q in range(max(first, 0)): note[q] = [float("nan")]
    if comma and k: dur[:] = [d for d in dur if d[0] >= S.t[S.vow[k][0]]]
    for w, h in ((TOPIC.get(i), 5.), (ALSO.get(i), 4.5)):
        if not w: continue
        o = [q for q, r in enumerate(S.syl) if r[0] == W.index(w)]; q = next(q for q in o if S.syl[q][3] == nucleus(w)[0]); note[q] = [h - 2.5, h]; add(S.steady(*S.vow[q], voiced=True), 1.4)
        if q: note[q - 1] = [-1.]
        if q < o[-1]: note[o[-1]] = [h - 3, 0.]
    if i in TOPIC:  # no plateau and no long vowel: a small step up and a calm fall to the end of the clause
        a, b = (S.t[v] for v in S.vow[k]); dur[:] = [d for d in dur if not a <= d[0] <= b]; note[k - 1], note[k], note[l] = [0.], [2.5, 1], [-2, -5]
        for q in range(max(o) + 1, k - 1): note[q] = [round(1.5 - .5 * (q - max(o)), 1)]
    for w, (h, v) in SHORT.get(i, {}).items():
        o = [q for q, r in enumerate(S.syl) if r[0] == W.index(w)]; assert len(o) == len(h), (w, o, h)
        for q, x in zip(o, h): note[q] = list(x)
        if v > 1: a, b = (S.t[x] for x in S.vow[o[0]]); dur[:] = [d for d in dur if not a <= d[0] <= b]; add(S.steady(*S.vow[o[0]], voiced=True), v)
    dur.sort(); return note, dur, said


def one(i):
    if i in FINE: shutil.copy(D / "acc" / f"{i:04d}.wav", D / "auto" / f"{i:04d}.wav"); return
    t = next(t for t in T if int(t[0]) == i); W = words_of(t[5]); M = voice_tools.Sound(str(B / TAKE[i])).convert_to_mono() if i in TAKE else source(i, t[5]); sr = int(M.sampling_frequency)
    if i in TAKE: o = source(i, t[5]); M.values[:] = M.values * level(o.values[0], int(o.sampling_frequency)) / level(M.values[0], sr)  # as loud as the scene's take
    R = M if i in TAKE else voice_tools.Sound(str(D / "acc" / f"{i:04d}.wav")).convert_to_mono(); print("  same timing as the scene's clip: %.3f %.3f s" % (R.xmax, M.xmax)); assert abs(R.xmax - M.xmax) < .02  # the melody the owner knows as "before"
    if i in PAUSE:
        S = Sound(M, t[1], W); q = next(q for q, r in enumerate(S.syl) if r[0] == W.index(PAUSE[i][0])); a, b = S.vow[q - 1][1], S.vow[q][0]; g = float(S.t[a + int(np.argmin((S.mid + S.hiss)[a:b]))]); print("  pause put in at %.3f" % g); M, R = (scene_notes.cut(m, f"{PAUSE[i][1]}@{g}") for m in (M, R))
        if i in OTHER:
            o = voice_tools.Sound(str(B / OTHER[i])).convert_to_mono(); s = Sound(o, t[1], W); z = s.vow[q - 1][1]; z += int(np.argmin((s.mid + s.hiss)[z:s.vow[q][0]])); y = o.values[0][int(s.t[z] * sr):]; assert int(o.sampling_frequency) == sr
            last = np.where(np.abs(y) > .02 * np.abs(y).max())[0]; y = y[max(last[0] - int(.02 * sr), 0):last[-1] + int(.04 * sr)] * level(M.values[0], sr) / level(o.values[0], sr); h = int(.01 * sr); y[:h] *= np.linspace(0, 1, h); y[-h:] *= np.linspace(1, 0, h)
            M, R = (voice_tools.Sound(np.r_[m.values[0][:int((g + PAUSE[i][1]) * sr)], y], sr) for m in (M, R)); print("  from another take: %.2f s" % (len(y) / sr))
    S = Sound(M, t[1], W); note, dur, said = recipe(i, S, W, any(PLAN[i][0] + c in t[5].lower().rstrip(".") for c in ",."), any(c + " " + PLAN[i][0] in t[5].lower() for c in ",.")); k = next(q for q, r in enumerate(S.syl) if r[0] == W.index(PLAN[i][0]))
    for r, (a, b), p in zip(S.syl, S.vow, note): print("  %-6s vowel %.3f-%.3f (aligner %.3f) %s" % (r[2], S.t[a], S.t[b], r[4], p))
    print("  stretched", [(round(a, 3), round(b, 3), v) for a, b, v in dur], "voiced consonants", said)
    fix = {(r[0], r[3]): float(S.t[a]) + .02 for r, (a, b) in zip(S.syl, S.vow)}; ends = {q: float(S.t[b]) for q, (a, b) in enumerate(S.vow)}; assert all(a < b for (_, a, _), (b, _, _) in zip(dur, dur[1:]))
    if any(c + " " + PLAN[i][0] in t[5].lower() for c in ",."):  # a flat clause before the main one falls ("no co ty": "I would give it a downward slope", owner)
        p = R.to_pitch_ac(time_step=.005, pitch_floor=60.01, pitch_ceiling=2.6 * MED[t[1], 1]).selected_array["frequency"]; p = p[:int(S.t[S.vow[k - 1][1]] / .005)]; p = 12 * np.log2(p[p > 0]); span = float(np.subtract(*np.percentile(p, [90, 10]))); print("  clause before: span %.1f st" % span)
        if span < 3: note[:k] = [[round(float(v), 1)] for v in np.linspace(4, -2, k)]; note[k - 1] += [-5.]
    scene_notes.CAP = 13.; go = lambda c: play(M, t[1], t[5], " ".join(f"{r[2]}:" + ">".join(map(str, p)) for r, p in zip(S.syl, note)), D / "auto" / f"{i:04d}.wav", fix=fix, dur=dur, ends=ends, ceil=c, ref=R)
    if (a := go(None)) and go(1.75) > a: go(None)  # octave slips: try a lower ceiling, keep it only if it helps (it does for him, not for her)
    if W[-1] == PLAN[i][0] and W[-1][-1] in CLOSED: print("  a voiceless end: should die away (not written yet)")


if __name__ == "__main__":
    c = sys.argv[3]; (D / "auto").mkdir(exist_ok=True)
    if c == "base": shutil.copytree(D / "acc", D / "auto", dirs_exist_ok=True)
    elif c == "one": scene_notes.mix("auto")
    else: [one(i) for i in list(PLAN)[int(sys.argv[4]) if len(sys.argv) > 4 else 0::int(sys.argv[5]) if len(sys.argv) > 5 else 1]]
