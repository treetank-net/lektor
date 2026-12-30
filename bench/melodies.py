"""A pack of melodies a director (LLM or person) can order by name for a sentence: direction.s(..., melody="wonder").
Each: when = when to use it, pl = plain Polish name, at = heights (st against the middle of the sentence) at first | main (stressed syllable of the main word) | after (its next syllables) | last (stressed syllable of the last word) | end (last syllable). A list of several heights = a movement inside the syllable.
The syllables between keep the generator's own movement, moved to the line drawn between the points. long = vowel of the main word, end_long = last syllable, times. gap = the main word is the last one: `last` is skipped.
The shapes are written from general knowledge of Polish intonation (nuclear falls, rises, level tones), NOT measured in a corpus and not yet judged by the owner, unless `heard` says otherwise."""
PACK = {
 "ask_plain": dict(pl="zwykłe pytanie ze słowem pytającym", when="asks somebody and expects an answer", at=dict(first=1, main=[3, 5, 4], after=[1], last=[-1, -2], end=[-4, -6]), long=1.1),
 "wonder": dict(pl="zastanawia się, wątpi", when="a question to oneself, no answer expected: thinking aloud, looking around, doubting", at=dict(first=0, main=[2, 3.5, 3], after=[2], last=[0, -1], end=[-1, 0, 1]), long=1.4, end_long=1.6),
 "disbelief": dict(pl="nie dowierza, dopytuje", when="repeats or checks something hard to believe: 'WHICH row, did you say?'", at=dict(first=-1, main=[-2, 0, 4], after=[3], last=[1], end=[2, 5, 7]), long=1.3, end_long=1.6),
 "reproach": dict(pl="pytanie z wyrzutem", when="a question which is really a complaint", at=dict(first=2, main=[4, 7, 5], after=[3], last=[1, -2], end=[-4, -7]), long=1.4),
 "weary": dict(pl="znużone, dla podtrzymania rozmowy", when="an answer to somebody's grumbling, a change of the subject without energy", at=dict(first=1, main=[2, 2, 1], after=[0], last=[-1, -2], end=[-3, -3.5]), long=1.2, shift=-1),
 "plain": dict(pl="zwykłe stwierdzenie", when="information without a point", at=dict(first=1, main=[1, 3, 1], after=[0], last=[-1, -3], end=[-4, -6]), long=1.),
 "contrast": dict(pl="przeciwstawia", when="this one, not that one", at=dict(first=0, main=[1, 6, 2], after=[-2], last=[-3], end=[-5, -7]), long=1.4),
 "irony": dict(pl="ironia, przekąs", when="says the opposite of what he thinks", at=dict(first=2, main=[3, 6, 0], after=[-1], last=[-1, -3], end=[-4, -5]), long=1.8),
 "unfinished": dict(pl="ciąg dalszy nastąpi", when="the thought goes on: before a comma, a list", at=dict(first=0, main=[1, 3], after=[1], last=[0], end=[1, 3]), long=1.1),
}


def shape(name, P, k, l):  # -> per syllable: list of heights, or ("move", height) = keep the own movement around this height
    import numpy as np
    m = PACK[name]["at"]; n = len(P.syl); z, e = P.of(P.W[-1]); T = [None] * n; pts = {}
    if k: pts[0] = m["first"]
    if z not in (k, e): T[z] = m["last"]
    if e != k: T[e] = m["end"]
    T[k] = m["main"] if k != e else [*m["main"], *m["end"]]
    if k + 1 < n and k + 1 not in (z, e): pts[k + 1] = m["after"][0]
    pts |= {i: float(np.mean(t)) for i, t in enumerate(T) if t is not None}; x = sorted(pts)
    return [t if t is not None else ("move", float(np.interp(i, x, [pts[j] for j in x]))) for i, t in enumerate(T)]
