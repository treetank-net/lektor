"""Polish written syllables, one per vowel nucleus, with Polish onset maximisation.

  pl_syllables(word)       -> ["czło", "wiek"]   (concatenation == cleaned lowercase word)
  pl_syllables_nuc(word)   -> [("czło", 3), ("wiek", 2)]   (offset of the nucleus letter inside the syllable)
  python bench/pl_syl.py   runs the self-test

Units: the digraphs ch cz dz dź dż rz sz are one consonant; "i" before a vowel is not a nucleus but softens the
consonant before it (ci, si, zi, ni, dzi, mi, wi, bi...), so C+i is one unit ("dzie-ci", "u-mie-rać"); "i" before
a vowel at the start of a word or after a vowel is a "j"-like consonant unit. Every other vowel letter
(a e i o u y ą ę ó) is a nucleus ("na-u-ka": "au" stays two syllables, as in word_prosody.pl_vowel_pos).

Split between two nuclei: no consonant -> cut after the first vowel; one unit -> it opens the next syllable;
a cluster of 2+ units -> all of it opens the next syllable (onset maximisation), except that a sonorant
(r l ł m n ń j) at the start of the cluster stays (a run of them stays: "garn-czka") in the closing syllable ("Bar-ba-ro", "pol-ski", "czę-sto-tli-wo-ści").
Word-initial and word-final consonants belong to the first and last syllable.
Known limits: prefix boundaries are not detected ("od-zy-skać" comes out "o-dzy-skać"; "mar-znąć" -> "ma-rznąć").
"""
import re

VOWELS = "aeiouyąęó"
DIGRAPHS = ("ch", "cz", "dz", "dź", "dż", "rz", "sz")
SONORANTS = set("rlłmnńj")


def clean(word):
    return re.sub(r"[^\wąćęłńóśźż]", "", word.lower())


def _units(w):
    """-> [(text, is_nucleus)]"""
    out, k = [], 0
    while k < len(w):
        c = w[k]
        if c in VOWELS:
            glide = c == "i" and k + 1 < len(w) and w[k + 1] in VOWELS
            if glide and out and not out[-1][1]:
                out[-1] = (out[-1][0] + c, False)  # C+i before a vowel: one soft consonant
            else:
                out.append((c, not glide))
            k += 1
            continue
        d = w[k:k + 2]
        if d in DIGRAPHS:
            out.append((d, False))
            k += 2
        else:
            out.append((c, False))
            k += 1
    return out


def pl_syllables_nuc(word):
    w = clean(word)
    u = _units(w)
    nuc = [k for k, (_, v) in enumerate(u) if v]
    if len(nuc) <= 1:
        if not w:
            return [(word, 0)]
        off = sum(len(t) for t, _ in u[:nuc[0]]) if nuc else 0
        return [(w, off)]
    cuts = []  # unit index where each next syllable starts
    for a, b in zip(nuc, nuc[1:]):
        cl = list(range(a + 1, b))
        if len(cl) <= 1:
            cuts.append(a + 1)
        elif u[cl[0]][0] in SONORANTS:
            j = 1  # leading sonorants stay ("garn-czka"), at least one unit opens the next syllable
            while j < len(cl) - 1 and u[cl[j]][0] in SONORANTS:
                j += 1
            cuts.append(cl[j])
        else:
            cuts.append(cl[0])
    pts = [0] + cuts + [len(u)]
    out = []
    for j, (x, y) in enumerate(zip(pts, pts[1:])):
        s = "".join(t for t, _ in u[x:y])
        off = sum(len(t) for t, _ in u[x:nuc[j]])
        out.append((s, off))
    return out


def pl_syllables(word):
    """A Polish word split into written syllables, one per vowel nucleus (see the module doc)."""
    return [s for s, _ in pl_syllables_nuc(word)]


TESTS = """
ucho u-cho
zaczyna za-czy-na
umierać u-mie-rać
człowiek czło-wiek
Barbaro bar-ba-ro
polski pol-ski
ciebie cie-bie
częstotliwości czę-sto-tli-wo-ści
dzieci dzie-ci
wrócimy wró-ci-my
historia hi-sto-ria
interesuje in-te-re-su-je
Ucho, u-cho
mnie mnie
w w
nauczyciel na-u-czy-ciel
marzec ma-rzec
dżungla dżun-gla
pszczoła pszczo-ła
ziemia zie-mia
linii li-nii
wiadomość wia-do-mość
dźwięki dźwię-ki
różnej ró-żnej
wykrywa wy-kry-wa
kochanie ko-cha-nie
jabłko ja-błko
Anna an-na
państwo pań-stwo
zoologia zo-o-lo-gia
idziemy i-dzie-my
siedzieć sie-dzieć
mówię mó-wię
rzeczywistość rze-czy-wi-stość
garnczka garn-czka
"""


def _selftest():
    bad = 0
    for line in TESTS.strip().splitlines():
        word, want = line.split()
        got = "-".join(pl_syllables(word))
        ok = got == want and "".join(pl_syllables(word)) == clean(word)
        n = [s[o] for s, o in pl_syllables_nuc(word)]
        ok = ok and all(c in VOWELS for c in n) or (got == want and not any(c in VOWELS for c in clean(word)))
        if not ok:
            bad += 1
            print(f"FAIL {word}: {got} (want {want}), nuclei {n}")
    print(f"{len(TESTS.strip().splitlines()) - bad}/{len(TESTS.strip().splitlines())} ok")
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if _selftest() else 0)
