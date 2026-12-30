"""Stress marks in the generator's phonetic input (X-Voice, espeak IPA, phones joined with |, words with spaces): the ordered words keep the full mark.
mark(ipa, targets, how): low = other full marks become secondary, none = they are taken away, long = none + the stressed vowel of the ordered word marked long."""
import re
V = "aɛiɔuɨeoɐə"; bare = lambda w: re.sub(r"[ˈˌː|]", "", w)


def mark(ipa, targets, how="none"):
    W = ipa.split(" "); hit = set()
    for t in targets:
        t = bare(t); same = [i for i, w in enumerate(W) if bare(w) == t] or [i for i, w in enumerate(W) if t and t in bare(w)]  # espeak may glue a short word to the next one
        if same: hit.add(next((i for i in same if i not in hit), same[0]))
    if not hit: return ipa  # the word was not found: nothing is touched
    for i, w in enumerate(W):
        if i not in hit: W[i] = re.sub(r"\|+", "|", w.replace("ˈ", "ˌ" if how == "low" else "")).lstrip("|")
        elif "ˈ" not in w: W[i] = re.sub(f"([{V}])(?=[^{V}]*$)", r"ˈ\1", w, count=1)  # a word espeak left without stress ("nie", "ty")
        if i in hit and how == "long": W[i] = re.sub(f"(ˈ[^{V}]*[{V}])(?!ː)", r"\1ː", W[i], count=1)
    return " ".join(W)
