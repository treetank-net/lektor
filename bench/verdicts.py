"""The owner's verdicts as an answer key which survives a lost conversation: a copy of each clip that was judged, what was said, and why.
(files, line, verdict -2..2, what was heard, the reason). verdict: 2 golden, 1 good, 0 fine but not needed, -1 a fault, -2 bad. My reading of the owner's words, one listener.
Any rule learnt from a corpus has to agree with these, and must not be fitted to them. Usage: x BENCH -> notes/learning/verdicts.jsonl and BENCH/learn/verdicts/*.wav (never overwritten)"""
import json, shutil, sys
from pathlib import Path
from scene_full import B, T
H, O = B / "learn/hand", B / "learn/verdicts"; S = Path("/tmp/claude-1000/s/326970816835/scratchpad"); F = B / "listen/fragmenty"
V = [
 (H / "gold/0000.wav", 0, 2, "stress on 'powinna'", "a low, quiet, longer 'w'/'n' and a rise after them; the stress is made around the vowel, not by a louder vowel"),
 (H / "gold/0002.wav", 2, 2, "'No, już ósma'", "both versions accepted"),
 (H / "gold/0012.wav", 12, 2, "'zostały' stays 'zostały'", "the consonant next to a short vowel is not stretched too far"),
 (H / "gold/0015.wav", 15, 2, "'Ja nie.'", "one short sentence with its own fall and a pause after it"),
 (H / "gold/0044.wav", 44, 2, "'a dziadek się wściekł'", "words before go down, 'wściekł' starts at the top of a short vowel and falls steeply; its end dies away; long pause after"),
 (H / "gold/0045.wav", 45, 2, "'będziesz się smażył w piekle'", "threat: up on the stressed vowel, fall on the last"),
 (H / "auto-round1/0028.wav", 28, -1, "'siuebie'", "a climb inside a vowel after a voiceless consonant"),
 (H / "auto-round1/0031.wav", 31, 1, "'kupę' very good, but 'wydajemy' rough", "vowel lengthened to .2 s; roughness from pitch marks read an octave up"),
 (H / "auto-round1/0037.wav", 37, -2, "stress on 'sam'", "wrong word: would never stress it"),
 (H / "auto-round1/0041.wav", 41, -1, "'sensu' slides", "before a pause: slower, clear syllables, the first higher, no slopes, a natural fall"),
 (H / "auto-round2/0041.wav", 41, -1, "'sensu' better, the rest without melody", "a stress does not replace the melody of the rest"),
 (H / "auto-round2/0037.wav", 37, -1, "'ile' stressed alone", "'ile razy' is one group, both high"),
 (H / "auto-round3/0041.wav", 41, -1, "melody before 'sensu'", "nothing should happen before the stress, only after it"),
 (H / "auto-round3/0028.wav", 28, -1, "start of 'ty chyba narzekasz' lost", "the high start of the older clip was better"),
 *[(H / f"auto-round4/{i:04d}.wav", i, 2, "'beautiful, a very good round'", "melody before the stress kept, stress, fall after it") for i in (28, 31, 37, 41)],
 (S / "39-auto-as-heard.wav", 39, -1, "stress on 'kościele'", "wrong word; would stress another one or none"),
 (S / "53-auto-as-heard.wav", 53, -2, "'jhesteś okhropny'", "half whispered take, made worse by stretching; the place of the stress is right"),
 (H / "acc/0053.wav", 53, 0, "wooden, but everything fits together; more correct than all stressed versions since", "it follows the ACTOR's way of saying the line; the automat ignores the actor"),
 (F / "okropny-pl-7.wav", 53, -2, "'przestań' has no stress at all", "a short sentence left without any movement"),
 (F / "okropny-en-4.wav", 53, 1, "low, but the melody holds together", "coherence of the whole matters more than the height of one word"),
 (F / "okropny-en-4b.wav", 53, 1, "best of its batch, still stiff: 'jesteś OKROPNY'", "wanted: 'przestań' stressed AND falling, 'jesteś okropny' one falling-rising line, not a flat run-up with one hill"),
 (H / "auto/0039.wav", 39, 1, "good", "'no co ty' falls over three words, 'modlić' stressed, a pause, then a decided falling 'chodź'"),
 (H / "auto/0023.wav", 23, 1, "accent not pushy", "topic high, calm fall; the strong version meant 'yes, it was me who fixed it'"),
 (H / "auto/0026.wav", 26, -1, "'było' buzzes in the 'y' instead of a stress", "a rise forced into a short, weak vowel; 'późno' itself is good"),
 (H / "auto/0004.wav", 4, 1, "fine", "stress on the number"),
 (H / "auto/0040.wav", 40, 0, "would not stress 'dawno', but it sounds good", "more than one word can carry the line"),
 (H / "acc/0033.wav", 33, -1, "'no' confirms", "a 'no' which opens an announcement must not fall by itself"),
]
if __name__ == "__main__":
    O.mkdir(exist_ok=True); R = []
    for f, i, v, heard, why in V:
        n = O / (f"{i:04d}-{f.parent.name}.wav" if f.stem.isdigit() else f"{i:04d}-{f.stem}.wav")
        if not n.exists(): shutil.copy(f, n)
        R.append({"clip": n.name, "line": i, "text": next(t[5] for t in T if int(t[0]) == i), "verdict": v, "heard": heard, "why": why})
    (Path(__file__).parent.parent / "notes/learning/verdicts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R)); print(len(R), "verdicts", len(list(O.glob("*.wav"))), "clips")
