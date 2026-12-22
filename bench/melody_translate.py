"""Melody-aware translation (owner, 2026-12-22: "Idą po ciebie" is too short to carry the melody of "They're coming to
get you"; the translation should take the melody into account).

The translator gets, per English word: syllables, pitch movement (relative to the line: low / mid / high / PEAK,
rising / falling), lengthening, and the pauses; it is asked for a natural Polish line with a similar number of
syllables whose words line up with the English melody (the peak word's counterpart where the peak falls).

Usage (venv/edge: parselmouth): melody_translate.py VOCALS PLAN.json EN_WORDS.json OUT_DIR [--llm CMD]
Writes OUT_DIR/plan.json (same lines, new "say", "say_old"), OUT_DIR/en_words.json, OUT_DIR/melody.json.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prosody_transfer import load, stats, f0_track  # noqa: E402

PROMPT = """You are dubbing an old film into Polish. The Polish line is sung over the actor's original melody (we
move the Polish words onto the English words' pitch), so it must fit that melody as well as be natural Polish.
For each line you get the English text, the current Polish line, and the melody, word by word:
  word(syllables, pitch, movement[, long]) with pitch relative to the speaker: low / mid / high / PEAK; movement:
  rising / falling / flat; "| pause 0.4 s |" marks a silence.
Write a Polish line that:
- says the same thing, in natural spoken Polish a dubbing actor would say (no calques, no bookish words);
- has about as many syllables as the English (within 2), so nothing has to be rushed or stretched;
- puts the word that carries the meaning of the PEAK/high words where the English peak falls in the phrase, and
  keeps the pauses at the same places (a pause after a vocative or a short sentence stays);
- keeps names in their given spoken form; keeps the speaker's gender in Polish verb forms ({genders}).
{items}
Reply with only a JSON array of objects {{"id": int, "say": str, "syllables": int, "note": str}} (note: 3-8 words,
what you matched)."""


def syll_en(w):
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def syll_pl(text):
    return len(re.findall(r"i(?=[aeouyąęó])|[aeiouyąęó]", text.lower())) - \
        len(re.findall(r"i(?=[aeouyąęó])", text.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocals"), ap.add_argument("plan"), ap.add_argument("en_words"), ap.add_argument("out")
    ap.add_argument("--llm", default="claude -p --model sonnet")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.load(open(a.plan))
    enw = json.load(open(a.en_words))
    lines = {str(ln["id"]): ln for ln in plan["lines"]}
    gender = {k: ("female" if v["hz"] > 180 else "male") for k, v in plan["profiles"].items()}
    items, mel = [], {}
    for i, words in enw.items():
        ln = lines[i]
        s0 = ln["start"] - 0.3
        orig = load(a.vocals, s0, ln["end"] - ln["start"] + 0.6)
        so = stats(orig)
        t, f = f0_track(orig)
        durs = [e - s for _, s, e in words]
        mean_d = np.mean([d / max(syll_en(w), 1) for (w, _, _), d in zip(words, durs)]) if words else 0.2
        parts, peak_k, peak_v = [], None, -99
        for k, (w, s, e) in enumerate(words):
            m = (t >= s - s0) & (t <= e - s0) & (f > 0)
            v = 12 * np.log2(f[m]) - so["med"] if m.sum() >= 3 else None
            desc = [str(syll_en(w))]
            if v is not None:
                lvl = float(np.median(v))
                desc.append("high" if lvl > 2.5 else "low" if lvl < -2.5 else "mid")
                d = float(v[-min(len(v), 4):].mean() - v[:min(len(v), 4)].mean())
                desc.append("rising" if d > 2 else "falling" if d < -2 else "flat")
                if lvl > peak_v:
                    peak_k, peak_v = k, lvl
            else:
                desc.append("unvoiced")
            if (e - s) / max(syll_en(w), 1) > 1.6 * mean_d:
                desc.append("long")
            parts.append([w, desc])
            if k + 1 < len(words) and words[k + 1][1] - e > 0.25:
                parts.append(["|", f"pause {words[k + 1][1] - e:.1f} s"])
        if peak_k is not None and peak_v > 2.5:
            parts[[p[0] for p in parts].index(words[peak_k][0])][1][1] = "PEAK"
        melody = " ".join(f"| {p[1]} |" if p[0] == "|" else f"{p[0]}({', '.join(p[1])})" for p in parts)
        n_en = sum(syll_en(w) for w, _, _ in words)
        mel[i] = {"melody": melody, "syll_en": n_en, "syll_pl_old": syll_pl(ln["say"])}
        items.append(f"line {i} (speaker: {gender[ln['spk']]})\n EN: {ln['text']}\n PL now: {ln['say']} "
                     f"({syll_pl(ln['say'])} syllables; English has {n_en})\n melody: {melody}")
    prompt = PROMPT.format(genders=", ".join(f"{k} {v}" for k, v in gender.items()), items="\n".join(items))
    r = subprocess.run(a.llm.split(), input=prompt, capture_output=True, text=True, check=True).stdout
    new = {str(x["id"]): x for x in json.loads(re.search(r"\[.*\]", r, re.S)[0])}
    for i, ln in lines.items():
        if i in new:
            ln["say_old"] = ln["say"]
            ln["say"] = re.sub(r"\s*\|\s*pause[^|]*\|\s*", " ", new[i]["say"]).strip()
            mel[i].update(say_old=ln["say_old"], say=ln["say"], syll_pl=syll_pl(ln["say"]), note=new[i].get("note"))
    plan["lines"] = [ln for ln in plan["lines"] if str(ln["id"]) in enw]
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    shutil.copy(a.en_words, out / "en_words.json")
    (out / "melody.json").write_text(json.dumps(mel, ensure_ascii=False, indent=1))
    for i, m in mel.items():
        print(f"{i:>3} EN {m['syll_en']:2} | {m.get('say_old')} ({m['syll_pl_old']}) -> {m.get('say')} "
              f"({m.get('syll_pl')})  [{m.get('note')}]")


if __name__ == "__main__":
    main()
