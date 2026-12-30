"""The card that comes with every clip: what may be wrong and where (the owner, 2026-12-29 23:08: tools made from my remarks, run on every clip; or clips come with a note of possible defects).
Usage: (venv/od) x BENCH FILE.wav TEXT [RAW.wav] -> prints the card, writes FILE.card.json | from code: card(file, text, raw)
SURE checks: damage done by our own tools (damage.py: 9 of 9 found, 0 of 7 false; the limits were set on the same clips, so a new voice still has to confirm it) and a cut end (limit -20 dB: finds 2 of the 3 we know, a tighter one lives in director.cut for raw takes, where the silence is clean).
Not here yet: a word not said (director.py pick has it).
HINTS (they do NOT separate good from bad: praised clips and the actress have them too): pitch jumps, climbs, long vowels. They only say where to listen first. On listen/krzyk the owner heard a break at 3 of the places named by jump/climb (hankA twice, posprzĄtaj once), none at one ('idź'), and one break was missed. Roughness is measured but no longer shown: he heard none where it pointed.
How it grows: a remark of the owner -> a measure -> his clip goes into the exam of damage.py or defects.py for good."""
import json, sys
from pathlib import Path
ARG = sys.argv[3:]; B = Path(sys.argv[2]); sys.argv = [*sys.argv[:3], "0", "1"]
import defects
from damage import LIMITS, damage
from sidon_check import worst
from melody_report import report
SAY = {"stretched": "głoska rozciągnięta {0} raza", "hole": "cisza {0} s tam, gdzie głos był ciągły", "bent": "melodia zmieniona o {0} półtonu"}


def card(f, text, raw=None, end="down"):
    m = defects.measure(f, text); sure, hint = [], []
    if m["cut"] > -20: sure.append("koniec ucięty: głos jeszcze brzmi")
    if raw:
        for k, (v, at) in damage(raw, f).items():
            if v >= LIMITS[k]: sure.append(SAY[k].format(v) + f", surowe ujęcie {at} s")
    if raw:
        for v, at in worst(raw, f, text):
            if v >= .35: hint.append(f"Sidon rozmył głos ({v}) w „{at}”")
    for k, limit, s in (("jump", 5, "skok tonu {0} półt."), ("climb", 8, "ton jedzie w górę o {0} półt. w jednej samogłosce"), ("long", 2.6, "samogłoska {0} raza dłuższa niż zwykle")):
        if m[k][0] >= limit: hint.append(s.format(m[k][0]) + f" w „{m[k][1].split(':')[0]}”")
    mel = report(f, text, end); hint += [f"melodia: „{k}” tylko {v} ({why})" for k, (v, why) in mel["marks"].items() if v < .5]
    c = dict(melody=mel["lines"], melody_total=mel["total"], file=str(f), text=text, sure=sure, listen=hint, top=m["top"], measures=m); Path(f).with_suffix(".card.json").write_text(json.dumps(c, ensure_ascii=False, indent=1)); return c


if __name__ == "__main__":
    c = card(Path(ARG[0]), ARG[1], ARG[2] if len(ARG) > 2 else None); print(Path(ARG[0]).stem, "| PEWNE:", "; ".join(c["sure"]) or "nic", "| POSŁUCHAJ:", "; ".join(c["listen"]) or "nic", "| góra", c["top"], "dB | melodia", c["melody_total"]); print("\n".join(c["melody"]))
