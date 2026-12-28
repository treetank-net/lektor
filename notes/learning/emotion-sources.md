# What is written about acting emotions with breath and voice (2026-12-29)

Looked for because the owner asked for acting handbooks with advice on playing emotions. Read directly: the texts below (parts about emotions). Not found: a free Polish acting handbook with such advice (Boguslawski's "Mimika" not located).

- **Breath, posture, face recipes for actors (Alba Emoting, S. Bloch)**: description in a thesis chapter, https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=kent1239659033&disposition=inline . It quotes Bloch and co-authors. Anger: "breathe sharply in and out through the nose; keep your lips tightly closed and contract the lower jaw". Sadness and crying: "inhale in brief saccades through the nose and then exhale all the air in one expiratory movement through the open mouth, as in a sigh". Fear: sharp in-breaths through the open mouth, held. Matches what the owner said before these were found (teeth in anger, air in tearful speech).
- **P. Rodenburg, The Actor Speaks** (chapter): aggressive sounds "encourage the jaw to clench", which constricts the throat; the actor is told to keep the jaw released. Crying is prepared by sighing out, first silently, then with sound. https://media.smith.edu/media/assistivetech/atlibrary/02_rodenburg_stage2.doc
- **Banse and Scherer 1996** (14 emotions, professional actors, 223 clips; published numbers, z against the same actor). Mean pitch / loudness / length of articulation: hot anger +1.13 / +1.19 / -0.31; cold anger +0.16 / +0.52 / -0.14; sadness -0.32 / -1.16 / +1.04; despair +0.99 / +1.00 / +0.32; contempt -1.03 / -0.48 / +0.15.
  People recognised hot anger in 78 % of clips, cold anger in 34 %, contempt in 60 %, sadness in 52 %. So "anger" has to be at least two classes, and the cold one is hard for people too.
  https://psychologie.uni-bonn.de/en/department/departments/social-and-legal-psychology/uploads-fuer-die-allgemeine-i/1996bansescherer_acoustic-profiles-in-vocal-emotion-expression.pdf/@@download/file/1996BanseScherer_Acoustic%20Profiles%20in%20Vocal%20Emotion%20Expression.pdf

# Can the meter hear it? (measured, `bench/voice_meter.py`)

nEMO only as a check of the instruments: 9 speakers, same sentence, emotion minus neutral, in the speaker's own neutral spreads; (k/9) = speakers going the same way. Quiet studio clips; not valid for the noisy film.
- sadness: clear tone (CPP) -0.42 (8/9), softer +0.67 (7/9), pitch shake +0.16 (8/9), vowels fade out more +0.17 (8/9). Agrees with the owner: tearful = more air, unsteady. The effects are small except softness.
- anger: harder voice (tilt -0.85, 8/9), clear tone +0.70 (7/9), sharper s and z +0.38 (9/9), faster +0.98 (8/9), jaw MORE open +0.47 (8/9). On average this is shouted anger; "through the teeth" is not seen in the mean and may hide in some clips.
- H1-H2 is no measure of air here: it rises in anger and fear, not in sadness.
- "Through the teeth": the jaw measure (F1 against the neutral sentence) picked six clips; the owner hears it in NONE of them. **Dropped**: a low F1 is not speaking through the teeth, and there is still no sure example.

# The owner's own cues in those six clips, measured (`bench/anger_cues.py`; remarks on single clips stay in `~/.cache/lektor-bench/learn/heard-nemo.jsonl`)

| what they heard | what the numbers show against the neutral version |
|---|---|
| a rushed first word | 11 % shorter than the pace of the rest explains, and moving over 7.9 st instead of 1.5 |
| preposition and noun run together | the preposition 16 % shorter, no break after it (loudness step 1.5 dB instead of 12) |
| a hard consonant | loudness jumps by 29.5 dB per 10 ms instead of 23.7, the only content word of that clip with a harder start |
| a melody shared by two clips with no obvious anger | high start (+3 st), then word by word down like a staircase (to -2 and -4), each word nearly level (2 to 3 st inside, neutral 5 to 8) |
| vibrato near the end | pitch swing 1.65 st instead of 0.46, movement 11 st instead of 4, on a lengthened word |
| a second pair run together | not clear: the words before are faster, the last one is 39 % longer |

The numbers were looked up after hearing where to look, so they show the meter CAN see these cues, not that the cues mean anger.
Over all 748 pairs of anger and neutral (9 speakers): 10 % shorter (8/9), last word longer than the rest explains (+10 %, 9/9), softer steps of loudness between sounds (-3.5 dB, 9/9; sadness +0.3, happiness -0.8), so words flow into each other;
this may partly be a louder background of breath, not checked. No common direction for vibrato, for the range inside words or for a rushed first word: these are separate ways of being angry, an average hides them.
**Way on:** a list of cues looked for one by one, each clip described by which it has, instead of one "anger" score. The staircase with level words also fits the lecturing tone of "cztery ściany i sufit" (Dulska, act I): look for it in the play first.
