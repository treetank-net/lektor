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
- "Through the teeth": in 16 % of 718 angry clips the jaw is more closed than in the same person's neutral sentence; 72 of them also have a harder voice. Six are on `listen/zeby` for the owner to judge; until then no claim that the meter hears it.
