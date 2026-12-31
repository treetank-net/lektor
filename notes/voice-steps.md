# How big a step of voice an ear hears (2026-12-31)

Asked by the owner after `listen/podobienstwo`: the steps of the likeness knob were not heard in every clip.

## Published

- Smallest difference heard, normal hearing: **1.95 semitones of pitch, 1.73 of formants** (vocal-tract length); 70.7 % right, three sounds side by side ([Gaudrain and Baskent 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5839701)). Both at once add up as a distance, not as a sum (their data: 1.63 and .52 give 1.71). Syllables, not sentences.
- Men against women there: pitch 12 semitones, formants about 3.6. So between real people pitch moves about three times as far as formants.
- "Another person" when judged for whether one speaker could have said both: 25 % of tract length (our conversion 3.9 semitones), 45 % of pitch (6.4) ([Gaudrain et al. 2009](https://www.isca-archive.org/interspeech_2009/gaudrain09_interspeech.html), abstract only).
- Known voices: formants moved by up to 5 % (.84 semitone) keep the person almost whole, past 10 % (1.65) lose them; pitch is far more robust, not wholly lost until about 50 % ([Kuwabara 2003](https://www.isca-archive.org/eurospeech_2003/kuwabara03_eurospeech.pdf); few listeners).

## What it means here (our conversion: sqrt((pitch/1.95)^2 + (formants/1.73)^2), 1 = the threshold)

- `half` (.5 and .5 semitone) = .39, `low` (1 and 1) = .77: both UNDER the threshold.
- Measured (`bench/moved_heard.py`), and the generator does not carry the pitch of the sample over: at `low` the pitch of the recordings moved by -2.0 (Harry), -.3 (Ben), -.1 (Tom) semitones instead of -1, -1, +1; the formants did move about as much as in the samples (-.7 of -.8, -.4 of -.5, +.7 of +.4; a rough measure which reads less than the true 1).

## Moving the finished recording instead of the sample (`bench/moved_after.py`, six lines, two a man, 21:20)

Steps: pitch 1 + formants .5 semitone (.59 of the threshold), pitch 2 + formants 1 (1.18: over it). Each man always one way (Harry, Ben down, Tom up).

| | likeness to the actor (higher = closer) | pitch really moved, Harry / Ben / Tom |
|---|---|---|
| not moved | .44 (another man .22) | 0 |
| step 1 | .35 (.18) | -1.0 / -1.2 / +.8 |
| step 2 | .24 (.20) | -2.0 / -2.0 / +1.8 |

Lower in 6 of 6 lines at each step: .092 (.077 to .107), .115 (.080 to .148). Every line moves by about the same (spread .1-.2 semitone). Nothing is spoken again, so changing the level needs no generator. Price: at step 2 one of six lines (10, Tom) is nearer to another actor. Not known: whether 2 semitones of pitch still sound natural (the owner's limit of 1 was heard on moved SAMPLES). Page `listen/podobienstwo-2`.
