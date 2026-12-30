# Goals, and what we do not know (the owner, 2026-12-30 09:57)

One of the goals is to remove uncertainty. Every unknown below has a way to settle it; a mark which was not checked
against the owner's ear is a guess, and is called one.

## THE GOAL (set by the owner, 2026-12-30 17:44)
> In our finished program, in the cemetery scene, at least 8 of 10 Polish lines sound like the same actor, and melody and pronunciation do not get worse; melody and the stress of words count too, they must be chosen right.

Measured with `bench/goal.py` on the clips `lektor` itself makes (clips over 1.2 s for the voice, all clips for the rest). State when it was set, `learn/direct3`:
voice like the actor (`voice_like.py` >= .38, never softened): 4 of 43; stress on an ordered word 43 of 56; not flat 50 of 56; tempo right 47 of 56. Target: 80 % each, none lower than now.
The judge is the owner's ear: 10 lines beside the original, 8 times "yes, that is him". If the numbers say yes and he says no, the numbers are wrong.

## Unknown
| # | Question | State | How to settle |
|---|---|---|---|
| U1 | Do the raw takes have defects before we touch them? | jump/climb/long are measured, but they also point at praised clips; only damage by our own tools and a cut end count as sure | the owner marks good and bad lines on `listen/noc`; count how often each measure agrees |
| U2 | Do takes which fit the melody worse have fewer defects? | not looked at; the choice mixed both into one mark | keep two marks apart, clean and fitting, for every take; compare over all takes |
| U3 | Which take is the best one to EDIT? | unknown; the night's choice was for the best take as it is | correct every take without an unrepairable defect, choose after the correction |
| U4 | Does our melody tool leave saw-like edges which Sidon does not repair? | suspected by the owner (the "Idą po ciebie, Barbaro" clips) | measure edges of the pitch and loudness curve raw / corrected / cleaned; listen to the worst places |
| U5 | Are the marks of melody_report right outside one sentence? | limits set on twelve clips of one sentence | the same list from U1 |
| U6 | How much can be decided without an LLM? | unknown | the same takes, the same tools, goals once from an LLM director and once from punctuation and word lists; both on one page |

## Goals
1. **A director's pass**: an LLM reads the scene and says "here it must sound like this; there not like Z but like U; stress on W"; the tools carry it out. The same tools must also run as an ordinary step of the program, on every clip, with or without an LLM.
2. **Highest quality first, degraded afterwards**: the voice is made as good as we can, and only then given the noise, band and room of the film. The clean version always stays.
3. **The line fits its situation**: the music and background which we turn down must go on playing under the Polish line, or be rebuilt, above all where our line does not fall into the natural pause of the original.
5. **The source clip directs** (owner, 2026-12-30 12:05-12:32): the original voice first, then the picture, then the text. The translating LLM gets the whole context (frames, the actor's delivery, neighbours) and writes a Polish script WITH notes on the melody (`bench/screenwriter.py`). The program must be able to do the whole job alone; an LLM or a person may override single decisions.
6. **A range, not perfect single lines**: version 1 has a set of emotions and melodies it can play (`bench/melodies.py`), and the automat or the LLM picks them. The owner is not to be asked about the emotion of single sentences; what counts is putting it all together from the source clips.
4. **Rebuilding voice quality** (Sidon now) must not hide defects: reject before cleaning.

## First numbers (2026-12-30, 127 raw takes of the NotLD scene; our own marks, not the owner's ear)
- U2: clean and fitting marks of raw takes go their own ways (rank correlation .10, 0 = no relation); on 14 of 47 lines the best fitting take was not the cleanest. So two marks, and the choice after the correction.
- U3: choosing after the correction took another take than the night's choice on 17 of 47 lines (LLM director), 14 (no LLM).
- U6: fit to the goals, 0..1, higher = better: best raw .59 -> .82 with the director's goals, .55 -> .78 with punctuation only. The correction is made towards the same goals it is marked on, so this shows the tools work, not that it sounds better.

## The correction did not work on low voices (found 2026-12-30, after the owner heard no stress on "światła")

- The page was assembled correctly (each clip found in the film's sound at its place, similarity 1.0).
- The marks of the voice's vibrations came from a function with a lower limit of 100 Hz, made for the actress. Johnny speaks at about 85-100 Hz: below the limit there were no marks, or marks of noise at about 500 Hz. The correction then did nothing, or the tone came out at half of what was asked (71 Hz instead of about 140).
- "światła" (height of the vowel against the middle of the sentence, semitones, asked for up to +4): raw -2, corrected before the fix -5, after the fix +3.
- Two ways the program hid it: a stressed vowel without a measurable tone got no mark at all (now .3, a doubt), and nothing compared the tone we got with the tone we asked for (now `obey` = share of voiced moments more than 2 semitones off, part of the clean mark).
- So the first page (`listen/scena-rezyser`) says little about stress in Johnny's lines, and its numbers for U6 are to be replaced.
- The owner on that page: melody much more natural than without correction, pauses fall more naturally and so fit the lips better, small audio defects from the processing, still not ideal.
