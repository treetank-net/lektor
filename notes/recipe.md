# What got us to bearable clips, and what of it carries to another language (2026-12-23)

Evidence is one listener, one film scene, 14 lines, Polish. "Carries over" is reasoning, not a test, until a second language is tried.

| # | Rule | How we learned it | Tied to Polish? |
|---|---|---|---|
| 1 | A model that speaks the target text straight in the actor's voice, not a neutral voice converted afterwards | blind, 2 lines: sounds 2.0 against 1.5 (0-2) | no, if the model knows the language |
| 2 | The original line itself as the voice sample carries the acting over | blind, 14 lines: closest to the original 9, old chain 4, general sample 1 | no |
| 3 | ...but the voice then drifts from line to line; a general sample holds it better (similarity 0.33-0.35 against 0.28-0.32) | the owner heard it in the scene, then measured | no |
| 4 | Make several takes and choose; never bend the pitch of a finished clip | blind, 2 lines: untouched 2/2/2, bent 2/1/1 (sounds/accent/audio) | no |
| 5 | Played lines follow the actor's melody, plain ones a neutral reading in the target language | the owner's objection on "They're coming to get you" | no, needs any neutral TTS |
| 6 | Translate the intent, not the words: a tag that asks for agreement, word order that puts the stress on the right word | his comments on 6, 20, 42, 52 | the rule no, the solutions yes |
| 7 | Cheap rejects: cut ending, lost word, wrong rise or fall at the end | faults he kept naming | no |
| 8 | Judge the whole scene, all lines dubbed | clips fine alone failed in the film | no |

What did not work as THE criterion: distance to the actor's melody (agreed with him on 5 of 7), real-or-synthetic classifier (prefers
flattened melody), Whisper confidence alone, naturalness scores (see dub-measure.md). So the plan is a chain of rejects plus a choice among
what is left, not one number for "good".

Test for another language without the owner: same scene, same rules, nothing tuned, one native speaker marks only the lines that bother
them. If most lines pass as they did in Polish, the recipe carries over.
