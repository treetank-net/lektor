# TODO

One list instead of remarks spread over `STATUS.md`, `notes/` and `docs/` (collected 2027-01-01 23:25). Every item names where it comes from; `STATUS.md` stays the diary.
"new" = proposed on 2027-01-01, not ordered before. Order inside a part = proposed order.

## What we want to improve (the owner, 2027-01-02 13:12, settled 13:24)

1. **Quality of the quick voices without losing speed** (Piper is the weak part, the melody is right). Belongs here: the time of the full dubbing (about 82 min for 78 s without an LLM on the owner's card; part 3).
2. **Likeness of the voice without the big models** (Chatterbox, X-Voice): the profile of an actor put on a quick voice. Belongs here: characters told apart, above all with the quick voices.
3. **Natural melody from the original recording without the big models** (`bench/melody_lay.py`; accepted on The Pay-Off).
4. **A more natural voice from the big models without the accent of the English sample.** A criterion here: clean words. Checked in the notes: lost and broken words were mostly X-Voice with a badly chosen sample (a clear base: 12 -> 4 broken takes of 20; the sentence itself not at the end of the sample: 5 -> 0 of 12; cellar, finished: X-Voice 3 of 43 lines, Chatterbox 1). The quick voice breaks some too, by itself and by our melody (`notes/fast-mode.md`).
5. **The agent hears**: features of a voice and the kind of melody (`bench/hear.py`, `bench/hear_play.py`, `notes/learning/hearing.md`). The measures have to agree with OUTSIDE samples which somebody else described as having the feature; the agent has to recognise them blind. Stress and the ending of a sentence belong to these features.
6. **The agent puts such features on a sample it has**, without the dearer models (`bench/actor.py`).
7. **Loudness as sliders** (`fit`, both dubbing and voice-over):
   - dubbing: from "as in the original" to "always clearly heard", with steps between, for loudness and for clearness; at the far end the ageing is off
   - voice-over: how loud the narrator is over the original, and how far the original is lowered (today fixed: `DUCK`, `LEAD` in `bench/voiceover.py`)
8. **Length and tempo as the actor's**: mostly a matter of the script: the translator has to choose words with the right number of syllables. To be worked on.

A whole film is possible, above all with the quick voices, but not a goal which has to be reached.

## 0. TOP: the work without an LLM (the owner, 2027-01-01 23:31: "to będzie top prio w naszej apce"; part of the main program, not of the prototype)

A film with Polish subtitles; whisper puts them exactly where they are spoken, audio description is left out; then, by the mode: full dubbing | a voice-over with a voice per character | one narrator in a given voice (the user's sample, or the user's own tool).

- [x] `bench/subtitles.py`: any subtitle file or the track inside the film; laid on the speech without comparing languages; another frame rate, another cut of the film (the model of MagneticPlayer's `docs/subtitle-timing.md`)
- [x] `--no-llm`, `--mode dub|roles|narrator`, `--voice [WHO=]SAMPLE|cmd:|openai:`, `--lang`
- [x] `--mode fast` (`bench/fast.py`, `notes/fast-mode.md`): Piper, no recognition; 28 s for 78 s of film on four slow cores
- [ ] `fast`: the stronger energy is good (the owner, 2027-01-02 00:54; the first was not heard at all). Left: try it on a second, sharper scene.
- [ ] `fast`: melody like a Polish dialogue, hinted by the actor's (the owner, 2027-01-02 00:58, 01:07). Measured first: `notes/learning/melody-level.md`. Good copies of a voice keep the actor's HEIGHT of the line (about half), not the slope or the course; so the height is in, by voice prints, the slope stays Piper's. Left: the owner listens (Pay-Off, cellar); joy and surprise are livelier, anger and fear only higher: no way to tell them apart yet.
- [x] Sounds checked one by one (`bench/sounds.py`): "nieplawda", a lisp; the way of speaking of the cloned voices comes from Piper, not from the old film
- [ ] Roles: fit the timbre of the cloned voices to the film (no noise)? The owner hears both; the one narrator stays clean
- [ ] An open ending: where the actor does not close the line and the same person goes on soon, ours may hang too ("Nieprawda": the owner heard it hang a little and found it right, the actor's "I'm not." hangs as well, 2027-01-02). For the choice of takes and the report, not for bending the sound; both conditions together
- [ ] The narrator moves over 7-18 semitones in a line: calmer
- [x] The owner on the five lines: Piper's way of speaking wins, the voice as alike as before, stress nearly right (2027-01-02 00:33)
- [ ] The owner hears roles and narrator after the change of the way of speaking
- [ ] A whole film with real Polish subtitles: time, wrong lines, memory
- [ ] Real files: MicroDVD, cp1250, subtitles inside the film
- [ ] Audio description said over speech or music which the detector takes for speech stays in (1 of 2 in the cellar scene); narrator mode does not separate the voices, so it is likelier there
- [ ] The voice-over shortens nothing: a line too long for its place is said up to 1.35 times faster, then pushes the next one

- [ ] **A better local Polish voice for the fast mode** (the owner, 2027-01-02 12:59: the melody is right, Piper's voice is the weak part). To compare on The Pay-Off with the same melodies: other Piper voices, the small Polish models of `notes/tts-landscape.md` (Pocket TTS, Supertonic), Piper's sound improved by a cleaner or a band extension. Edge only as the reference.
- [ ] **Fast DUBBING: artificial actors** (the owner, 2027-01-02 12:20). Quick voices (Piper, perhaps Edge) in place of the actors, not over them. They sound unnatural, so they have to be changed until each is another person and less of a robot; trials are quick, a line takes seconds. Needed: the voices taken out of the film (time to be measured), who speaks (voice prints are there, `fast.prints`), a voice for each person (height, size of the throat, roughness, breath), the melodies of `melody_lay.py`, fitting to the sound of the film (`fit_scene.py`). Edge is a service of Microsoft: the text leaves the computer, so never the default.
  - **A voice profile of every actor, measured in the film and put on the quick voice by plain signal processing, no neural network, no Chatterbox** (the owner, 2027-01-02 12:23; a film may have 20 and more actors): height, how melodic the person is at all (some hardly are), breath (some actresses speak on the outgoing breath), hoarseness, size of the throat, brightness, tempo. Each feature: measured, put on, measured again; then the distance of each artificial actor from his original and from the other ones.
  - Breath, hoarseness and the like are NOT to be looked for in the melody or the height (the owner, 2027-01-02 12:46): each needs a measure of its own which does not move with the height. H1-H2 is steady for a person but follows the height in old sound (r .63-.91 in two scenes of three), so not usable as it is.
  - **The voice profile also judges** (the owner, 2027-01-02 12:25): counted by our own program (`bench/actor.py`), it goes into the clip report and into the choice of takes: has the new voice, artificial or cloned, the features of the actor? Only features which part the actors of a film reliably count (first look, 3 scenes: height, size of the throat, hoarseness).
  - (done 2027-01-02) The names: one path with `--mode`, `--engine`, `--preset fastest|fast|balanced|high`. Left: `--mode dub --engine piper`; `fast` with Piper now listens for broken words and says them again (2027-01-02).
- [ ] POSSIBLE EXTENSION, not now (the owner, 2027-01-02 12:16): one LLM request for the whole film. It reads the subtitles and adds to each line what is meant, the stressed word and, if needed, a shorter or longer wording; everything else stays with the program. For the modes without an LLM and for `fast`, always optional. The gain is not measured.

## 1. The finished sound (the owner's last complaints)

- [ ] **Even out the levels of the voices in a conversation more; nothing else is ordered** (the owner, 2027-01-01 23:24). Each line against its own character's usual level, not against the old tape, and none lost in the background. Find out why `fit_scene.py` sets the level too low. NO raised bass: the trial `-rowny-bas` helped (the owner, 20:38), but they doubted it as a general way.
- [ ] The fitting to the old film (ageing) STAYS, it is needed for the clips to sound natural (the owner, 2027-01-01 23:26). They expect the levels above to cure Ben's hoarseness too, because he will stand out of the noise. After the levels are built in: listen to Ben again with the ageing on.
- [ ] Check the words again after the melody correction and after the stage `voice`; where they got worse, take the weaker correction or none ("deskami" -> "dyskami"). (STATUS 2027-01-01 17:35)
- [ ] Strong melody corrections (2 and 3 times): second suspect for the worse voice; limit them if the ear agrees. (STATUS 2027-01-01 20:50)
- [ ] The Pay-Off, second version: extra or lost first sounds ("Bzdura", "Zawsze", "Ona"), voices flat between lines; not heard by a person. (STATUS 2027-01-01 16:15)

## 2. Release

- [ ] Example clip for the README, with the labels listed in `notes/licences.md` and the checks of `notes/demo-films.md`.
- [ ] A whole run on ONE machine from a fresh installation; speaking on a card from a fresh installation. (STATUS 2027-01-01 21:05)
- [ ] A whole scene without a card. (STATUS 2027-01-01 22:00)
- [ ] Listen to a scene made with our own voice module instead of parselmouth. (STATUS 2027-01-01 22:12)
- [ ] Go through "To do when publishing" in `notes/licences.md` and tick what is done.

## 3. Time (the main aim after the release, the owner 2026-12-31 20:35)

- [ ] One take first, more only where it is broken, instead of 2-4 of everything.
- [ ] Judge in order: speech recognition first, the dear measures only on takes with whole words. Judging is now slower than recording.
- [ ] Judge on the faster processor when it is free; steady card power instead of heat pauses (needs root).
(all: STATUS 2026-12-31 20:46, 2027-01-01 19:15)

## 4. Catalogue of voice features (new; the aim is older: `notes/learning/corpus-plan.md`)

One file, one entry per feature, read by the program and shown to the LLM: **detector** and how far to trust it (on what, how many, chance level) | **examples** judged by the owner | **how to make it** (sample, text, melody correction, nothing) | **risk** and when not to use it | **state**: in use / hint / finder only / withdrawn / none.
Rule: a detector which was not checked by ear is shown to the LLM as a hint and decides nothing.

- [ ] Write the format and fill it with what exists:
  - in use: sentence stress (13 of 16 judged clips), range / liveliness, tempo, pauses, broken words, likeness
  - hint: way of speaking (whisper, breath, roughness, effort), ending up / level / down
  - finder only, needs examples per voice: open anger; few trials: held-back speech, "on the out-breath" (hiss)
  - weak tendency: lecturing (more movement between words), anger moves from the first word
  - not found or withdrawn: hidden anger, swallowed sounds, tremble, muffled
  - not good enough: foreign accent | none: dialect, irony, mockery, impatience
- [ ] **Melodies from a corpus.** The 17 shapes of `bench/melodies.py` come from general knowledge, none is marked as heard. Measure them on Dulska and Rozmowy (text, letters and pitch are aligned already), keep, correct or drop each; the owner hears the doubtful ones. Accept by the two conditions of `corpus-plan.md`.
- [ ] Name the melody of a clip (which of the pack is it?), so that the ACTOR's melody is detected and the result checked. Today only the order is known, and the mark says mostly that the correction was applied.
- [ ] Styles, one at a time, from real judged places: shouted, held back, impatience, command, surprise, mockery. (`corpus-plan.md`, "Next")
- [ ] Tremble and breath learned from real places, not from artificial ones. (`corpus-plan.md`)
- [ ] The LLM decides per feature of the actor: **carry over / weaken / say it with words / leave out**, with a reason; `script.json` keeps it, `lektor report` shows it.
- [ ] Give the LLM the owner's judgements as short rules (`verdicts.jsonl`, `heard-dulska.jsonl`); today the prompts do not contain them.
- [ ] Foreign accent detector: more real Poles and foreigners speaking Polish. Low priority: the accent is not part of the goal (the owner, 2026-12-31 20:35). (STATUS 2026-12-30 23:03)
- [ ] **Dialect and origin.** First only detection and a note to the LLM. Default: a rural or regional voice is told by vocabulary and syntax, NOT by swapping a region for a Polish one (Podlasie for the American South): the viewer hears Podlasie, and it easily turns comic. Full dialect only when ordered. Needs a corpus with a usable licence and a trial whether the generators can speak it at all; neither exists.

## 5. Older, open

- [ ] Stress ordered before the take is spoken (`ipa_stress.py`): five pairs promising, the night trial was stopped. (`notes/learning/ear.md`)
- [ ] Propose by itself when two characters sound too alike; the limit is unknown. (STATUS 2026-12-31 13:27)
- [ ] Sounds of the scene (radio, scream, engine) tagged for the LLM. (`docs/design.md`, Context)
- [ ] Unknowns U1, U4, U5: do our marks of defects agree with the owner's ear? (`notes/goals-and-unknowns.md`)
- [ ] Real-time use; the browser extension prototype. (STATUS, plan G and H)

Decide whether still wanted: plan E, F (old benchmarks), J (old prototype), K (final report), both L (voice library; "score" from a corpus, now part 4), M, N, O (largely overtaken by `lektor dub`).
