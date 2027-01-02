# lektor

A command-line tool that turns a film into the same film dubbed in Polish, with the actors' own (cloned) voices.

**Work in progress, a hobby project.** An example clip is still to come.

```
lektor dub FILM -o OUT.mkv                 the whole way: transcript, script, voices, final sound
lektor dub FILM --subs PL.srt -o OUT.mkv --no-llm                             the same without an LLM, from Polish subtitles
lektor dub FILM --subs PL.srt -o OUT.mkv --mode roles                         voice-over, a voice per character
lektor dub FILM --subs PL.srt -o OUT.mkv --mode gender                        voice-over, one voice for the men, one for the women
lektor dub FILM --subs PL.srt -o OUT.mkv --mode narrator --voice SAMPLE.wav   voice-over, one voice
lektor dub FILM --subs PL.srt -o OUT.mkv --mode narrator --preset fastest     the same by Piper, no card, well under the length of the film
lektor match PROJECT full|half|low         how much the voices should resemble the actors, with metrics
lektor report PROJECT                      what was found and what was done about it, line by line
lektor install PART ...                    base, piper, edge, phonemes, chatterbox, xvoice, sidon, emotion: only what you want
lektor check                               what is installed
```

`./lektor --help` lists the rest.

- **Install:** [docs/install.md](docs/install.md). Linux and an NVIDIA card with 4 GB; without a card it works too, in hours instead of minutes. In parts: one voice generator is enough, the cleaner and the mood model are optional, your own PyTorch can be used.
- **How it works:** [docs/design.md](docs/design.md). In short: separate the voices, write down who says what and how, let an LLM translate and direct, record every line in the actor's voice more than once, listen to the recordings (speech recognition, stress, pace, likeness), take the best, repeat the broken ones, mix.
- **What was tried and measured:** [notes/](notes/).

## Four choices

Each is made by itself.

| option | choices |
|---|---|
| `--mode`: how the voices enter the film | `dub` (usual): instead of the actors; `roles`: read over the quieter film, a voice per character; `gender`: the same, one voice for the men and one for the women; `narrator`: the same, one voice |
| `--engine`: what speaks | `piper`: at once, no card, its own voices; `chatterbox`: clones a voice; `xvoice`: clones a voice, follows the length and the actor closer; `edge`: a service of Microsoft, see below |
| `--voice`: whose voice | a sample, `SAMPLE.wav` or `man=A.wav`, for Edge `edge:NAME`; without it the actor's, or the engine's own. Instead of a sample another program, `'cmd:PROGRAM {text_file} {out}'`, or a server with OpenAI's speech interface, `openai:URL` |
| `--preset`: how much work | `fastest`, `fast`, `balanced` (usual), `high` |

What works today; any other pair stops with a sentence before anything is made:

| | `piper` | `chatterbox` | `xvoice` | `edge` |
|---|---|---|---|---|
| `dub` | not yet | the actors' voices | the actors' voices | not yet |
| `roles`, `gender` | not yet | the actors' voices, a sample, a program | no | not yet |
| `narrator` | Piper's voices | a sample, a program | no | Edge's voices |

A preset only sets other options, and each of them given by hand wins:

| | `--engine` | `--sample-length` | `--takes` | `--rounds` | `--checks` | `--cleaner` | `--emotion` | LLM |
|---|---|---|---|---|---|---|---|---|
| `fastest` | `piper` | `shortest` | 1 | 0 | `none` | `off` | `off` | no |
| `fast` | `piper` | `shortest` | 1 | 1 | `broken` | `off` | `off` | no |
| `balanced` | usual | `medium` | usual | usual | `all` | usual | usual | for `dub` |
| `high` | usual | `long` | usual | usual | `all` | usual | usual | for `dub` |

- Usual engine: X-Voice for `dub` (Chatterbox if only that is installed), Chatterbox for the others. With a sample or a program in `--voice` also `fastest` and `fast` take Chatterbox.
- `--takes` = recordings of every line (usual: 4 by X-Voice, 2 by Chatterbox, 1 for a voice-over). `--rounds` = how many times a broken one is said again (3, for a voice-over 2).
- `--checks broken` looks only for recordings which are empty, cut off, far too long for the text or, with a cloning engine, have wrong words; such a line is said once more and the better one goes. No scores are counted.
- With Piper and Edge `fastest` puts the voice in and that is all. `fast` listens to every finished line; one with lost or wrong words is said again (`--rounds`) and the better one goes. Edge always says a sentence the same way, so there only our melody is taken off. `--takes` and `--checks all` do not work with them. A sentence which Edge does not give, or gives empty, is asked for again.
- **`edge` sends the text of the subtitles to Microsoft.** It needs the internet and no account; the access is unofficial and may stop working. No preset takes it and nothing falls back to it: only `--engine edge` or `--voice edge:NAME` (usual: `pl-PL-MarekNeural`; a woman: `pl-PL-ZofiaNeural`).
- `fastest` and `fast` with a cloning engine have been run with a stand-in voice only; nobody has heard them yet.
- The names from before 2027-01-02, `--mode fast` and `--voice-sample`, still work and say what they are called now. One changed its meaning: `--rounds` was the number of takes.

## Without an LLM

`--no-llm`, the three voice-over modes and the presets `fastest` and `fast` use none (`--llm CMD` brings it back for `dub`). Give Polish subtitles, as a file or inside the film. The program finds where each of them is really spoken, also when they were made for another copy of the film, and leaves out audio description. Nobody then shortens the text or decides how a line is meant: the melody comes from the punctuation only. Piper is a little louder and livelier where the actor is (`--plain`: without that).

## Two cloning engines

| `--engine` | generator | weights | 68 recordings of a two-minute scene, GTX 970 |
|---|---|---|---|
| `chatterbox` | Chatterbox Multilingual | MIT | about 17 min |
| `xvoice` | X-Voice | CC-BY-NC, non-commercial | about 63 min (`--sample-length medium`) |

On that scene both did about equally well by the program's own measures; no wider comparison was made. If X-Voice is installed, `chatterbox` uses it once per character (with `--checks all`), for a few Polish lines which show it how to speak; that is how the scene above was made. Alone it works too, with a foreign accent likelier.

## Before you use it

- **Non-commercial as it stands.** Three of the models it downloads allow only that: X-Voice (the voices), MMS_FA (finds each sound in a recording) and audEERING's emotion model (for research; optional, off by default). The weights of Demucs have no clear licence. No model is included here; all of them: [notes/licences.md](notes/licences.md).
- **Cloned voices.** Use films you have the rights to and voices you may use, and label the result as made with AI-generated voices.
- **It makes mistakes.** Listen to the result; `lektor report` says where to listen first.

## Licence

The code is [MIT](LICENSE). Not covered by it: the models and programs it downloads (each has its own licence, [notes/licences.md](notes/licences.md)); `bench/seed_run.py`, GPL-3.0; the quotes in `bench/base_voice.py` from a 2024 translation by Elżbieta Frątczak-Nowotny, Free Art License 1.3; short quotes from films, in the notes and trials.

`STATUS.md`, `notes/` and most of `bench/` are the diary and the trials of the research, left as they were written. The program is `lektor` and the modules it calls.
