# lektor

A command-line tool that turns a film into the same film dubbed in Polish, with the actors' own (cloned) voices.

**Work in progress, a hobby project.** An example clip is still to come.

```
lektor dub FILM -o OUT.mkv                 the whole way: transcript, script, voices, final sound
lektor match PROJECT full|half|low         how much the voices should resemble the actors, with metrics
lektor report PROJECT                      what was found and what was done about it, line by line
lektor install PART ...                    base, chatterbox, xvoice, sidon, emotion: only what you want
lektor check                               what is installed
```

`./lektor --help` lists the rest.

- **Install:** [docs/install.md](docs/install.md). Linux and an NVIDIA card with 4 GB; without a card it works too, in hours instead of minutes. In parts: one voice generator is enough, the cleaner and the mood model are optional, your own PyTorch can be used.
- **How it works:** [docs/design.md](docs/design.md). In short: separate the voices, write down who says what and how, let an LLM translate and direct, record every line in the actor's voice more than once, listen to the recordings (speech recognition, stress, pace, likeness), take the best, repeat the broken ones, mix.
- **What was tried and measured:** [notes/](notes/).

## Two voice generators

| `--voice-sample` | generator | weights | 68 recordings of a two-minute scene, GTX 970 |
|---|---|---|---|
| `chatterbox` | Chatterbox Multilingual | MIT | about 17 min |
| `balanced` (usual), `fastest`, `fast`, `high` | X-Voice | CC-BY-NC, non-commercial | about 63 min (`balanced`) |

On that scene both did about equally well by the program's own measures; no wider comparison was made. If X-Voice is installed, `chatterbox` uses it once per character, for a few Polish lines which show it how to speak; that is how the scene above was made. Alone it works too, with a foreign accent likelier.

## Before you use it

- **Non-commercial as it stands.** Three of the models it downloads allow only that: X-Voice (the voices), MMS_FA (finds each sound in a recording) and audEERING's emotion model (for research; optional, off by default). The weights of Demucs have no clear licence. No model is included here; all of them: [notes/licences.md](notes/licences.md).
- **Cloned voices.** Use films you have the rights to and voices you may use, and label the result as made with AI-generated voices.
- **It makes mistakes.** Listen to the result; `lektor report` says where to listen first.

## Licence

The code is [MIT](LICENSE). Not covered by it: the models and programs it downloads (each has its own licence, [notes/licences.md](notes/licences.md)); `bench/seed_run.py`, GPL-3.0; the quotes in `bench/base_voice.py` from a 2024 translation by Elżbieta Frątczak-Nowotny, Free Art License 1.3; short quotes from films, in the notes and trials.

`STATUS.md`, `notes/` and most of `bench/` are the diary and the trials of the research, left as they were written. The program is `lektor` and the modules it calls.
