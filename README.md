# lektor

A command-line tool that turns a film into the same film dubbed in Polish, with the actors' own (cloned) voices.

**Work in progress.** It runs on the author's two machines; installing it anywhere else is not described yet, and example clips are still to come.

```
lektor dub FILM -o OUT.mkv                 the whole way: transcript, script, voices, final sound
lektor match PROJECT full|half|low         how much the voices should resemble the actors, with metrics
lektor report PROJECT                      what was found and what was done about it, line by line
```

`./lektor --help` lists the rest. How it works: [docs/design.md](docs/design.md). What was tried and measured: [notes/](notes/).

## Before you use it

- **Non-commercial only as it stands.** The voice generator, X-Voice, has weights under CC-BY-NC. No model is included here.
- **Cloned voices.** Use films you have the rights to, and label the result as made with AI-generated voices.
