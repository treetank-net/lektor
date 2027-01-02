# Installing lektor

Linux only. Tested on two machines of the author: a laptop (no card) and a desktop with a GTX 970 (4 GB). **One machine for everything is supported by the program but has not been run to the end yet**.

## What is needed

- an NVIDIA card with 4 GB of memory or more; tried only on a GTX 970. Newer cards get their own build of PyTorch by rule, untried. **Without a card** the processor does the work: see below
- 5 to 13 GB of disk, by the parts you choose, and 16 GB of memory
- `ffmpeg`, `rsync`, `curl`, [uv](https://docs.astral.sh/uv/); for X-Voice also `git` and a C compiler
- (not needed with `--no-llm`, `--mode roles`, `gender` and `narrator`, and `--preset fastest` and `fast`, which read Polish subtitles) an LLM for the translation and the directing: [Claude Code](https://claude.com/claude-code) (`claude` on the path, signed in), or any command given with `--llm CMD` which reads the prompt from its input and writes the answer

## Parts

```
git clone REPOSITORY lektor && cd lektor
./lektor install base chatterbox      # the smallest set; or just start: `dub` offers what it misses
./lektor check
```

| part | about | needed | licence of the model |
|---|---|---|---|
| `base` | 1.3 GB | always | mixed, one non-commercial |
| PyTorch | 3-5 GB | comes with the first part below | BSD |
| `chatterbox` | 3.5 GB | one of these two | MIT |
| `xvoice` | 1.6 GB | one of these two | CC-BY-NC |
| `sidon` | 1 GB | no: `--cleaner off` | MIT |
| `emotion` | 0.7 GB | no, off unless you say `--emotion on` | CC-BY-NC-SA, research |

- **One generator is enough.** Chatterbox alone takes the way of speaking from the film, so a foreign accent is likelier; with X-Voice there too, X-Voice first speaks a few Polish lines of every character for it to follow.
- **Without `sidon`** nothing cleans the film's lines before they become samples, nor the finished recordings. Noise, music and echo can pass into the new voices, more so in an old or noisy film. The program warns about it at the start. The author heard four lines of an old, noisy film this way and found them acceptable.
- **Another cleaner:** `--cleaner "CMD"`. It is called as `CMD IN_DIR OUT_DIR` and must leave `.wav` files of the same names; any rate will do. None but Sidon has been tried.
- **`emotion`** is an extra: a guess of the actor's mood for the LLM, which has his melody, loudness and tempo anyway. On our scenes about half of the lines came out "neutral"; whether it makes a better script was not checked.
- `dub` and `run` look first which parts the remaining stages use and ask before they install; `--yes`, or `"auto_install": true` in the settings, installs without asking. Without a terminal they stop and print the command.
- `--mode narrator --preset fastest` needs `base` and `piper` only, and no card.
- `--engine edge` needs `base` and `edge` (0.05 GB), the internet and no card. It sends the text of the subtitles to Microsoft, so it is used and offered only when you ask for it.
- To do without the cleaner always, put `"cleaner": "off"` into the settings.

Everything goes into `~/.cache/lektor-bench` and nothing else is changed (but for the caches of uv and Hugging Face). No root. The models come from their authors, each under its own licence ([notes/licences.md](../notes/licences.md)).

### PyTorch

The build is chosen by the card: CUDA 12.8 for the RTX 50 series, 12.4 for the others, 11.8 for drivers older than 525. Another one: `"torch": "2.7.1 cu128"` in the settings (version, build).

You have PyTorch already? Put `"python": "/path/to/python"` of its environment (with `torch` and `torchaudio`) into the settings before the first part is installed: that one is used, nothing of it is changed or downloaded again. Tried with 2.6 only.

### Without a card

Everything runs on the processor; nothing has to be set. Use `--engine chatterbox`: on a laptop (i7-1265U, four slow cores, busy with other work) it needed 24 to 80 seconds for a second of sound, so about 3 to 4 hours for a scene of two minutes (estimate), and the cleaner about an hour more. X-Voice needed 14 minutes for one short line: too slow to be of use. The parts were tried one by one this way, a whole film not yet.

## Settings

`~/.config/lektor/config.json`, all optional. The card can sit in another computer, reached by `ssh` without a password; `lektor install` then puts each part on the right one:

```
{"gpu_host": "name-for-ssh", "gpu_dir": ".cache/lektor-bench", "cores": "0-3"}
```

`cores` = the processor cores the program may use on this machine (usually half of them).

## First film

```
./lektor dub film.mp4 -o film.pl.mkv --engine chatterbox
```

Start with a scene of a minute or two: two minutes of film took the author's old machines about two and a half hours. A run which was stopped goes on with `./lektor run PROJECT`.

The jobs on the card are watched: they are frozen over 82 °C (card) or 76 °C (processor) and go on when it cools down. `CPU_PAUSE=85` before the command moves the second limit, for computers which are simply warm; at 88 °C the job is stopped for good.
