# Installing lektor

Linux only. Tested on two machines of the author: a laptop (no card) and a desktop with a GTX 970 (4 GB). **One machine for everything is supported by the program but has not been run to the end yet**.

## What is needed

- an NVIDIA card with 4 GB of memory or more (CUDA 12.4 builds of torch are used)
- about 20 GB of disk, 16 GB of memory
- `ffmpeg`, `rsync`, `git`, `curl`, a C compiler, [uv](https://docs.astral.sh/uv/)
- an LLM for the translation and the directing: [Claude Code](https://claude.com/claude-code) (`claude` on the path, signed in), or any command given with `--llm CMD` which reads the prompt from its input and writes the answer

## One machine

```
git clone REPOSITORY lektor && cd lektor
install/install.sh
./lektor check
```

The script puts everything into `~/.cache/lektor-bench` and changes nothing else. It needs no root. The models are downloaded from their authors, each under its own licence ([notes/licences.md](../notes/licences.md)); some of them are **non-commercial**.

## Two machines

The card can sit in another computer, reached by `ssh` without a password:

```
install/install.sh laptop        # here
install/install.sh card          # there
```

and here, in `~/.config/lektor/config.json`:

```
{"gpu_host": "name-for-ssh", "gpu_dir": ".cache/lektor-bench", "cores": "0-3"}
```

`cores` = the processor cores the program may use on this machine (usually half of them).

## First film

```
./lektor dub film.mp4 -o film.pl.mkv --voice-sample chatterbox
```

Start with a scene of a minute or two: two minutes of film took the author's old machines about two and a half hours. A run which was stopped goes on with `./lektor run PROJECT`.

The jobs on the card are watched: they are frozen over 82 °C (card) or 76 °C (processor) and go on when it cools down. `CPU_PAUSE=85` before the command moves the second limit, for computers which are simply warm; at 88 °C the job is stopped for good.
