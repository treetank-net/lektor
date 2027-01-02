# Licences: what the program uses and what that leaves open

Checked 2027-01-01. Research by a program, **not legal advice**.
Marks: **[V]** = read at the source linked; **[R]** = my reading; **[?]** = unknown.
`praat-parselmouth` (GPL-3) is gone from the program since 2027-01-01 22:10 (`bench/voice_tools.py`, own code); about 60 old research scripts in `bench/` still import it and should stay out of a public version or be converted.

## In short

- **The owner may choose almost any licence for his own code**: MIT, BSD, Apache-2.0, GPL-3, AGPL-3. Nothing copied from a copyleft project was found.
- Only a licence **incompatible with GPL-3** (non-commercial, "source available", GPL-2-only) needs care: a few scripts load GPL code in their own process (see "The GPL parts").
- **The program as a whole is for non-commercial use**, whatever licence the code gets. Three sets of weights say so: X-Voice, MMS_FA (the aligner) and the audEERING emotion model. README names only X-Voice.
- **The Demucs weights have no clear licence**; their author says so himself. The program cannot run without them today.
- **To settle before publishing: the texts in the repo.** Dialogue of "Night of the Living Dead" with our Polish translation, and four quotes from a 2024 translation under the Free Art License.

## What `lektor` runs

Found by following the calls from `lektor` through every imported script. "Package" = imported, installed by the user; nothing below is in the repo.

### Models

| Component | Code | Weights | How we use it | What it asks of us | Source |
|---|---|---|---|---|---|
| X-Voice (main voice generator) | MIT, stated in README and `pyproject.toml`; **no LICENSE file** [V] | **CC-BY-NC 4.0** [V] | `xvoice_run.py` imports it; weights downloaded by the user | Non-commercial; credit | [README](https://github.com/sunnyxrxrx/X-Voice#license), [card](https://huggingface.co/XRXRX/X-Voice) |
| F5-TTS (X-Voice is built on it) | MIT [V] | not used | through X-Voice | nothing more | [LICENSE](https://github.com/SWivid/F5-TTS/blob/main/LICENSE) |
| Vocos (X-Voice's last stage) | MIT [V] | MIT in the card header [V] | through X-Voice | notice if passed on | [LICENSE](https://github.com/gemelo-ai/vocos/blob/main/LICENSE), [card](https://huggingface.co/charactr/vocos-mel-24khz) |
| encodec 0.1.1 (Vocos imports it at start) | PyPI 0.1.1 says **CC-BY-NC 4.0**; the repo's LICENSE is now MIT [V] | not loaded [R] | through Vocos | do not pass on the 0.1.1 package commercially | [PyPI](https://pypi.org/project/encodec/0.1.1/), [LICENSE](https://github.com/facebookresearch/encodec/blob/main/LICENSE) |
| phonemizer | **GPL-3** file, "v3 or later" on PyPI [V] | - | X-Voice imports it in the same process as `xvoice_run.py` | see "The GPL parts" | [LICENSE](https://github.com/bootphon/phonemizer/blob/master/LICENSE) |
| espeak-ng | **GPL-3 or later** [V] | its data: same repo | library loaded into the same process | see "The GPL parts" | [COPYING](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING), [README](https://github.com/espeak-ng/espeak-ng#license-information) |
| Chatterbox Multilingual and VC (`--voice-sample chatterbox`, `off`) | MIT [V] | MIT, multilingual files in the same HF repo [V] | `cbx_run.py`, `vc_run.py` import it | notice if passed on | [LICENSE](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE), [card](https://huggingface.co/ResembleAI/chatterbox) |
| Perth (Chatterbox's watermark) | MIT [V] | no separate terms seen; in the same MIT repo [R] | through Chatterbox | nothing; see "Generated audio" | [LICENSE](https://github.com/resemble-ai/Perth/blob/master/LICENSE) |
| Sidon v0.1 (cleaning) | MIT [V] | MIT [V]; built on w2v-BERT 2.0, also MIT [V] | weights run by `repair_sidon.py` | notice if passed on | [card](https://huggingface.co/sarulab-speech/sidon-v0.1), [LICENSE](https://github.com/sarulab-speech/Sidon/blob/main/LICENSE), [w2v-BERT](https://huggingface.co/facebook/w2v-bert-2.0) |
| Demucs, model `htdemucs` | MIT [V] | **unclear**. Author: "The license of the weights is not clear ... I sadly cannot help granting a license" [V]. The HF card states none [V] | separate process; version 4.0.1 downloads from Meta's server | treat as non-commercial [R]; never include | [README](https://github.com/adefossez/demucs#license), [card](https://huggingface.co/adefossez/HTDemucs) |
| Whisper `small`, `small.en` (and `medium` in helper code) | MIT [V] | MIT, OpenAI's and Systran's conversions [V] | through faster-whisper | notice if passed on | [Whisper](https://github.com/openai/whisper#license), [small](https://huggingface.co/Systran/faster-whisper-small), [small.en](https://huggingface.co/Systran/faster-whisper-small.en), [medium](https://huggingface.co/Systran/faster-whisper-medium) |
| Silero VAD (inside faster-whisper) | MIT [V] | repo is MIT [V] | through faster-whisper | same | [LICENSE](https://github.com/snakers4/silero-vad/blob/master/LICENSE) |
| **MMS_FA** (aligner: letters to sound) | torchaudio, BSD-2 [V] | **CC-BY-NC 4.0** [V] | `abs_loop._fa`, used by `tail_cut.py`, `waves.py`, `gop.py` and others; torchaudio downloads it | Non-commercial; credit | [torchaudio source](https://github.com/pytorch/audio/blob/main/src/torchaudio/pipelines/_wav2vec2/impl.py), [MMS](https://github.com/facebookresearch/fairseq/tree/main/examples/mms#license) |
| **audEERING emotion model** `wav2vec2-large-robust-12-ft-emotion-msp-dim` (stage `act`) | our own class in `emo_ready.py` | **CC-BY-NC-SA 4.0**, and "for research purpose only" [V] | `actor_read.py hear`, from HF | Non-commercial; credit; changed weights under the same licence | [card](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim), [LICENSE](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim/blob/main/LICENSE) |
| Speaker encoder: **3D-Speaker ERes2Net**, English VoxCeleb (not ECAPA) | Apache-2.0 [V] | Apache-2.0 on ModelScope [V]. We use an ONNX copy from sherpa-onnx; that copy has no separate terms I know of [?] | `spk_sim.py`, `voice_like.py` | notice if passed on | [LICENSE](https://github.com/modelscope/3D-Speaker/blob/main/LICENSE), [ModelScope](https://www.modelscope.cn/models/iic/speech_eres2net_sv_en_voxceleb_16k) |

The "research purpose only" line is stricter than the CC licence beside it. Whether a hobby dubbing tool counts as research is **[?]**. Stage `act` is the only user, so the model could be made optional.

No model for faces, lips or video is used. Film frames go to the language model the user configures (by default the `claude` command); that service's terms bind the user and were not checked.

### Libraries and programs

| Component | Licence | How we use it | Source |
|---|---|---|---|
| faster-whisper, CTranslate2 | MIT [V] | package | [1](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE), [2](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE) |
| PyAV (faster-whisper needs it) | BSD-3 [V]; **its ready-made package contains x264 and x265** (seen in our installation), which are GPL from memory, not checked | package | [LICENSE](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt) |
| sherpa-onnx | Apache-2.0 [V] | package | [LICENSE](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE) |
| torch / torchaudio | BSD-3 style / BSD-2 [V] | package | [1](https://github.com/pytorch/pytorch/blob/main/LICENSE), [2](https://github.com/pytorch/audio/blob/main/LICENSE) |
| transformers | Apache-2.0 [V] | package | [LICENSE](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| numpy, scipy, scikit-learn, omegaconf | BSD-3 [V] | package | [1](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [2](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [3](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING), [4](https://github.com/omry/omegaconf/blob/master/LICENSE) |
| matplotlib, Pillow | own permissive licences [V] | package | [1](https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE), [2](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| librosa; soxr under it | ISC; **LGPL** (2.1 or later in the package) [V] | package, only with Chatterbox on our side | [1](https://github.com/librosa/librosa/blob/main/LICENSE.md), [2](https://github.com/dofuuz/python-soxr/blob/main/LICENSE.txt) |
| soundfile; libsndfile under it | BSD-3; **LGPL-2.1** [V] | package | [1](https://github.com/bastibe/python-soundfile/blob/master/LICENSE), [2](https://github.com/libsndfile/libsndfile/blob/master/COPYING) |
| lameenc (Demucs needs it, for MP3) | **LGPL-3** [V] | never imported by us | [LICENSE](https://github.com/chrisstaite/lameenc/blob/main/LICENSE) |
| ffmpeg | LGPL-2.1+; **GPL-2+ when built with `--enable-gpl`**, as Ubuntu's is [V] | separate program | [LICENSE.md](https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md) |

LGPL packages which the user installs, unchanged, ask nothing of our code [R].

**Chatterbox's own environment** (licence fields of all 111 installed packages read [V]; not every LICENSE file): permissive (MIT, BSD, Apache, ISC, PSF, some MPL-2.0), with two exceptions:
soxr (LGPL) and **pykakasi 2.3.0, GPL-3 or later** ([PyPI](https://pypi.org/project/pykakasi/)). pykakasi is loaded only when Japanese text is converted (read in `tokenizer.py`), so never by us.

**Since 2027-01-02 edge-tts is an option of the program (`--engine edge`, `bench/edge_say.py`), run as its own process, never a default.** Before that: The code is in files the program imports (`word_prosody.py`, `abs_loop.py`), but only inside functions for the old experiments [R].
Versions by their PyPI pages [V]: [6.1.12](https://pypi.org/project/edge-tts/6.1.12/) and [6.1.18](https://pypi.org/project/edge-tts/6.1.18/) are GPL-3, [6.1.19](https://pypi.org/project/edge-tts/6.1.19/) and later (7.0.0, 7.2.0, 7.4.2 looked at) are LGPL-3, with one file under MIT in the newest.
Our main environment holds 6.1.12: take it out or move to 7.x. It also calls a Microsoft online service, whose terms were not checked [?].

## Only in old experiments (`bench/`, `proto/`, `integrations/`)

| Component | Licence | Where |
|---|---|---|
| **Seed-VC** | **GPL-3** [V] ([LICENSE](https://github.com/Plachtaa/seed-vc/blob/main/LICENSE)) | `seed_run.py`. Its header says "separate program", but it **imports and patches** Seed-VC in one process |
| **piper-tts** (new versions) | **GPL-3** [V] ([COPYING](https://github.com/OHF-Voice/piper1-gpl/blob/main/COPYING)); each voice has its own terms, see `tts-landscape.md` | `bench_piper.py`, `proto/lektor.py`, `proto/tts_server.py` import it |
| ECAPA `spkrec-ecapa-voxceleb`, SpeechBrain | Apache-2.0, both [V] ([card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), [LICENSE](https://github.com/speechbrain/speechbrain/blob/develop/LICENSE)) | `measure_pairs.py`, `proto/diarize.py` |
| pyannote segmentation 3.0 as ONNX | MIT [V] ([copy used](https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0), [original, login needed](https://huggingface.co/pyannote/segmentation-3.0)) | `sherpa_diarize.py`, `od_sherpa.py` |
| open-dubbing | Apache-2.0 [V] ([LICENSE](https://github.com/Softcatala/open-dubbing/blob/main/LICENSE)) | `integrations/od_sherpa.py` imports and patches it |
| AP-BWE | MIT code [V] ([LICENSE](https://github.com/yxlu-0102/AP-BWE/blob/main/LICENSE)); weights not checked | `repair_apbwe.py` |
| VoxCPM2; Pocket TTS Polish | Apache-2.0; CC-BY-4.0 [V] ([1](https://huggingface.co/openbmb/VoxCPM2), [2](https://huggingface.co/shefowl/pocket-tts-polish-6l)) | `vox_styles.py`; `bench_pocket.py`, `tts_server.py` |
| wav2vec2 base 960h (torchaudio) | MIT [V] (torchaudio source above) | `word_prosody.py` |
| ProMoNet, Canora, AutoPCP, XLSR-53, HuBERT, DistillMOS, speechmos, Supertonic | not checked here; some are in `tts-landscape.md` and `dub-measure.md` | `promonet_try.py`, `canora_tts.py`, `measure_*.py`, `naturalness.py`, `voice_samples.py` |

## Data in the repo

`git ls-files` and the names of all files ever committed: **no audio, video, pictures, subtitles or model weights**, now or in the history.

| Data | Licence | What the repo holds | Verdict |
|---|---|---|---|
| nEMO | CC-BY-NC-SA 4.0 [V] ([card](https://huggingface.co/datasets/amu-cai/nEMO)) | No audio, and none of its 90 sentences (compared by program; history too). Totals and averages in notes | fine [R]; credit it |
| "Moralność pani Dulskiej", text | public domain: Zapolska died 1921 [V, file header] | quotes in `heard-dulska.jsonl`, `base_voice.py` and a few others | fine |
| the same, recording by Masza Bogucka | Free Art License [V, file tag] | times and the owner's remarks, no sound | fine [R]; credit it |
| "Rozmowy przez telefon", **text**, translated by Elżbieta Frątczak-Nowotny, 2024 | **Free Art License 1.3** [V, file header]; recording CC-BY-SA 4.0 [V, file tag] | **four short quotes (13 sentences) in `BASE` in `base_voice.py`** | **credit beside the quotes, or take them out.** The program does not use this file |
| "Szewcy", recording | CC-BY-SA 4.0 [V, file tag] | two short quotes of Witkacy's text (he died in 1939, from memory), no sound | fine [R] |
| `ear-weights.json` | ours | seven numbers fitted on the recordings above | not a copy of them [R] |
| `melodies.py` | ours | its header says: from general knowledge, not from a corpus | fine |
| CREMA-D | ODbL for the database [V] ([licence](https://github.com/CheyneyComputerScience/CREMA-D/blob/master/LICENSE.txt)) | no files | fine |
| **"Night of the Living Dead" (1968), dialogue** | `demo-films.md`: fails points 2 and 3 of our own test, so it is not safe in Poland | **dialogue of a 4-minute scene with our Polish translation** in `scene_full.py`; single lines in about a dozen other files and notes | **risk [R]**: script and translation would be published where the film may still be protected |

For the last row: the program needs the scene only as a fallback (`T = project.lines(B) or T`). Moving the texts to a file outside the repo would do, but **they stay in the git history**, so publishing with a fresh history is cleaner.

**Copied code:** searched for "adapted", "copied", "ported", "taken from", "based on" and links to repositories in all of `lektor`, `bench/`, `proto/`, `integrations/`. Nothing points to copied copyleft code.
`repair_sidon.py` follows the steps of Sidon's demo (MIT), and the class in `emo_ready.py` has the shape that model needs. A search of words cannot prove that no fragment came from elsewhere [?].

## The GPL parts

`xvoice_run.py` loads X-Voice, which loads `phonemizer`, which loads `libespeak-ng.so`: **one process**. What the Free Software Foundation says ([GPL FAQ](https://www.gnu.org/licenses/gpl-faq.html)) [V]:

- programs using GPL modules "must [be released] in a GPL-compatible way" (`#IfInterpreterIsGPL`);
- modules in "a shared address space" are almost surely one program, while "pipes, sockets and command-line arguments" normally join separate programs (`#MereAggregation`).

This is the FSF's view; the FAQ itself says courts would decide.

**What it means for us [R]:**

1. The user installs and runs them at home: no obligation for him, the GPL allows private use.
2. We publish only our script, no GPL code. By the FSF's view the script's licence must be **GPL-compatible, not the GPL itself**. MIT, BSD and Apache-2.0 are. (X-Voice does the same: MIT code which imports phonemizer.)
3. **Does a separate small program settle it? For the rest of `lektor`, yes:** it is already so. `lektor` starts `xvoice_run.py` as a process, on another machine, and they exchange only files and arguments. The GPL question stops at `xvoice_run.py` and `ipa_stress.py`, which it imports. It does not free those two files themselves; they need a GPL-compatible licence.
4. Keep it that way: never import `x_voice` or `phonemizer` from other scripts, never copy their code.
5. **Do not publish a ready bundle** (container, installer with everything inside). It would pass on GPL code together with non-commercial parts in one process, and those terms clash. Installation instructions avoid this.

The same applies to `seed_run.py` and to the Piper scripts, which are old experiments.

## Which licence can the owner choose

| Choice | Possible? | In plain words |
|---|---|---|
| MIT or BSD | **yes** | Anyone may do anything, keeping the notice. Simplest; fits every part above |
| Apache-2.0 | **yes** | The same, plus a patent clause. Fits GPL-3, not GPL-2-only |
| GPL-3-or-later | **yes** | Whoever passes on a changed version must open it too |
| AGPL-3 | **yes** | As above, also when it is offered as an online service |
| Non-commercial or "source available" (PolyForm, BUSL) | **with an exception** | Give `xvoice_run.py` and `ipa_stress.py` (and `seed_run.py` and the Piper scripts, if kept) MIT or GPL-3. The x264/x265 inside PyAV are a second, weaker question for every script using faster-whisper. Not open source by the usual definition |
| GPL-2-only | no, for the scripts above | clashes with GPL-3 |
| Creative Commons for code | not advised | made for texts and media; suitable for `notes/` |

- **A non-commercial licence on the code is not needed** because of the weights: the two are separate. The weights bind whoever uses them. Under MIT somebody could swap in free models and sell the result; if the owner minds, that is the reason to choose otherwise.
- The owner can change the licence for later versions as long as he is the only author. All commits are under his name [V]; outside contributions would change that.
- How far code written with an AI assistant is protected by copyright is unsettled [?]. It limits what the owner could enforce, not what he may publish.

**If parselmouth stays:** it is GPL-3 and imported by most scripts on the path, so point 2 above would cover nearly the whole program: MIT, Apache-2.0 and GPL-3 still possible, non-commercial not. Old commits with it do no harm under those licences.

## To do when publishing

1. Choose a licence and add `LICENSE`. Without one nobody may legally reuse the code.
2. README: say "non-commercial" for **X-Voice, MMS_FA and the audEERING model** (the last "research only"), and that **Demucs' weights have no clear licence**.
3. README: list every model with its author, licence and link; the user downloads them himself from the original place. Never put weights in the repo or in a release.
4. Decide about the "Night of the Living Dead" texts and the four translated quotes in `BASE` (`base_voice.py`).
5. Credit nEMO and the Wolne Lektury recordings in the notes which use them.
6. Correct the header of `seed_run.py`, or leave the file out.
7. Nothing of others is passed on, so no bundle of notices is required [R]; a short third-party list is good manners.

## Generated audio and an example clip

- **Non-commercial weights.** CC-BY-NC 4.0 defines non-commercial as "not primarily intended for or directed towards commercial advantage or monetary compensation" [V] ([text](https://creativecommons.org/licenses/by-nc/4.0/legalcode.txt)). Whether the licence reaches the *sound* a model makes is not settled [?]. Safe way: treat dubbed films as non-commercial: no sale, no advertising, no company promotion. A free example in a hobby repo fits [R].
- **Voice cloning.** The X-Voice and Sidon cards set no conditions on cloned voices. Chatterbox says only: "Don't use this model to do bad things"; its README asks for a consenting speaker in the part about training on recordings [V]. No card grants rights to anybody's voice: that is a matter of the law on persons, not of these licences.
- **Watermark.** Chatterbox's README says every file it makes carries the Perth mark [V]. Our scripts switch to a dummy when Perth does not load, and later processing may damage the mark, so **do not promise a watermark**. MIT does not require it [R]. In the code we run, X-Voice adds none that I know of [?].
- **Labelling.** EU AI Act, [art. 50(4)](https://artificialintelligenceact.eu/article/50/): who publishes a deep fake must disclose that it is artificial; for artistic work, in a way that does not spoil it. Applies from 2 August 2026 [V, unofficial copy of the text]. Private non-professional use is outside ([art. 3](https://artificialintelligenceact.eu/article/3/)) [V]. Whether a public hobby repo is "non-professional", and whether later changes to the act matter, is [?]. Labelling is cheap: do it always.
- **The example.** "The Pay-Off" (1930): rights to the film, actors, scene, and which copy to take are in `demo-films.md`. Nothing found here speaks against it. Beside the clip: film, year, authors, actors; "Polish voices made by AI from the original recording, not the actors' own"; the models used, with X-Voice's non-commercial licence.
- **Do not put the clip under the code's licence.** State its terms separately.

## Not known

- Terms of the Demucs weights; nobody seems able to give them.
- Whether non-commercial terms bind the generated sound.
- What "research purpose only" means for a hobby tool.
- X-Voice has no LICENSE file, only its authors' statement that the code is MIT.
- The environment on the machine with the card was not looked at; X-Voice's list is from its source and the laptop's installation.
- Licences were read on the current main branches; an installed older version can differ (edge-tts and encodec do).
