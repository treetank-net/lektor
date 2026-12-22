#!/usr/bin/env python3
"""lektor prototype: subtitles + video -> Polish voice-over ("lektor") track.

Stages (see docs/design.md): ingest -> script (LLM or rules) -> say + fit loop -> place -> mix.
Stdlib + ffmpeg only. TTS: Piper through its Python API when importable (run with Piper's venv python), else
a command template. LLM: a command template that reads a prompt on stdin and prints text (e.g. `claude -p`).

Usage:
  python lektor.py run VIDEO --subs SUBS.srt --voice CODEC [--llm "claude -p --model haiku"|none]
                   [--out OUT.mkv | --audio-only OUT.m4a] [--duck -14] [--max-speed 1.15] [--work DIR]
                   [--start S --end S]
Progress: one JSON object per line on stderr.
"""
import argparse
import array
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import wave
from pathlib import Path


def progress(**kw):
    kw["t"] = round(time.time(), 2)
    print(json.dumps(kw, ensure_ascii=False), file=sys.stderr, flush=True)


# ---------------------------------------------------------------- ingest

def parse_ts(s):
    s = s.strip().replace(",", ".")
    parts = s.split(":")
    if len(parts) == 2:
        parts = ["0"] + parts
    h, m, sec = parts
    return int(h) * 3600 + int(m) * 60 + float(sec)


def _cue(body, start, end, split=False):
    """One subtitle text -> [cue] (or [] if empty). SDH (subtitles for the deaf): [sounds], ♪ music ♪ and "NAME:"
    labels go to context, never read aloud."""
    sdh = re.findall(r"\[([^\]]+)\]", body)
    body = re.sub(r"\[[^\]]+\]", "", body)
    if "♪" in body:
        sdh.append("music")
        body = re.sub(r"♪[^♪]*♪?", "", body)
    label = re.match(r"\s*-?\s*([A-Z][A-Za-z .'-]{1,24}):\s+", body)
    if label:
        body = body[label.end():]
    body = re.sub(r"(^|\s)-\s*", r"\1", body).strip()     # speaker dashes
    cue = {"start": round(start, 3), "end": round(end, 3), "text": body}
    if sdh:
        cue["sdh"] = sdh
    if label:
        cue["label"] = label[1].strip().title()
    if split:
        cue["split"] = True   # one of several speakers in one subtitle; times estimated from text length
    return [cue] if body or sdh else []


def parse_subs(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [l for l in block.strip().split("\n") if l.strip()]
        for i, l in enumerate(lines):
            if "-->" in l:
                a, b = l.split("-->")
                text_lines = [re.sub(r"<[^>]+>|\{[^}]+\}", "", x) for x in lines[i + 1:]]
                # "- line" / "- line" in one cue = two speakers: split it, time shared by text length
                parts = [[]]
                for x in text_lines:
                    if re.match(r"\s*-", x) and parts[-1]:
                        parts.append([])
                    parts[-1].append(x)
                t0, t1 = parse_ts(a), parse_ts(b.split()[0])
                if len(parts) > 1:
                    total = sum(len(" ".join(p)) for p in parts) or 1
                    pos = t0
                    for p in parts:
                        span = (t1 - t0) * len(" ".join(p)) / total
                        cues.extend(_cue(" ".join(p), pos, pos + span, split=True))
                        pos += span
                    break
                cues.extend(_cue(" ".join(text_lines), t0, t1))
                break
    cues.sort(key=lambda c: c["start"])
    for i, c in enumerate(cues):
        c["id"] = i
        # a labelled sentence that runs on into the next cue keeps its label ("RADIO: we're coming back" / "on air")
        p = cues[i - 1] if i else None
        if p and p.get("label") and "label" not in c and p["text"] and not re.search(r"[.?!…\"]$", p["text"]) \
                and c["start"] - p["end"] < 1.0:
            c["label"] = p["label"]
    return cues


# ---------------------------------------------------------------- Polish numbers (rule-based fallback)

UNITS = "zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć".split()
TEENS = "dziesięć jedenaście dwanaście trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście " \
        "dziewiętnaście".split()
TENS = ["", ""] + "dwadzieścia trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt siedemdziesiąt " \
                   "osiemdziesiąt dziewięćdziesiąt".split()
HUNDREDS = ["", "sto", "dwieście", "trzysta", "czterysta", "pięćset", "sześćset", "siedemset", "osiemset",
            "dziewięćset"]


def _below_1000(n):
    out = []
    h, r = divmod(n, 100)
    if h:
        out.append(HUNDREDS[h])
    if 10 <= r < 20:
        out.append(TEENS[r - 10])
    else:
        t, u = divmod(r, 10)
        if t:
            out.append(TENS[t])
        if u:
            out.append(UNITS[u])
    return out


def _plural(n, one, few, many):
    if n == 1:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def number_pl(n):
    """Cardinal number in words (nominative), 0..999 999 999."""
    if n == 0:
        return "zero"
    out = []
    for value, forms in ((10 ** 6, ("milion", "miliony", "milionów")), (1000, ("tysiąc", "tysiące", "tysięcy"))):
        q, n = divmod(n, value)
        if q:
            if q > 1:
                out += _below_1000(q)
            out.append(_plural(q, *forms))
    out += _below_1000(n)
    return " ".join(out)


NAME_SAY = []  # (regex, spoken form) from the context pass, e.g. Johnny -> Dżoni


def set_name_say(context):
    """Names the context pass gave a spoken Polish form ("say") are respelled deterministically, so a later LLM
    step (shortening) cannot bring the English spelling back. "Johnny'ego" -> "Dżoniego"."""
    NAME_SAY.clear()
    for c in (context or {}).get("characters", []) + (context or {}).get("names", []):
        name, said = c.get("name", ""), c.get("say", "")
        if not name or not said or name == said:
            continue
        pairs = [(name, said)]
        nw, sw = name.split(), said.split()
        if len(nw) == len(sw) > 1:
            pairs += [(a, b) for a, b in zip(nw, sw) if a != b]
        for a, b in pairs:
            # Polish endings stick to the spoken stem: Johnny'ego -> Dżoniego, Pittsburgha -> Pitsburga
            NAME_SAY.append((re.compile(rf"\b{re.escape(a)}(?:['’](?=\w)|(?=[a-ząćęłńóśźż]{{1,4}}\b)|\b)"), b))


def normalise_rules(text):
    for rx, said in NAME_SAY:
        text = rx.sub(said, text)
    text = re.sub(r"(\d+):(\d\d)", lambda m: f"{number_pl(int(m[1]))} {number_pl(int(m[2]))}"
                  if m[2] != "00" else number_pl(int(m[1])), text)
    text = re.sub(r"\d+", lambda m: number_pl(int(m[0])) if len(m[0]) < 10 else m[0], text)
    text = text.replace("...", "…")
    return text


# ---------------------------------------------------------------- LLM codec (command template)

def llm_call(cmd, prompt, cache_dir):
    key = hashlib.sha256((cmd + "\0" + prompt).encode()).hexdigest()[:20]
    cf = cache_dir / f"llm-{key}.txt"
    if cf.exists():
        return cf.read_text(encoding="utf-8")
    t = time.perf_counter()
    r = subprocess.run(shlex.split(cmd), input=prompt, capture_output=True, text=True, timeout=600,
                       cwd=str(cache_dir))
    if r.returncode != 0:
        raise RuntimeError(f"llm failed: {r.stderr[-500:]}")
    cf.write_text(r.stdout, encoding="utf-8")
    progress(stage="llm", seconds=round(time.perf_counter() - t, 1), chars_in=len(prompt), chars_out=len(r.stdout))
    return r.stdout


def parse_json_reply(s):
    m = re.search(r"\[.*\]", s, re.S)
    if not m:
        raise ValueError("no JSON array in LLM reply")
    return json.loads(m[0])


CONTEXT_PROMPT = """Below are all subtitles of a film (time, text; [..] are sound descriptions for the deaf).
{about}Write what a translator and a voice-over narrator need to know to render every line correctly in Polish:
- "title": the film if you recognise it (else ""), "synopsis": 3-6 sentences of what happens, in Polish;
- "characters": [{{"name", "gender": "m"|"f"|"u", "who": short description, "say": how a Polish narrator
  pronounces the name}}], main and recurring ones, plus voices like a radio announcer;
- "glossary": [{{"term", "pl"}}] for recurring names of places, things and catchphrases;
- "names": [{{"name", "say"}}] every other foreign proper name in the subtitles (places, brands, people who are not
  characters) whose Polish reading differs from its spelling, "say" spelled the way a Polish reader would pronounce
  it, e.g. Pittsburgh -> Pitsburg, Chevrolet -> Szewrolet;
- "register": one sentence on tone and how the characters speak.
Subtitles:
{subs}
Reply with only one JSON object with those keys."""

SCRIPT_PROMPT = """You prepare text for a single Polish voice-over narrator ("lektor") reading over a film, the way
Polish TV does it. The subtitle lines below are in {src}; for each item return what the narrator says, in Polish.
Film context (use it for meaning, names, who speaks and grammatical gender):
{context}
Rules:
- Translate the meaning in context, not word by word; keep the register and the film's pace; natural spoken Polish
  as a TV narrator would say it, never telegraphic. Use the speaker
  and the addressee to choose grammatical gender ("bałaś" vs "bałeś").
- Write every number, date, time and abbreviation out in words as spoken ("3" -> "trzy", "dr" -> "doktor").
- Names: use the "say" spelling from the context when given.
- Aim for at most max_chars characters per item (the narrator must finish before the next line). Shorten only by
  removing what is redundant; every result must be a complete, natural Polish sentence that a viewer who does not
  understand the original fully understands. Never cut a sentence in the middle; meaning beats length.
- Set "drop": true ONLY for sounds without words ("Oh!", "Ah!", "Aaa!", a scream, laughter) and a name shouted
  alone. Any line with real words is read, however short ("What?" -> "Co?", "Yes." -> "Tak.").
- "sounds" and "speaker" fields are context only: never read them out.
Lines just before this batch (context only): {before}
Input JSON (id, t = time, text, max_chars, speaker?, sounds?):
{items}
Reply with only a JSON array of objects {{"id": int, "say": str, "drop": bool}}, one per input item, same ids."""

GENDER_RULE = """
- Also guess the speaker's gender: "gender": "m", "f" or "u" (unknown). Use Polish verb and adjective forms
  ("bałam" -> f, "byłem" -> m), who is addressed by name in neighbouring lines, and context. Say "u" when unsure."""

SHORTEN_PROMPT = """Shorten each Polish voice-over line so a narrator can read it in less time. Keep the essential
meaning; each result must be a complete, natural Polish sentence (never cut mid-sentence, never drop the verb or the
point of the line), numbers in words. Aim for at most max_chars characters; if that is impossible without losing the
meaning, return the shortest version that keeps it.
Input JSON (id, text, max_chars):
{items}
Reply with only a JSON array of objects {{"id": int, "say": str}}."""


def mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def context_stage(all_cues, llm, cache_dir, about=""):
    """One LLM pass over the whole subtitle file: synopsis, characters (gender, pronunciation), glossary."""
    subs = "\n".join(f"{mmss(c['start'])} {c.get('label', '') + ': ' if c.get('label') else ''}{c['text']}"
                     + (f" [{', '.join(c['sdh'])}]" if c.get("sdh") else "") for c in all_cues)
    prompt = CONTEXT_PROMPT.format(subs=subs, about=f"What the user says about it: {about}\n" if about else "")
    try:
        reply = llm_call(llm, prompt, cache_dir)
        ctx = json.loads(re.search(r"\{.*\}", reply, re.S)[0])
    except Exception as e:
        progress(stage="context", warning=str(e)[:200])
        return {}
    progress(stage="context", title=ctx.get("title", ""), characters=len(ctx.get("characters", [])),
             glossary=len(ctx.get("glossary", [])))
    return ctx


def script_stage(units, llm, cps, cache_dir, batch=40, gender=False, context=None, src="English", sounds=()):
    for u in units:
        u["max_chars"] = max(8, int(u["slot"] * cps * 1.05))
    if not llm:
        for u in units:
            u["say"], u["drop"] = normalise_rules(u["text"]), False
        return
    ctx = json.dumps(context or {}, ensure_ascii=False)
    for i in range(0, len(units), batch):
        chunk = units[i:i + batch]
        items = []
        for u in chunk:
            it = {"id": u["id"], "t": mmss(u["start"] + u.get("offset", 0)), "text": u["text"],
                  "max_chars": u["max_chars"]}
            who = u.get("label") or u.get("speaker")
            if who:
                it["speaker"] = who
            near = [t for snd in sounds if u["start"] - 4 <= snd["start"] <= u["end"] + 1 for t in snd["sdh"]]
            if u.get("sdh"):
                near += u["sdh"]
            if near:
                it["sounds"] = sorted(set(near))
            items.append(it)
        items = json.dumps(items, ensure_ascii=False)
        before = json.dumps([u["text"] for u in units[max(0, i - 6):i]], ensure_ascii=False)
        try:
            prompt = SCRIPT_PROMPT.format(items=items, context=ctx, src=src, before=before)
            if gender:
                prompt = prompt.replace("\nInput JSON", GENDER_RULE + "\nInput JSON", 1).replace(
                    '"drop": bool}}', '"drop": bool, "gender": "m"|"f"|"u"}}').replace('"drop": bool}', '"drop": bool, "gender": "m"|"f"|"u"}')
            reply = {r["id"]: r for r in parse_json_reply(llm_call(llm, prompt, cache_dir))}
        except Exception as e:  # fall back to rules for this batch
            progress(stage="script", warning=str(e)[:200])
            reply = {}
        for u in chunk:
            r = reply.get(u["id"])
            u["say"] = normalise_rules(r["say"]) if r else normalise_rules(u["text"])
            u["drop"] = bool(r and r.get("drop"))
            if gender:
                u["gender_llm"] = (r or {}).get("gender", "u")
        progress(stage="script", done=min(i + batch, len(units)), total=len(units))


# ---------------------------------------------------------------- speaker gender from the original audio

def median_f0(video, start, dur):
    """Median pitch (Hz) of the original audio in [start, start+dur], or None. Needs numpy (optional)."""
    try:
        import numpy as np
    except ImportError:
        return None
    sr = 16000
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0, start):.3f}", "-t", f"{dur:.3f}",
                          "-i", video, "-ac", "1", "-ar", str(sr), "-af", "highpass=f=60,lowpass=f=1000",
                          "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(pcm, np.float32)
    n, hop = int(0.04 * sr), int(0.01 * sr)
    if len(x) < 3 * n:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    f0, lo, hi = [], sr // 400, sr // 70
    for fr in frames[rms > rms.max() * 0.15]:
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.6:
            f0.append(sr / k)
    return float(np.median(f0)) if len(f0) >= 8 else None


def gender_stage(units, video, offset):
    """Pitch decides when clear (per-film split, fallback < 150 Hz m / > 175 Hz f); else the LLM's guess; else unknown."""
    stats = {"m": 0, "f": 0, "u": 0, "by_pitch": 0, "by_llm": 0, "disagree": 0}
    for u in units:
        f0 = median_f0(video, u["start"] + offset, u["end"] - u["start"])
        u["f0"] = None if f0 is None else round(f0)
    # per-film split: two clusters of log-pitch; the boundary is halfway between them (±1 semitone = unsure)
    logs = sorted(math.log2(u["f0"]) for u in units if u["f0"])
    lo_hz, hi_hz = 150.0, 175.0
    if len(logs) >= 8:
        c1, c2 = logs[len(logs) // 4], logs[3 * len(logs) // 4]
        for _ in range(20):
            mid = (c1 + c2) / 2
            a, b = [x for x in logs if x < mid], [x for x in logs if x >= mid]
            if not a or not b:
                break
            c1, c2 = sum(a) / len(a), sum(b) / len(b)
        if (c2 - c1) * 12 >= 4:  # at least 4 semitones apart: two voice groups
            mid = (c1 + c2) / 2
            lo_hz, hi_hz = 2 ** (mid - 1 / 12), 2 ** (mid + 1 / 12)
    stats["split_hz"] = [round(lo_hz), round(hi_hz)]
    for u in units:
        f0 = u["f0"]
        by_pitch = None if f0 is None else ("m" if f0 < lo_hz else "f" if f0 > hi_hz else None)
        llm_g = u.get("gender_llm", "u")
        if by_pitch:
            u["gender"] = by_pitch
            stats["by_pitch"] += 1
            stats["disagree"] += llm_g in ("m", "f") and llm_g != by_pitch
        elif llm_g in ("m", "f"):
            u["gender"] = llm_g
            stats["by_llm"] += 1
        else:
            u["gender"] = "u"
        stats[u["gender"]] += 1
    progress(stage="gender", **stats)


# ---------------------------------------------------------------- TTS codec

RATE = 24000  # every engine's output is normalised to mono s16 at this rate, so engines can be swapped freely


class PiperTTS:
    """Built-in shortcut: Piper through its Python API (run lektor with Piper's venv python)."""
    native_speed = True

    def __init__(self, model):
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig
        self.voice, self.cfg_cls = PiperVoice.load(model), SynthesisConfig
        self.name = "piper:" + Path(model).name

    def synth(self, text, speed, out):
        cfg = self.cfg_cls(length_scale=1.0 / speed)
        with wave.open(str(out), "wb") as wf:
            self.voice.synthesize_wav(text, wf, syn_config=cfg)


class OpenAITTS:
    """Any OpenAI-style speech server: POST {base}/audio/speech {model, voice, input, speed, response_format}.
    Spec: openai:http://host:port/v1?model=M&voice=V[&speed=0] (speed=0: the server ignores speed, use atempo)."""

    def __init__(self, spec):
        import urllib.parse
        u = urllib.parse.urlsplit(spec)
        q = dict(urllib.parse.parse_qsl(u.query))
        self.url = urllib.parse.urlunsplit((u.scheme, u.netloc, u.path.rstrip("/") + "/audio/speech", "", ""))
        self.model, self.voice_id = q.get("model", "tts-1"), q.get("voice", "default")
        self.native_speed = q.get("speed", "1") != "0"
        self.key = os.environ.get("LEKTOR_TTS_KEY", "")
        self.name = f"openai:{u.netloc}:{self.model}:{self.voice_id}"

    def synth(self, text, speed, out, ref=None):
        import base64
        import urllib.error
        import urllib.request
        body = {"model": self.model, "voice": self.voice_id, "input": text, "response_format": "wav"}
        if ref:  # extension understood by proto/tts_server.py: clone/style from this clip for this request only
            body["reference_audio"] = base64.b64encode(Path(ref).read_bytes()).decode()
        if self.native_speed:
            body["speed"] = round(speed, 3)
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": "Bearer " + self.key} if self.key else {})})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                Path(out).write_bytes(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{self.name}: HTTP {e.code}: {e.read()[:500]!r}") from None


class WithRef:
    """A codec bound to a reference clip (the actor's own line): style and emotion come from it."""

    def __init__(self, base, ref):
        self.base, self.ref, self.native_speed = base, ref, base.native_speed
        self.name = base.name + ":ref-" + hashlib.sha256(Path(ref).read_bytes()).hexdigest()[:10]

    def synth(self, text, speed, out):
        self.base.synth(text, speed, out, ref=self.ref)


class CmdTTS:
    """Command template with {text_file} {out} {speed}; text also on stdin. Spec: cmd:TEMPLATE[;speed=0]."""

    def __init__(self, spec):
        self.template, _, opt = spec.partition(";speed=")
        self.native_speed = opt != "0"
        self.name = "cmd:" + hashlib.sha256(self.template.encode()).hexdigest()[:8]

    def synth(self, text, speed, out):
        tf = Path(out).with_suffix(".txt")
        tf.write_text(text, encoding="utf-8")
        cmd = self.template.format(text_file=shlex.quote(str(tf)), out=shlex.quote(str(out)), speed=f"{speed:.3f}")
        subprocess.run(cmd, shell=True, input=text, text=True, check=True, capture_output=True, timeout=600)


def make_tts(spec):
    if spec.startswith("openai:"):
        return OpenAITTS(spec[len("openai:"):])
    if spec.startswith("cmd:"):
        return CmdTTS(spec[len("cmd:"):])
    return PiperTTS(spec[len("piper:"):] if spec.startswith("piper:") else spec)


def normalise_wav(src, dst, tempo=1.0):
    """Any WAV -> mono s16 at RATE; optional ffmpeg atempo for engines without their own speed control."""
    af = f"atempo={tempo:.3f}," if abs(tempo - 1) > 0.005 else ""
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-af", af + f"aresample={RATE}",
                    "-ac", "1", "-sample_fmt", "s16", str(dst)], check=True)


def wav_seconds(path):
    with wave.open(str(path)) as wf:
        return wf.getnframes() / wf.getframerate()


def trim_silence(path, thresh=300):
    """Drop leading/trailing near-silence Piper adds (keeps 30 ms)."""
    with wave.open(str(path)) as wf:
        params, data = wf.getparams(), array.array("h", wf.readframes(wf.getnframes()))
    keep = int(params.framerate * 0.03)
    idx = [i for i in range(0, len(data), 64) if abs(data[i]) > thresh]
    if not idx:
        return
    a, b = max(0, idx[0] - keep), min(len(data), idx[-1] + keep)
    with wave.open(str(path), "wb") as wf:
        wf.setparams(params)
        wf.writeframes(data[a:b].tobytes())


def say(tts, text, speed, cache_dir):
    key = hashlib.sha256(f"{tts.name}\0{speed:.3f}\0{text}".encode()).hexdigest()[:20]
    out = cache_dir / f"tts-{key}.wav"
    if not out.exists():
        raw, tmp = out.with_suffix(".raw.wav"), out.with_suffix(".tmp.wav")
        t = time.perf_counter()
        tts.synth(text, speed if tts.native_speed else 1.0, raw)
        SYNTH_TIMES[out.name] = time.perf_counter() - t
        normalise_wav(raw, tmp, 1.0 if tts.native_speed else speed)
        raw.unlink()
        trim_silence(tmp)
        tmp.rename(out)
    return out, wav_seconds(out)


SYNTH_TIMES = {}  # cache file name -> seconds spent synthesising it in this run (for the real-time simulation)


def fit_stage(units, tts_default, llm, args, cache_dir, voices=None):
    """Synthesise each unit and make it fit its slot: TTS speed, then LLM shortening, then hard speed.
    voices: {"m": tts, "f": tts} in voiceover mode; units with unknown gender use tts_default."""
    voices = voices or {}
    tts_of = lambda u: voices.get(u.get("voice_key"), tts_default)
    stats = {"fit": 0, "sped": 0, "shortened": 0, "tight": 0, "dropped": 0}
    pending_short = []
    for n, u in enumerate(units):
        if u["drop"] or not u["say"].strip():
            stats["dropped"] += 1
            continue
        wav, d = say(tts_of(u), u["say"], 1.0, cache_dir)
        u["wav"], u["dur"], u["speed"] = wav, d, 1.0
        if d > u["slot"] * args.max_speed and llm:
            pending_short.append(u)
        if n % 25 == 0:
            progress(stage="say", done=n + 1, total=len(units))
    for rnd in range(2):  # LLM shortening rounds, batched
        if not pending_short:
            break
        items = json.dumps([{"id": u["id"], "text": u["say"],
                             "max_chars": max(6, int(len(u["say"]) * u["slot"] * args.max_speed / u["dur"] * 0.92))}
                            for u in pending_short], ensure_ascii=False)
        try:
            reply = {r["id"]: r["say"] for r in parse_json_reply(llm_call(llm, SHORTEN_PROMPT.format(items=items),
                                                                         cache_dir))}
        except Exception as e:
            progress(stage="shorten", warning=str(e)[:200])
            break
        still = []
        for u in pending_short:
            if u["id"] in reply and reply[u["id"]].strip():
                u.setdefault("say_long", u["say"])
                u["say"] = normalise_rules(reply[u["id"]])
                u["wav"], u["dur"] = say(tts_of(u), u["say"], 1.0, cache_dir)
                u["shortened"] = rnd + 1
                if u["dur"] > u["slot"] * args.max_speed:
                    still.append(u)
        progress(stage="shorten", round=rnd + 1, asked=len(pending_short), still_long=len(still))
        pending_short = still
    for u in units:
        if "wav" not in u:
            continue
        stats["shortened"] += 1 if u.get("shortened") else 0
        if u["dur"] <= u["slot"]:
            stats["fit"] += 1
            continue
        speed = min(args.hard_max_speed, u["dur"] / u["slot"] * 1.02)
        u["wav"], u["dur"] = say(tts_of(u), u["say"], speed, cache_dir)
        u["speed"] = round(speed, 3)
        if speed > args.max_speed or u["dur"] > u["slot"]:
            stats["tight"] += 1
            u["tight"] = True
        else:
            stats["sped"] += 1
    progress(stage="fit", **stats)
    return stats


# ---------------------------------------------------------------- place + mix

def place_stage(units, rate, total_s, out_wav, lead=0.15):
    """Absolute placement: unit starts at cue start + lead; pushed later only if the previous one still speaks."""
    buf = array.array("h", bytes(2 * int(total_s * rate + rate)))
    intervals, prev_end, shifted = [], -1.0, 0
    for u in units:
        if "wav" not in u:
            continue
        start = max(u["start"] + lead, prev_end + 0.1)
        if start > u["start"] + lead + 0.01:
            shifted += 1
        with wave.open(str(u["wav"])) as wf:
            pcm = array.array("h", wf.readframes(wf.getnframes()))
            if wf.getframerate() != rate:
                raise RuntimeError("mixed sample rates")
        i0 = int(start * rate)
        if i0 + len(pcm) > len(buf):
            pcm = pcm[:max(0, len(buf) - i0)]
        buf[i0:i0 + len(pcm)] = pcm
        u["placed"] = round(start, 3)
        prev_end = start + len(pcm) / rate
        intervals.append((start, prev_end))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(buf.tobytes())
    progress(stage="place", units=len(intervals), shifted=shifted)
    return intervals


def duck_expr(intervals, duck_db, ramp=0.3, merge_gap=1.2):
    merged = []
    for a, b in intervals:
        if merged and a - merged[-1][1] < merge_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    depth = 1 - 10 ** (duck_db / 20)
    terms = "+".join(f"clip(min((t-{a:.2f})/{ramp}+1\\,({b:.2f}-t)/{ramp}+1)\\,0\\,1)" for a, b in merged)
    return f"1-{depth:.3f}*({terms or '0'})", len(merged)


def mix_stage(video, voice_wav, intervals, args, offset, duration):
    expr, n = duck_expr([(a, b) for a, b in intervals], args.duck)
    graph_file = Path(args.work) / "mix.filter"
    graph_file.write_text(
        f"[0:a]volume=eval=frame:volume='{expr}'[bg];"
        f"[1:a]aresample=48000,pan=stereo|c0=c0|c1=c0,volume={args.voice_gain}dB[v];"
        f"[bg][v]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]")
    trim = ["-ss", str(offset), "-t", str(duration)] if duration else []
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", *trim, "-i", video, "-i", str(voice_wav),
           "-filter_complex_script", str(graph_file)]
    if args.audio_only:
        cmd += ["-map", "[out]", "-c:a", "aac", "-b:a", "160k", args.audio_only]
    else:
        cmd += ["-map", "0:v", "-map", "0:a", "-map", "[out]", "-c:v", "copy", "-c:a:0", "copy",
                "-c:a:1", "aac", "-b:a:1", "160k", "-metadata:s:a:1", "language=pol",
                "-metadata:s:a:1", "title=Lektor (lektor)", "-disposition:a:0", "0", "-disposition:a:1", "default",
                args.out]
    t = time.perf_counter()
    subprocess.run(cmd, check=True)
    progress(stage="mix", seconds=round(time.perf_counter() - t, 1), duck_regions=n)


# ---------------------------------------------------------------- main

def probe_duration(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def cue_pitch(cues, args):
    """Median F0 of each cue in the vocal stem (autocorrelation, 40 ms frames, 70-400 Hz). Without diarization
    this is the cheap guard against merging two speakers' run-on cues into one unit."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", args.vocals, "-ac", "1", "-ar", "16000", "-f", "f32le",
                          "-"], capture_output=True, check=True).stdout
    x, sr, n = np.frombuffer(raw, np.float32), 16000, 640
    lo, hi = sr // 400, sr // 70
    for c in cues:
        a = int(max(0.0, c["start"] + args.start - args.vocals_offset) * sr)
        b = int(max(0.0, c["end"] + args.start - args.vocals_offset) * sr)
        f0s = []
        for i in range(a, b - n, n // 2):
            fr = x[i:i + n] - x[i:i + n].mean()
            if fr.std() < 0.01:
                continue
            r = np.correlate(fr, fr, "full")[n - 1:]
            k = lo + int(np.argmax(r[lo:hi]))
            if r[k] > 0.5 * r[0]:
                f0s.append(sr / k)
        if len(f0s) >= 5:
            c["f0"] = float(np.median(f0s))


def line_refs(units, args, tts, refdir):
    """Cut each unit's original line from the vocal stem (24 kHz mono) and bind the codec to it. A subtitle that
    held two speakers was split by text length; move that boundary to the quietest 100 ms nearby."""
    import numpy as np
    refdir.mkdir(parents=True, exist_ok=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", args.vocals, "-ac", "1", "-ar", str(RATE), "-f", "f32le",
                          "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    at = lambda t: int(max(0.0, t + args.start - args.vocals_offset) * RATE)
    for a, b in zip(units, units[1:]):
        if a.get("split") and b.get("split") and abs(b["start"] - a["end"]) < 0.05:
            win = int(0.1 * RATE)
            lo, hi = at(a["end"] - 0.6), at(a["end"] + 0.6)
            if hi - lo > win:
                e = np.convolve(x[lo:hi] ** 2, np.ones(win), "valid")
                t = (lo + int(np.argmin(e)) + win // 2) / RATE - args.start + args.vocals_offset
                a["end"], b["start"] = round(t, 3), round(t, 3)
    voices = {}
    for u in units:
        seg = x[at(u["start"]):at(u["end"])]
        if len(seg) < 0.3 * RATE:
            continue
        p = refdir / f"line-{u['id']:04d}.wav"
        y = (seg / max(1e-6, float(np.abs(seg).max())) * 0.9 * 32767).astype("<i2")
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(y.tobytes())
        u["ref"], u["voice_key"] = str(p), f"line:{u['id']}"
        voices[u["voice_key"]] = WithRef(tts, p)
    progress(stage="line_ref", refs=len(voices), units=len(units))
    return voices


CALIBRATION = ["Wróciliśmy do domu dopiero po północy, bo droga była długa.",
               "Nie wiem, czy da radę przyjechać w przyszłym tygodniu.",
               "Słuchajcie uważnie, to jest ważny komunikat dla wszystkich mieszkańców."]


def make_units(cues, max_slot=12.0, gap_reserve=0.1, spk_map=None):
    """One unit per sentence: a cue whose sentence runs on into the next cue (no final punctuation, short gap) is
    merged with it, so the narrator reads one natural sentence instead of two fragments. The slot runs from the
    unit start to the next unit start (capped)."""
    merged = []
    for c in cues:
        p = merged[-1] if merged else None
        if p and not re.search(r"[.?!…\"”]$", p["text"]) and c["start"] - p["end"] < 0.6 \
                and c["end"] - p["start"] < 10 and p.get("label") == c.get("label") and not c.get("split") \
                and (spk_map or {}).get(str(p["id"])) == (spk_map or {}).get(str(c["id"])) \
                and not ("f0" in p and "f0" in c and max(p["f0"], c["f0"]) / min(p["f0"], c["f0"]) > 1.4):
            p.update(text=p["text"] + " " + c["text"], end=c["end"], ids=p["ids"] + [c["id"]],
                     sdh=p.get("sdh", []) + c.get("sdh", []))
            if not p["sdh"]:
                del p["sdh"]
        else:
            merged.append({**c, "ids": [c["id"]]})
    cues = merged
    units = []
    for i, c in enumerate(cues):
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + 3
        slot = max(0.6, min(nxt - c["start"] - gap_reserve, max_slot))
        units.append({**c, "slot": round(slot, 3)})
    return units


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("video")
    r.add_argument("--subs", required=True)
    r.add_argument("--voice", required=True,
                   help="TTS codec: MODEL.onnx | piper:MODEL.onnx | openai:http://host:port/v1?model=M&voice=V "
                        "| cmd:'TEMPLATE with {text_file} {out} {speed}'")
    r.add_argument("--voice-m", action="append", default=[],
                   help="codec for male lines (default: --voice); repeat to give a pool for --speakers")
    r.add_argument("--voice-f", action="append", default=[],
                   help="codec for female lines, enables gender detection; repeat to give a pool. With --speakers and "
                        "no --speaker-voice: each speaker gets a narrator of their gender, different speakers of the "
                        "same gender get different voices (biggest speakers first)")
    r.add_argument("--speakers", help="dub-style: speakers.json from diarize.py (cue id -> speaker)")
    r.add_argument("--speaker-voice", help="codec template with {speaker}, e.g. "
                   "'openai:http://127.0.0.1:8794/v1?model=pocket&voice={speaker}&speed=0'")
    r.add_argument("--vocals", help="vocal stem of the video (Demucs), for --line-ref")
    r.add_argument("--vocals-offset", type=float, default=0.0, help="video time where the vocal stem starts")
    r.add_argument("--line-ref", action="store_true",
                   help="dub: each line is synthesised with the actor's own line (from --vocals) as the reference, "
                        "so emotion and timbre follow the original; needs an openai: codec served by tts_server.py")
    r.add_argument("--src", default="the film's original language (translate into Polish unless already Polish)",
                   help="language of the subtitle file, e.g. English")
    r.add_argument("--context", default="auto", help="auto (LLM pass over the whole file) | none | CONTEXT.json")
    r.add_argument("--about", default="", help="what the user knows about the film (title, year, notes)")
    r.add_argument("--llm", default="none", help='command reading a prompt on stdin, or "none"')
    r.add_argument("--out")
    r.add_argument("--audio-only")
    r.add_argument("--duck", type=float, default=-14.0, help="dB applied to the original under the narrator")
    r.add_argument("--voice-gain", type=float, default=0.0)
    r.add_argument("--max-speed", type=float, default=1.2)
    r.add_argument("--hard-max-speed", type=float, default=1.3)
    r.add_argument("--cps", type=float, default=0, help="voice chars/second at speed 1 (0 = calibrate)")
    r.add_argument("--work", default="lektor-work")
    r.add_argument("--start", type=float, default=0.0, help="only process this part of the video (seconds)")
    r.add_argument("--end", type=float, default=0.0)
    args = ap.parse_args()
    if not (args.out or args.audio_only):
        ap.error("--out or --audio-only")
    work = Path(args.work)
    cache = work / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    llm = None if args.llm == "none" else args.llm
    t0 = time.perf_counter()

    total = probe_duration(args.video)
    end = args.end or total
    cues = [c for c in parse_subs(args.subs) if args.start <= c["start"] < end]
    for c in cues:
        c["start"] -= args.start
        c["end"] -= args.start
    sounds = [c for c in cues if not c["text"]]          # SDH-only cues: context, not speech
    spk_map = json.load(open(args.speakers))["cues"] if args.speakers else {}
    if args.vocals and not spk_map:
        cue_pitch([c for c in cues if c["text"]], args)  # different voice -> do not merge (no diarization given)
    units = make_units([c for c in cues if c["text"]], spk_map=spk_map)
    for u in units:
        u["offset"] = args.start
    progress(stage="ingest", cues=len(units), sound_cues=len(sounds), seconds=round(end - args.start, 1))

    tts = make_tts(args.voice)
    cps = args.cps
    if not cps:  # calibrate the voice's Polish speaking rate (the film's lines may still be in the source language)
        sample = CALIBRATION
        chars = sum(len(s) for s in sample)
        secs = sum(say(tts, s, 1.0, cache)[1] for s in sample)
        cps = chars / secs if secs else 13.0
        progress(stage="calibrate", cps=round(cps, 2))

    for u in units:
        if spk_map.get(str(u["id"])):
            u["speaker"] = spk_map[str(u["id"])]
    context = {}
    if llm and args.context == "auto":
        context = context_stage([c for c in parse_subs(args.subs)], llm, cache, args.about)
    elif args.context not in ("auto", "none"):
        context = json.load(open(args.context))
    (work / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=1), encoding="utf-8")
    set_name_say(context)
    voiceover = bool(args.voice_f)
    cast = voiceover and args.speakers and not args.speaker_voice
    script_stage(units, llm, cps, cache, gender=voiceover, context=context, src=args.src, sounds=sounds)
    voices = None
    if voiceover:
        gender_stage(units, args.video, args.start)
        pools = {"m": args.voice_m or [args.voice], "f": args.voice_f}
        made = {}
        mk = lambda c: made.setdefault(c, make_tts(c) if c != args.voice else tts)
        voices = {"f": mk(pools["f"][0]), "m": mk(pools["m"][0]), "u": tts}
        for u in units:
            u["voice_key"] = u["gender"]
        if cast:  # a narrator per speaker: speaker gender = majority of its lines, voices handed out by speaking time
            secs, votes = {}, {}
            for u in units:
                if u.get("speaker"):
                    secs[u["speaker"]] = secs.get(u["speaker"], 0) + u["end"] - u["start"]
                    votes.setdefault(u["speaker"], []).append(u["gender"])
            used, casting = {"m": 0, "f": 0}, {}
            for spk in sorted(secs, key=secs.get, reverse=True):
                v = votes[spk]
                g = "f" if v.count("f") > v.count("m") else "m" if v.count("m") else "u"
                if g == "u":
                    continue
                codec = pools[g][used[g] % len(pools[g])]
                used[g] += 1
                casting[spk] = {"gender": g, "voice": codec, "seconds": round(secs[spk], 1)}
                voices["cast:" + spk] = mk(codec)
            for u in units:
                if u.get("speaker") in casting:
                    u["voice_key"] = "cast:" + u["speaker"]
            (work / "casting.json").write_text(json.dumps(casting, indent=1), encoding="utf-8")
            progress(stage="cast", speakers=len(casting), voices=len(made))
    elif args.speakers:
        voices = {}
        for u in units:
            u["voice_key"] = u.get("speaker")
            if u["voice_key"] and u["voice_key"] not in voices:
                voices[u["voice_key"]] = make_tts(args.speaker_voice.format(speaker=u["voice_key"]))
        progress(stage="speakers", voices=sorted(voices), unassigned=sum(1 for u in units if not u["voice_key"]))
    if args.line_ref:
        voices = line_refs(units, args, tts, work / "refs")
    stats = fit_stage(units, tts, llm, args, cache, voices)
    voice_wav = work / "voice.wav"
    intervals = place_stage(units, RATE, end - args.start, voice_wav)
    mix_stage(args.video, voice_wav, intervals, args, args.start, (end - args.start) if args.end else 0)

    for u in units:
        if "wav" in u:
            u["synth_s"] = round(SYNTH_TIMES.get(Path(u["wav"]).name, 0.0), 4)
    (work / "script.json").write_text(json.dumps(
        [{k: (str(v) if isinstance(v, Path) else v) for k, v in u.items()} for u in units],
        ensure_ascii=False, indent=1), encoding="utf-8")
    progress(stage="done", seconds=round(time.perf_counter() - t0, 1), cps=round(cps, 2), **stats)


if __name__ == "__main__":
    main()
