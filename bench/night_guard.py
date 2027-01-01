"""Runs ONE command on jmpc unattended and keeps it cool and quiet (the owner, 2026-12-30 01:22: the laptop will be closed, CPU and GPU must not overheat, there must be failsafes). Standard library only, runs ON jmpc.
python3 night_guard.py NAME END(HH:MM) -- COMMAND...     log: out/guard-NAME.log, state: out/guard-NAME.json
Every second: GPU and CPU temperature. Over PAUSE: the job is frozen (SIGSTOP) until both are under GO. Over KILL, or no reading five times in a row: killed for good. Every 60 s: somebody plays a film -> frozen until it ends; disk under 12 GB -> killed. At END: killed.
If this guard dies the job dies with it (PDEATHSIG). A job which fails is started again up to 3 times (the generator skips finished files). The computer is kept from falling asleep only while the job runs."""
import ctypes, datetime, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
B = Path.cwd() if (Path.cwd() / "code/bench").exists() else Path.home() / ".cache/lektor-bench"; NAME, END = sys.argv[1], sys.argv[2]; CMD = sys.argv[sys.argv.index("--") + 1:]
PAUSE, GO, KILL = dict(gpu=82, cpu=int(os.environ.get("CPU_PAUSE", 76))), dict(gpu=77, cpu=int(os.environ.get("CPU_PAUSE", 76)) - 4), dict(gpu=89, cpu=88)  # the owner, 01:32: the CPU must stay quiet, the GPU matters less. The GTX 970 holds itself at 79 and slows down hard at 91
LOG, STATE = B / f"out/guard-{NAME}.log", B / f"out/guard-{NAME}.json"
sys.path.insert(0, str(B / "bench"))


def log(*a):
    with open(LOG, "a") as f: print(datetime.datetime.now().strftime("%d-%H:%M:%S"), *a, file=f)


def temps():
    T = {}  # no card: the processor alone is watched; no known sensor: neither (the computer then looks after itself)
    if shutil.which("nvidia-smi"): T["gpu"] = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.split()[0])
    h = next((p for p in Path("/sys/class/hwmon").glob("hwmon*") if (p / "name").read_text().strip() in ("coretemp", "k10temp", "zenpower")), None)
    if h: T["cpu"] = max(int(t.read_text()) // 1000 for t in h.glob("temp*_input"))
    return T


def busy():
    try: import jmpc_night; return jmpc_night.busy()
    except Exception: return None  # the player's agent is down: nobody plays through it


def child(): ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL); os.setsid()


def finish(p, why): 
    for s in (signal.SIGCONT, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: pass
    log("END", why); STATE.write_text(json.dumps(dict(done=why, at=time.time()))); sys.exit(0)


import fcntl  # one job at a time on the card: two did not fit in its 4 GB (2026-12-30). The next one waits here for its turn, its END stays
turn = open(B / "out/gpu.lock", "w"); STATE.write_text(json.dumps(dict(waiting=True)))
try: fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: log("waits for another job on the card"); fcntl.flock(turn, fcntl.LOCK_EX); log("its turn")
now = datetime.datetime.now(); e = now.replace(hour=int(END[:2]), minute=int(END[3:]), second=0); e += datetime.timedelta(days=e <= now); stop_at = e.timestamp()
for attempt in range(4):
    out = open(B / f"out/guard-{NAME}.out", "a"); p = subprocess.Popen(["nice", "-n", "19", *CMD], cwd=B, stdout=out, stderr=out, preexec_fn=child, env=os.environ | {"OMP_NUM_THREADS": os.environ.get("THREADS", "2"), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}); signal.signal(signal.SIGTERM, lambda *_: finish(p, "stopped by hand")); log("START", attempt, CMD, "until", e); frozen, blind, tick, film, top, cold = False, 0, 0, None, dict(gpu=0, cpu=0), 0
    while p.poll() is None:
        try: T = temps(); blind = 0
        except Exception as x: blind += 1; log("no reading", repr(x)[:100]); T = None
        if blind >= 5: finish(p, "KILLED: temperature cannot be read")
        if tick % 60 == 0:
            film = busy()
            if shutil.disk_usage(B).free < 12e9: finish(p, "KILLED: disk nearly full")
        if time.time() > stop_at: finish(p, "time is up")
        if T:
            top = {k: max(top.get(k, 0), T[k]) for k in T}
            if any(T[k] >= KILL[k] for k in T): finish(p, f"KILLED: too hot {T}")
            if not frozen and (film or any(T[k] >= PAUSE[k] for k in T)): os.killpg(p.pid, signal.SIGSTOP); frozen = True; cold += 1; (cold < 6 or film) and log("frozen", T, film)
            elif frozen and not film and all(T[k] <= GO[k] for k in T): os.killpg(p.pid, signal.SIGCONT); frozen = False
            if tick % 300 == 0: log("temps", T, "highest", top, "pauses", cold); STATE.write_text(json.dumps(dict(running=True, temps=T, highest=top, pauses=cold)))
        tick += 1; time.sleep(1)
    log("EXIT", p.returncode, "highest", top, "pauses", cold)
    if p.returncode == 0: STATE.write_text(json.dumps(dict(done="ok", highest=top, at=time.time()))); sys.exit(0)
    time.sleep(30)
STATE.write_text(json.dumps(dict(done="failed", at=time.time())))
