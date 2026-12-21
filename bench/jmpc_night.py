"""Night benchmark runner for jmpc (runs ON jmpc, started by a transient systemd timer inside 01:00-07:00).

Rules (STATUS.md): only if nothing is playing (mpv player, Chromecast started by anyone), pause the running Encode
task first and ALWAYS resume it, log both. Stops starting new jobs at 06:30. Never prints the API token.

Usage: python3 jmpc_night.py --resume-pending   (safety net)
       python3 jmpc_night.py JOBS.json      (list of {"name", "cmd", "timeout_s"}; cmd runs in ~/.cache/lektor-bench)
Writes ~/.cache/lektor-bench/out/night-<date>.log (one JSON object per line).
"""
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path.home() / ".cache/lektor-bench"
LOG = BASE / "out" / f"night-{datetime.date.today().isoformat()}.log"
API = "http://127.0.0.1:8765"
PENDING = BASE / "out" / "night-paused.json"   # tasks we paused and have not resumed yet
TOKEN = (Path.home() / ".config/magneticplayer/cli-token").read_text().strip()


def log(**kw):
    kw["at"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")


def api(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json",
                                          "Accept-Language": "pl"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read()[:300].decode("utf-8", "replace")}


def busy():
    p = api("/api/player/status") or {}
    if p.get("running") and not p.get("paused"):
        return "player playing"
    c = api("/api/cast/status") or {}
    if c.get("active") and c.get("state") in ("PLAYING", "BUFFERING"):
        return "cast playing"
    return None


DEADLINE = None  # --now MINUTES: owner-approved short run outside the night window, hard stop after MINUTES


def too_late():
    if DEADLINE:
        return time.time() > DEADLINE
    now = datetime.datetime.now()
    return not (1 <= now.hour < 6 or (now.hour == 6 and now.minute < 30))


def main():
    jobs = json.load(open(sys.argv[1]))
    if too_late():
        log(event="skip", why="outside 01:00-06:30")
        return
    why = busy()
    if why:
        log(event="skip", why=why)
        return
    tasks = api("/api/tasks?brief=1") or []
    running = [t for t in tasks if isinstance(t, dict) and t.get("state") == "running"
               and t.get("kind") in ("encode", "shrink")]
    paused_ids = []
    for t in running:
        r = api(f"/api/tasks/{t['id']}/pause", {})
        paused_ids.append(t["id"])
        PENDING.write_text(json.dumps(paused_ids))
        log(event="pause", task=t["id"], kind=t.get("kind"), state_after=(r or {}).get("state"))
    try:
        time.sleep(20)  # let a suspended encode release the CPU/GPU
        for job in jobs:
            if too_late():
                log(event="stop", why="06:30 reached")
                break
            why = busy()
            if why:
                log(event="stop", why=why)
                break
            log(event="start", job=job["name"])
            t = time.time()
            with open(BASE / "out" / f"{job['name']}.log", "w") as out:
                try:
                    rc = subprocess.run(job["cmd"], shell=True, cwd=BASE, stdout=out, stderr=subprocess.STDOUT,
                                        timeout=min(job.get("timeout_s", 1800),
                                                    max(60, (DEADLINE or 1e18) - time.time()))).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            log(event="end", job=job["name"], rc=rc, seconds=round(time.time() - t))
    finally:
        resume_pending()


def resume_pending():
    """Resume every task we paused (also run by a separate 06:45 timer as a safety net)."""
    ids = json.loads(PENDING.read_text()) if PENDING.exists() else []
    for tid in ids:
        r = api(f"/api/tasks/{tid}/resume", {})
        log(event="resume", task=tid, state_after=(r or {}).get("state"))
    if ids:
        PENDING.rename(PENDING.with_suffix(".done"))


if __name__ == "__main__":
    if "--now" in sys.argv:
        DEADLINE = time.time() + 60 * float(sys.argv[sys.argv.index("--now") + 1])
    resume_pending() if sys.argv[1] == "--resume-pending" else main()
