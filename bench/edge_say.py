"""Sentences spoken by Edge, several at a time. It is a service of Microsoft: the TEXT LEAVES THE COMPUTER, so it is used only when asked for (voice "edge:NAME"). Runs in venv/edge, as a program of its own.
Usage: edge_say.py VOICE FOLDER < JSON {file name: text}; files which exist are kept"""
import asyncio, json, sys
from pathlib import Path
import edge_tts
voice, O = sys.argv[1], Path(sys.argv[2]); T = json.load(sys.stdin); O.mkdir(parents=True, exist_ok=True); gate = asyncio.Semaphore(6)


async def one(name, text):
    f = O / name
    if f.exists(): return
    for again in range(3):
        try:
            async with gate: await edge_tts.Communicate(text, voice).save(str(f) + ".part")
            Path(str(f) + ".part").rename(f); return
        except Exception as e: why = e; await asyncio.sleep(1 + again)
    sys.exit(f"Edge did not answer for {text[:40]!r}: {why!r}")


async def main(): await asyncio.gather(*[one(n, t) for n, t in T.items()])
asyncio.run(main())
