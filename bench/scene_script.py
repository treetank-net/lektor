"""The scene made from the screenwriter's script (script_goals.py), nobody in between: choose the takes, put them into the film, page listen/scenariusz.
Usage (venv/od, from bench/, with SCRIPT, NIGHT, DIRECT set; from_script.sh sets them and runs all steps): scene_script.py trim BENCH | words BENCH N K | judge BENCH N K | choose BENCH | page BENCH
choose: every take in every version (untouched / corrected, first way / second way of the script). total of scene_direct.again, times how well whisper understood the take (against the line's best take), minus .05 for the second way. A version whose complaint is a sure one loses by its marks, not by a rule. learn/script/run/choice.json keeps the reasons."""
import html, json, os, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
import direction, scene_full, scene_direct as X
from scene_full import B, T
from scene_night import GOLD, loudness
from liveliness import live
from script_goals import norm
N = os.environ["NIGHT"]; D = X.D; O = B / f"out/{N}_scene"; W = B / f"out/{N}_out"; L = B / "listen/scenariusz"; soft = X.soft


def files(): return [f for f in sorted(W.glob("*.wav")) if abs(sf.read(f)[0]).max() > .02]


def trim():  # out/NAME_raw -> out/NAME_out: silence off both ends. With spare time the generator ends with a hiss 45 dB down or a lone click after a pause, which looked like a cut end ("Nie.", found 2026-12-30)
    W.mkdir(parents=True, exist_ok=True)
    for f in sorted((B / f"out/{N}_raw").glob("*.wav")):
        if (W / f.name).exists(): continue
        x, r = sf.read(f); h = r // 100; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); v = np.flatnonzero(e > e.max() - 35)
        if abs(x).max() < .02 or not len(v): continue
        g = np.flatnonzero(np.diff(v) > 30)  # the last pause over .3 s
        if len(g) and v[-1] - v[g[-1] + 1] < 20 and v[-1] >= len(e) - 6: v = v[:g[-1] + 1]
        sf.write(W / f.name, x[max(v[0] - 5, 0) * h:(v[-1] + 16) * h], r, subtype="FLOAT")


def words():
    n, k = map(int, sys.argv[3:5]); O.mkdir(parents=True, exist_ok=True); o = O / f"words-{n}.jsonl"; have = {json.loads(q)["f"] for p in O.glob("words-*.jsonl") for q in open(p)}; F = [str(f) for f in files()[n::k] if f.name not in have]
    if F: r = subprocess.run([sys.executable, "night_scene.py", "x", str(B), "words", *F], capture_output=True, text=True); print(r.stderr[-300:]); open(o, "a").write(r.stdout)


def judge():
    n, k = map(int, sys.argv[3:5]); [(O / d).mkdir(parents=True, exist_ok=True) for d in ("tmp", "judged")]
    import night_scene, traceback
    for f in [f for f in files() if len(direction.LLM[int(f.name[:4])]) > 1 and not (O / f"judged/{f.stem}.json").exists()][n::k]:  # one process for all: loading the libraries took longer than the work
        try: night_scene.judge(f)
        except Exception as e: print("judge failed", f.name, repr(e)[:200], traceback.format_exc().splitlines()[-3][:160], flush=True)


def spoken(x, r):  # from the first to the last sound within 30 dB of the top, s
    h = r // 100; e = 10 * np.log10((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); v = np.flatnonzero(e > e.max() - 30); return (v[-1] - v[0] + 1) / 100


def pace(k, x, r):  # our time against the actor's for the same recording -> mark 0..1, ours, his. The generator says a slow line fast and fills the ordered length with silence: 1.4 s for "Ida po ciebie, Barbaro", the actor 2.8 (the owner heard it, 2026-12-30 14:18; no mark had looked at it)
    t = {q[0]: q for q in T}; g = [str(j) for j in direction.GROUPS[k]]; his = t[g[-1]][3] - t[g[0]][2]; ours = spoken(x, r); return (1. if abs(ours - his) < .2 else soft(-abs(float(np.log(ours / his))), -np.log(1.7), -np.log(1.2))), round(ours, 2), round(his, 2)


def alike(k, take, A, Y):  # does the take speak the way the actor does: whisper, effort, breath, roughness, each against the speaker's usual -> 0..1
    P = [p for j in direction.GROUPS[k] for p in A.get(str(j), {}).get("parts", [])]; z = Y.get(take, {}).get("z")
    if not P or not z: return None
    n = np.array([max(p["to"] - p["at"], .1) for p in P]); d = []
    for m in ("voiced", "tilt", "breath", "jitter"):
        a = np.array([np.nan if p["z"].get(m) is None else p["z"][m] for p in P]); ok = ~np.isnan(a)
        if ok.any() and z.get(m) is not None: d.append(min(abs(np.clip(np.average(a[ok], weights=n[ok]), -2.5, 2.5) - np.clip(z[m], -2.5, 2.5)), 3))
    return round(float(1 - np.mean(d) / 3), 2) if d else None


def choose():
    from clip_report import listen
    A, Y = [json.load(open(f)) if f.exists() else {} for f in (B / "learn/actor/style.json", D / "style.json")]
    said = {q["f"][:-4]: q for p in O.glob("words-*.jsonl") for q in map(json.loads, open(p))}; V = {}
    for f in sorted((D / "takes").glob("*.json")):
        t = json.load(open(f)); k = t["key"]; x, r = sf.read(next(q["file"] for q in t["versions"] if q["g"] == 0)); n = r // 50; m = len(x) // n; e = 10 * np.log10((x[-m * n:].reshape(m, n) ** 2).mean(1) + 1e-12); end = soft(e[-2:].max() - e.max(), -10, -35)
        if len(direction.LLM[k]) > 1 and not (O / f"judged/{t['take']}.json").exists(): print("no cuts, take left out:", t["take"]); continue
        tempo = pace(k, x, r)
        for v in t["versions"]: v["tempo"] = tempo; v["cleans"]["end"] = max(v["cleans"]["end"], round(end, 2)); v["clean"] = min(v["cleans"].values()); V.setdefault(k, []).append(X.again(v, (direction.LLM if v["who"] == "llm" else direction.OTHER)[k], direction.FULL[k]) | dict(take=t["take"]))
    json.dump({k: [dict({q: v[q] for q in ("take", "who", "g", "fit", "clean", "change", "marks", "cleans", "melody")}, style=alike(k, v["take"], A, Y), tempo=v["tempo"], said=said.get(v["take"], {}).get("said"), heard=said.get(v["take"], {}).get("heard"), seconds=round(sf.info(v["file"]).duration, 2)) for v in c] for k, c in V.items()}, open(D / "all.json", "w"), ensure_ascii=False)
    C = {}; I = D / "in"; I.mkdir(exist_ok=True); picks = json.load(open(B / "picks.json")) if (B / "picks.json").exists() else {}
    for k, c in V.items():
        best = max(said.get(v["take"], {}).get("said", 0) for v in c)
        for v in c: s = said.get(v["take"], dict(said=0, heard="?")); lv = live(v["file"]); v.update(said=s["said"], heard=s["heard"], live=lv, score=round(v["total"] * (.6 + .4 * (soft(lv, 4, 9) if lv is not None else .6)) * (.2 + .8 * soft(s["said"] - best, -.25, -.03)) * (.4 + .6 * v["tempo"][0]) * (.85 + .15 * (st if (st := alike(k, v["take"], A, Y)) is not None else .6)) - .05 * (v["who"] == "other"), 3), style=st)  # style weighs little: the measures are not proven by ear; liveliness: without it the choice preferred the flat takes (middle 6.1 st against 7.6 of all, natural Polish 10.5)
    if (D / "match-takes.json").exists():  # one voice over all lines, but at the actor's height: against the best take of the same line, because whole lines differ (voice_match.py)
        Q = json.load(open(D / "match-takes.json"))
        for c in V.values():
            top = max([Q[v["take"]]["one"] for v in c if Q.get(v["take"], {}).get("one") is not None], default=None)
            for v in c: q = Q.get(v["take"], {}); v.update(one=q.get("one"), higher=q.get("higher"), score=round(v["score"] * (.7 + .3 * soft(q["one"] - top, -.2, -.03) if top is not None and q.get("one") is not None else 1) * (.75 + .25 * soft(-abs(q["higher"]), -6, -2) if q.get("higher") is not None else 1), 3))
    listen(V, {k: [str(j) for j in direction.GROUPS[k]] for k in V})
    R = {n: q for f in D.glob("clips-*.json") for n, q in json.load(open(f)).items()}; torn = lambda q: any(w.startswith("WORDS:") for w in q.get("heard_wrong") or []) or bool((((R.get(q["take"]) or {}).get("clip") or {}).get("words") or {}).get("broken"))
    for k, c in V.items():
        if (whole := [q for q in c if not torn(q)]) and len(whole) < len(c): (n := str(picks.get(str(k), "")).split(":")[0]) and all(q["take"] != n for q in whole) and print(k, "the pick", picks[str(k)], "has a broken phrase, a whole take goes instead"); c = whole  # whole words come before every other merit, also before the director's pick
        v = max([q for q in c if (p := (str(picks.get(str(k), "")) + "::").split(":"))[0] == q["take"] and p[1] in ("", q["who"]) and p[2] in ("", str(q["g"]))] or c, key=lambda q: q["score"]); own = max((q for q in c if q["g"] == 0), key=lambda q: q["score"]); v |= dict(clip=f"{v['take']}-{'raw' if v['g'] == 0 else v['who'] + '-' + str(v['g'])}", takes=len({q["take"] for q in c}), best_raw=own["score"]); C[k] = v
        f = I / f"{v['clip']}.wav"; f.exists() or __import__("shutil").copy(v["file"], f)
    json.dump(C, open(D / "choice.json", "w"), ensure_ascii=False, indent=1); miss = [k for k in direction.GROUPS if k not in C]; a = [x for v in C.values() for m, x in v["marks"].items() if "akcent" in m]
    print("groups", len(C), "missing", miss, "| second way taken:", [k for k, v in C.items() if v["who"] == "other"], "| untouched:", [k for k, v in C.items() if v["g"] == 0], "| stress complaints", sum(x < .5 for x in a), "of", len(a), "| score: best raw %.2f -> chosen %.2f" % (np.mean([v["best_raw"] for v in C.values()]), np.mean([v["score"] for v in C.values()])))
    for k, v in C.items():
        if v["score"] < .5: print(k, v["clip"], v["score"], {m: x for m, x in v["marks"].items() if x < .5}, {m: x for m, x in v["cleans"].items() if x < .5}, v["said"], v["heard"])


def place():  # the cleaned clips at their moments, for fit_scene.py
    when = X.place("llm", {int(k): v for k, v in json.load(open(D / "choice.json")).items()}); f = B / "voice.json"; V = json.load(open(f)) if f.exists() else {}
    for k, w in when.items(): w["at"] = round(max(w["at"] + float(V.get(k, {}).get("shift", 0)), 0), 3)
    json.dump(when, open(D / "pick-llm/times.json", "w"))


def page():
    C = {int(k): v for k, v in json.load(open(D / "choice.json")).items()}; S = json.load(open(os.environ["SCRIPT"]))["lines"]; L.mkdir(parents=True, exist_ok=True); when = X.place("llm", C); M = D / "mix-llm"; M.mkdir(exist_ok=True); (M / "obraz.mp4").exists() or __import__("shutil").copy(GOLD / "obraz.mp4", M / "obraz.mp4")
    scene_full.OUT, scene_full.ONE = f"{D.relative_to(B)}/mix-llm", f"{D.relative_to(B)}/pick-llm"; scene_full.mix()
    F = dict(nowa=M / "dubbing.mp4", poprzednia=B / "listen/aktor/llm.mp4", oryginal=B / "listen/aktor/oryginal.mp4"); Q = {k: loudness(f) for k, f in F.items()}; goal = min(min(i for i, _ in Q.values()), min(i - p - 1.5 for i, p in Q.values()))
    for k, f in F.items(): subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(f), "-c:v", "copy", "-af", f"volume={goal - Q[k][0]:.2f}dB", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(L / f"{k}.mp4")], check=True)
    from melodies import PACK
    who, li, of = dict(S0="Barbra", S1="Johnny", R="radio"), "", {j: k for k, ks in direction.GROUPS.items() for j in ks}
    for t in T:
        s = when[t[0]]["at"] - 12; stop = s + sf.info(D / f"pick-llm/{int(t[0]):04d}.wav").duration; other = C[of[t[0]]]["who"] == "other"; note = "; ".join(PACK[(q["other"] if other and q.get("other") else q)["melody"]]["pl"] + f", akcent „{(q['other'] if other and q.get('other') else q)['main']}”" for q in S[t[0]]["sentences"])
        li += f'<div class="k"><span data-t="{max(s - .15, 0):.2f}" data-e="{stop + .3:.2f}">{int(s) // 60}:{int(s) % 60:02d} </span><b>{who[t[1]]}:</b> {html.escape(" ".join(q["pl"] for q in S[t[0]]["sentences"]))}<p class="s">{html.escape(note)}</p></div>'
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Scena ze scenariusza</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.45 system-ui;margin:20px auto;max-width:1250px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start}}video{{width:620px;max-width:100%;display:block}}p{{margin:3px 0}}.k{{margin:0 0 14px}}.s{{font-size:14px;opacity:.75}}button{{font:inherit;padding:3px 12px;cursor:pointer;margin:0 6px 6px 0}}button.on,button.on2{{background:#2563eb;color:#fff}}.l{{flex:1;min-width:320px}}</style>
<h1>Scena ze scenariusza</h1><p>Tekst, emocje i melodie wybrał program (LLM), nagrania też. Cyfry przy linijce grają tylko ją.</p><div class="w"><div class="v"><div id="m"></div><video controls preload="auto"></video></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),M=[["nowa","1. Nowy scenariusz"],["poprzednia","2. Poprzednia"],["oryginal","3. Oryginał"]],m=document.getElementById("m");function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.dataset.n==n))}}
M.forEach(([n,t])=>{{const b=document.createElement("button");b.textContent=t;b.dataset.n=n;b.onclick=()=>go(n);m.append(b)}});let end=0;v.ontimeupdate=()=>{{if(end&&v.currentTime>=end){{end=0;v.pause()}}}};document.querySelectorAll("[data-t]").forEach(b=>M.forEach(([n,t],i)=>{{const c=document.createElement("button");c.textContent=i+1;c.title=t;c.onclick=()=>{{const s=()=>{{v.currentTime=+b.dataset.t;end=+b.dataset.e;v.play()}};document.querySelectorAll(".on2").forEach(x=>x.classList.remove("on2"));c.classList.add("on2");v.pause();if(m.querySelector(".on").dataset.n==n)s();else{{go(n);v.onloadedmetadata=s}}}};b.append(c)}}));go("nowa")</script></html>""")


if __name__ == "__main__": globals()[sys.argv[1]]()
