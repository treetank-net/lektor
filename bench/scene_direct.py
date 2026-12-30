"""Choice after the correction, cleaning and the page with four versions of the scene. Usage (venv/od, from bench/): scene_direct.py choose BENCH | page BENCH one -> listen/przed-po (the same takes untouched and after the correction, and the hand-made version)
choose: marks of direct.py; the stress is judged against the natural fall of a sentence (a later word may lie up to 4 st lower and still carry the stress), else "lata" at the end could never win. Writes learn/direct/choice.json, the corrected raw clips to learn/direct/in, and what was found about U1-U3."""
import html, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
import direction, scene_full
from scene_full import B, T
from scene_night import GOLD, loudness
D, L = B / os.environ.get("DIRECT", "learn/direct"), B / os.environ.get("PAGE", "listen/przed-po"); soft = lambda v, bad, good: float(np.clip((v - bad) / (good - bad), 0, 1))
FRESH = (3, 24, 27, 33, 50, 52, 54, 56)  # lines whose goals changed after reading the actors
KIND = dict(say="zdanie", wh="pytanie, koniec w dół", ask="pytanie, koniec w górę", order="rozkaz", call="wołanie")


def again(v, goals, text):  # the mark of the stress counted anew from the stored melody; total as in direct.py
    marks = {k: x for k, x in v["marks"].items() if "akcent" not in k}; top = [None] * len(v["melody"])
    for j, (m, d, q) in enumerate(zip(v["melody"], goals, direction.split(text))):
        from auto_stress import nucleus, pl_syllables, words_of
        W = words_of(q); H = [None if "?" in z else float(z.split(">")[1]) for z in re.findall(r"\(([^)]*)\)", m)]; own = []; hit = None
        for i, w in enumerate(W):
            n = 0
            for y in pl_syllables(w):
                u = [a for a, c in enumerate(y) if c in "aąeęioóuy"]
                if u:
                    if w == d["main"] and n + u[-1] == nucleus(w)[0] and hit is None: hit = len(own)
                    own.append(i)
                n += len(y)
        if len(own) == len(H) and hit is not None: top[j] = H[hit]
        if len(own) == len(H) and hit is not None and H[hit] is None and len(H) > 1 and d["kind"] != "ask": marks[f"{j + 1}. akcent na „{d['main']}”"] = .3
        if len(own) != len(H) or hit is None or H[hit] is None or len(H) < 2 or d["kind"] == "ask": continue
        o = [H[i] - 4 * max(hit - i, 0) / len(H) for i in range(len(H)) if H[i] is not None and own[i] != own[hit]]; marks[f"{j + 1}. akcent na „{d['main']}”"] = round(soft(H[hit] - max(o, default=-5), -4, 0), 2)
    if any(d.get("melody") for d in goals): marks["zamówiona melodia"] = {0: .3, .6: .7}.get(v["g"], 1.)  # the shape is carried out by the correction, so an untouched take has not done what was ordered
    w = list(marks.values()) or [.5]; fit = .6 * min(w) + .4 * sum(w) / len(w); return dict(v, top=top, marks=marks, fit=round(fit, 3), total=round(fit * (.1 + .9 * v["clean"]) - .15 * v["change"] / 7, 3))


def choose():
    text = {int(i["out"][:4]): i["text"] for i in json.load(open(B / "out/night_in/manifest.json"))["items"]} | {6: T[[t[0] for t in T].index("6")][5]}; V, raw = {}, []
    for f in sorted((D / "takes").glob("*.json")):
        t = json.load(open(f)); k = t["key"]
        for v in t["versions"]:
            v = again(v, direction.LLM[k] if v["who"] == "llm" else direction.plain(text[k]), text[k]) | dict(take=t["take"], raw=t["raw"]); V.setdefault((v["who"], k), []).append(v)
            if v["who"] == "llm" and v["g"] == 0: raw.append((k, v["clean"], v["fit"]))
    ends = {}  # how loud the voice still is in the last 40 ms, dB under its loudest moment: a cut end graded, a slight one must not block the correction (owner, 2026-12-30)
    for v in {q["take"]: q for c in V.values() for q in c}.values():
        x, sr = sf.read(next(q["file"] for c in V.values() for q in c if q["take"] == v["take"] and q["g"] == 0)); n = sr // 50; m = len(x) // n; e = 10 * np.log10((x[-m * n:].reshape(m, n) ** 2).mean(1) + 1e-12); ends[v["take"]] = soft(e[-2:].max() - e.max(), -10, -35)
    for c in V.values():
        for v in c: v["cleans"]["end"] = max(v["cleans"]["end"], round(ends[v["take"]], 2)); v["clean"] = min(v["cleans"].values()); v["total"] = round(v["fit"] * (.1 + .9 * v["clean"]) - .15 * v["change"] / 7, 3)
    if os.environ.get("LISTEN"):  # as scene_script.choose since 2026-12-30: livelier takes first, and the best four of a line measured as they sound
        from clip_report import listen; from liveliness import live; at, rows = {}, [(t[0], len(direction.split(t[5]))) for t in T]; row = {int(t[0]): j for j, t in enumerate(T)}
        for k in text:
            n, j, at[k] = len(direction.split(text[k])), row[k], []
            while n > 0: at[k].append(rows[j][0]); n -= rows[j][1]; j += 1
        W = {k: c for (w, k), c in V.items() if w == "llm"}
        for c in W.values():
            for v in c: v["live"] = lv = live(v["file"]); v["score"] = v["total"] * (.6 + .4 * (soft(lv, 4, 9) if lv is not None else .6))
        listen(W, at)
        for c in W.values():
            for v in c: v["total"] = v["score"]
    C = {w: {k: max(v, key=lambda q: q["total"]) for (w_, k), v in V.items() if w_ == w} for w in ("llm", "plain")}; I = D / "in"; I.mkdir(exist_ok=True); names = {}
    for w, c in C.items():
        for k, v in c.items(): own = next(q for q in V[w, k] if q["take"] == v["take"] and q["g"] == 0); v["rise"] = [None if a is None or b is None else round(a - b) for a, b in zip(v["top"], own["top"])]; n = f"{v['take']}-raw" if v["g"] == 0 else f"{v['take']}-{w}-{v['g']}"; v["clip"] = n; names[n] = v["file"]
    for n, f in names.items(): (I / f"{n}.wav").exists() or shutil.copy(f, I / f"{n}.wav")
    C["raw"] = {k: dict(next(q for q in V["llm", k] if q["take"] == v["take"] and q["g"] == 0), rise=[0] * len(v["top"]), clip=f"{v['take']}-raw") for k, v in C["llm"].items()}
    for v in C["raw"].values(): names[v["clip"]] = v["file"]; (I / f"{v['clip']}.wav").exists() or shutil.copy(v["file"], I / f"{v['clip']}.wav")
    bad = lambda c: sum(x < .5 for v in c.values() for m, x in v["marks"].items() if "akcent" in m); print("complaints about the stress, same takes: raw", bad(C["raw"]), "-> corrected", bad(C["llm"]), "of", sum("akcent" in m for v in C["llm"].values() for m in v["marks"]), "| versions", {g: sum(v["g"] == g for v in C["llm"].values()) for g in (0, .6, 1, 2, 3)}, "| all complaints", *(sum(x < .5 for v in C[w].values() for x in v["marks"].values()) for w in ("raw", "llm")))
    json.dump(C, open(D / "choice.json", "w"), ensure_ascii=False, indent=1); a = np.array(raw); rk = lambda x: np.argsort(np.argsort(x)); print("takes", len(raw), "| clean against fit, raw takes, rank correlation %.2f" % np.corrcoef(rk(a[:, 1]), rk(a[:, 2]))[0, 1])
    both = [k for k in set(a[:, 0]) if (a[:, 0] == k).sum() > 1]; print("lines where the best fitting raw take is not the cleanest:", sum(a[a[:, 0] == k][a[a[:, 0] == k][:, 2].argmax(), 1] < a[a[:, 0] == k][:, 1].max() - .05 for k in both), "of", len(both)); night = {int(k): v[1] for k, v in json.load(open(B / "out/night_scene/result.json")).items()}
    for w in ("llm", "plain"):
        c = C[w]; g0 = [max([q for q in V[w, k] if q["g"] == 0], key=lambda q: q["total"]) for k in c]; print(w, "lines", len(c), "| fit: best raw %.2f -> chosen %.2f" % (np.mean([q["fit"] for q in g0]), np.mean([v["fit"] for v in c.values()])), "| left untouched", sum(v["g"] == 0 for v in c.values()), "| other take than at night", sum(night.get(k) != v["take"] for k, v in c.items()), "| clean mark below .5:", [k for k, v in c.items() if v["clean"] < .5], "| fit below .5:", [k for k, v in c.items() if v["fit"] < .5])
    print("clips to clean", len(names))


def told(P, S, r, room):  # sentences of one line -> joined with the loudness and the pauses of the script; room = seconds the line may last
    """A pause is changed only where a real silence stands (60 ms, 30 dB under the line's top): otherwise the words run together and a cut would be heard. Pauses are shortened together if the line would run into the next one."""
    h = r // 100; top = max(np.sqrt(np.mean(p ** 2)) for p in P if len(p)); lv = lambda y: 10 * np.log10((y[:len(y) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); q = lambda v: (np.flatnonzero(v > 20 * np.log10(top) - 30)); X, gaps = [], []
    for i, p in enumerate(P):
        on = q(lv(p)); a, b = (max(on[0] - 1, 0) * h, min((on[-1] + 3) * h, len(p))) if len(on) else (0, len(p)); X.append((p, a, b))
    base = np.mean([float(s.get("loud") or 0) for s in S]); out = []; have = [(len(X[i][0]) - X[i][2] + X[i + 1][1]) / r for i in range(len(X) - 1)]; want = [h_ if h_ < .06 else float(np.clip(s.get("pause") if s.get("pause") is not None else h_, .06, 1.5)) for h_, s in zip(have, S)]
    talk = sum(b - a for _, a, b in X) / r; over = talk + sum(want) - room; free = sum(max(w - .08, 0) for w in want)
    if over > 0 and free > 0: want = [w - max(w - .08, 0) * min(over / free, 1) for w in want]
    for i, (p, a, b) in enumerate(X):
        a_, b_ = (a if i and have[i - 1] >= .06 else 0), (b if i < len(have) and have[i] >= .06 else len(p)); y = p[a_:b_] * 10 ** (np.clip(float(S[i].get("loud") or 0) - base, -4, 4) / 20); out.append(y)
        if i < len(have) and have[i] >= .06: f = min(h, len(y)); y[-f:] *= np.linspace(1, 0, f); out.append(np.zeros(int(want[i] * r)))
    return np.concatenate(out), [(round(a, 2), round(b, 2)) for a, b in zip(have, want)]


def place(w, c):
    say = json.load(open(os.environ["SCRIPT"]))["lines"] if os.environ.get("SCRIPT") else {}; done = {}; f = B / "voice.json"; V = json.load(open(f)) if f.exists() else {}  # per line: clean false = without Sidon, pauses false = as recorded
    P = D / f"pick-{w}"; P.mkdir(exist_ok=True); gold = json.load(open(B / "learn/hand/acc/times.json")) if (B / "learn/hand/acc/times.json").exists() else {t[0]: dict(loud=[t[2], t[3]]) for t in T}; when, end, row = {}, 0., {int(t[0]): j for j, t in enumerate(T)}
    for k in sorted(c):
        v = c[k]; raw = any(V.get(j, {}).get('clean') is False for j in getattr(direction, "GROUPS", {}).get(k, [str(k)])); f = D / f"voiced/{v['clip']}.wav"; x, r = sf.read(f if f.exists() and not raw else D / f"{'in' if raw else 'clean'}/{v['clip']}.wav"); e = np.convolve(x ** 2, np.ones(r // 50), "same"); at = [0]
        if v["cuts"]:  # the pause found on the raw take (night_scene.judge), carried over to the corrected clip
            raw0 = next(q for q in json.load(open(D / f"takes/{v['take']}.json"))["versions"] if q["g"] == 0)["cuts"]; seen = json.load(open(B / f"out/{os.environ.get("NIGHT", "night")}_scene/judged/{v['take']}.json"))["cuts"][1:-1]
            for m, m0, p in zip(v["cuts"], raw0, seen, strict=True): a = int(max(m + p - m0 - .04, 0) * r); z = e[a:int((m + p - m0 + .04) * r)]; at.append(a + int(z.argmin()))
        at.append(len(x)); q = 0; j = row[k]
        while q < len(at) - 1:
            t = T[j]; n = len(direction.split(t[5])); y = x[at[q]:at[q + n]].copy(); S = say.get(t[0], {}).get("sentences", [])
            if n > 1 and len(S) == n and V.get(t[0], {}).get("pauses") is not False: y, done[t[0]] = told([x[at[q + i]:at[q + i + 1]] for i in range(n)], S, r, max((T[j + 1][2] if j + 1 < len(T) else t[3] + 1) - max(t[2], end + .08) - .08, .5))
            h = r // 100; l = 10 * np.log10((y[:len(y) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12); s = np.where(l > l.max() - 40)[0]; y = y[max(s[0] - 2, 0) * h:(s[-1] + 5) * h].copy(); y[:h // 2] *= np.linspace(0, 1, h // 2); y[-3 * h:] *= np.linspace(1, 0, 3 * h) if len(y) >= 3 * h else 1
            s = max(t[2], end + .08); end = s + len(y) / r; s - t[2] > .3 and print(w, t[0], "late by %.1f s" % (s - t[2])); sf.write(P / f"{int(t[0]):04d}.wav", .9 * y / abs(y).max(), r); when[t[0]] = dict(at=round(s, 3), loud=gold[t[0]]["loud"]); q += n; j += 1
    json.dump({k: [[float(q) for q in p] for p in v] for k, v in done.items()}, open(P / "pauses.json", "w")); done and print("pauses inside lines (was, set):", done)
    assert len(when) == len(T), [t[0] for t in T if t[0] not in when]; json.dump(when, open(P / "times.json", "w")); return when


def page():
    C = {w: {int(k): v for k, v in c.items()} for w, c in json.load(open(D / "choice.json")).items()}; L.mkdir(parents=True, exist_ok=True); F = {}
    for w in ("llm",):
        when = place(w, C[w]); M = D / f"mix-{w}"; M.mkdir(exist_ok=True); (M / "obraz.mp4").exists() or shutil.copy(GOLD / "obraz.mp4", M / "obraz.mp4"); scene_full.OUT, scene_full.ONE = f"{D.relative_to(B)}/mix-{w}", f"{D.relative_to(B)}/pick-{w}"; scene_full.mix(); F[w] = M / "dubbing.mp4"
    orig = D / "oryginal.mp4"; orig.exists() or subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(GOLD / "obraz.mp4"), "-ss", "12", "-to", "268", "-i", str(B / "clips/notld-dvd/scene-2m-8m.mp4"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(orig)], check=True); F |= dict(tekst=B / "listen/przed-po/llm.mp4", oryginal=orig); before = json.load(open(B / "learn/direct/choice.json"))["llm"]; same = lambda k: before[str(k)]["clip"] == C["llm"][k]["clip"] and k not in FRESH; Q = {k: loudness(f) for k, f in F.items()}; goal = min(min(i for i, _ in Q.values()), min(i - p - 1.5 for i, p in Q.values())); P = [subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-i", str(f), "-c:v", "copy", "-af", f"volume={goal - Q[k][0]:.2f}dB", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(L / f"{k}.mp4")]) for k, f in F.items()]; assert all(p.wait() == 0 for p in P)
    who, li, row = dict(S0="Barbra", S1="Johnny", R="radio"), "", {int(t[0]): j for j, t in enumerate(T)}; when = json.load(open(D / "pick-llm/times.json")); night = {int(k): v[1] for k, v in json.load(open(B / "out/night_scene/result.json")).items()}

    def note(w, k, j):  # what was done to the sentence, in plain words
        v = C[w][k]; d = v["goals"][j]; bad = [n.split(". ", 1)[1] for n, x in v["marks"].items() if n.startswith(f"{j + 1}.") and x < .5]; up = v["rise"][j]; done = {0: "<u>bez edycji</u>", .6: "melodia zmieniona łagodnie", 1: "melodia zmieniona mocno", 2: "melodia zmieniona bardzo mocno", 3: "melodia zmieniona najmocniej"}[v["g"]] + (f" (to słowo {abs(up)} półt. {'wyżej' if up > 0 else 'niżej'})" if v["g"] and up else "") + (", inne nagranie niż w nocy" if night.get(k) != v["take"] else ", to samo nagranie co w nocy"); o = f"{KIND[d['kind']]}, akcent „{d['main']}”; {done}"; return o + (f"; <b class='b'>program uważa, że to się NIE udało: {html.escape(', '.join(bad))}</b>" if bad else "")
    text = {int(i["out"][:4]): i["text"] for i in json.load(open(B / "out/night_in/manifest.json"))["items"]} | {6: T[row[6]][5]}
    for k in C["llm"]: C["llm"][k]["goals"] = direction.LLM[k]
    for k in sorted(C["llm"]):
        q, j = 0, row[k]; N = len(direction.LLM[k]); flaw = [n for n, x in dict(ucięte=C["llm"][k]["cleans"]["end"], skok=C["llm"][k]["cleans"]["jump"], rozciągnięte=C["llm"][k]["cleans"]["long"], zjazd=C["llm"][k]["cleans"]["climb"]).items() if x < .5]
        while q < N:
            t = T[j]; s = when[t[0]]["at"] - 12; n = len(direction.split(t[5])); stop = s + 12 + sf.info(D / f"pick-llm/{int(t[0]):04d}.wav").duration - 12; g = direction.LLM[k][q:q + n]; name = dict(ucięte="ucięty koniec", skok="skok tonu", rozciągnięte="rozciągnięta głoska", zjazd="ton jedzie w górę w głosce"); li += f'<div class="k{" z" if same(k) else ""}"><span data-t="{max(s - .15, 0):.2f}" data-e="{stop + .3:.2f}">{int(s) // 60}:{int(s) % 60:02d} </span><b>{who[t[1]]}:</b> {html.escape(t[5])}' + (f" <i>wada nagrania: {', '.join(name[f] for f in flaw)}</i>" if flaw else "") + "".join(f"<p>🎬 {html.escape(d['how'])}{(' <i>Nie umiemy jeszcze: ' + html.escape(d['no']) + '.</i>') if d['no'] else ''}</p><p class='s'>{note('llm', k, q + i)}</p>" for i, d in enumerate(g)) + "</div>"; q += n; j += 1
    (L / "index.html").write_text(f"""<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Aktor jako reżyser</title><style>:root{{color-scheme:light dark}}body{{font:17px/1.45 system-ui;margin:20px auto;max-width:1250px;padding:0 16px}}.w{{display:flex;gap:24px;flex-wrap:wrap}}.v{{position:sticky;top:12px;align-self:flex-start}}video{{width:620px;max-width:100%;display:block}}p{{margin:3px 0}}.k{{margin:0 0 16px}}.z{{opacity:.45}}.s{{font-size:14px;opacity:.75}}.b{{color:#c2410c}}button{{font:inherit;padding:3px 12px;cursor:pointer;margin:0 6px 6px 0}}button.on,button.on2{{background:#2563eb;color:#fff}}.l{{flex:1;min-width:320px}}i{{opacity:.75}}</style>
<h1>Aktor jako reżyser</h1><p>Cyfry przy linijce grają tylko ją. W wyszarzonych linijkach 1 i 2 brzmią tak samo.</p><div class="w"><div class="v"><div id="m"></div><video controls preload="auto"></video></div><div class="l">{li}</div></div>
<script>const v=document.querySelector("video"),M=[["tekst","1. Cele z samego tekstu"],["llm","2. Cele od aktorów"],["oryginal","3. Oryginał"]],m=document.getElementById("m");function go(n){{const t=v.currentTime,p=!v.paused;v.src=n+".mp4";v.onloadedmetadata=()=>{{v.currentTime=t;if(p)v.play()}};[...m.children].forEach(b=>b.classList.toggle("on",b.dataset.n==n))}}
M.forEach(([n,t])=>{{const b=document.createElement("button");b.textContent=t;b.dataset.n=n;b.onclick=()=>go(n);m.append(b)}});let end=0;v.ontimeupdate=()=>{{if(end&&v.currentTime>=end){{end=0;v.pause()}}}};document.querySelectorAll("[data-t]").forEach(b=>M.forEach(([n,t],i)=>{{const c=document.createElement("button");c.textContent=i+1;c.title=t;c.onclick=()=>{{const s=()=>{{v.currentTime=+b.dataset.t;end=+b.dataset.e;v.play()}};document.querySelectorAll(".on2").forEach(x=>x.classList.remove("on2"));c.classList.add("on2");v.pause();if(m.querySelector(".on").dataset.n==n)s();else{{go(n);v.onloadedmetadata=s}}}};b.append(c)}}));go("llm")</script></html>""")


if __name__ == "__main__": globals()[sys.argv[1]]()
