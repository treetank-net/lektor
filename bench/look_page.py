"""A page to look at acting together: people in six emotions, stress on words in the film against ours, the end of the scene.
Usage: look_page.py x BENCH EDITOR_PORT -> listen/emocje/index.html (nEMO clips are copied there, never into the repo)"""
import html, json, pickle, re, sys, urllib.request
from pathlib import Path
import numpy as np
import parselmouth
sys.path.insert(0, str(Path(__file__).parent))
from abs_loop import _fa, words_of
from melody_repr_weight import weight
from pitch_track import track
from scene_full import SR, T, VOC, rd
import pl_align
B = Path(sys.argv[2]).expanduser(); O = B / "listen/emocje"; TMP = O / "tmp"
(TMP / "wav").mkdir(parents=True, exist_ok=True)
F = _fa()


def save(snd, name):
    y = snd.values[0]; y = 0.8 * y / np.abs(y).max()
    parselmouth.Sound(y, snd.sampling_frequency).save(str(O / name), "WAV")


def words(snd, text, name):
    """[word, start, end, emphasis]: emphasis = mean of length per letter, loudness and pitch, each against the other words of the line."""
    snd.save(str(TMP / "wav" / f"{name}.wav"), "WAV")
    m = {"file_id": name, "normalized_text": text, "raw_text": text, "emotion": "", "speaker_id": "", "gender": "", "dur": snd.xmax}
    r = pl_align.align_one(TMP, m, F["model"], F["tok"], F["al"], F["dic"], F["b"].sample_rate)
    t, hz, db = track(snd); w = weight(db, t); ok = (hz > 0) & (w > .4)
    st = 12 * np.log2(np.maximum(hz, 1)); v = []
    for x in r["words"]:
        k = (t >= x["t0"]) & (t <= x["t1"]); q = k & ok
        v.append([np.log((x["t1"] - x["t0"]) / (len(x["w"]) + 1)), db[k].max(initial=-40), np.percentile(st[q], 90) if q.sum() >= 3 else np.nan])
    v = np.array(v); z = (v - np.nanmean(v, 0)) / (np.nanstd(v, 0) + np.array([.15, 1.5, 1.]))
    return [(x["w"], x["t0"], x["t1"], round(float(np.nanmean(q)), 2)) for x, q in zip(r["words"], z)]


def row(W):
    out = []
    for i, (w, a, b, e) in enumerate(W):
        gap = a - W[i - 1][2] if i else 0
        if gap > .08:
            out.append(f'<i title="pauza">{gap:.1f} s</i>'.replace(".", ","))
        out.append(f'<span style="font-size:{17 + 9 * np.clip(e, -.6, 1.3):.0f}px;font-weight:{800 if e == max(x[3] for x in W) else 400}">{html.escape(w)}</span>')
    return " ".join(out)


def svg(t, st, w, lo=-9, hi=15, W=300, H=110, dur=None):
    X = lambda x: x / (dur or t[-1]) * W; Y = lambda y: (hi - np.clip(y, lo, hi)) / (hi - lo) * H
    s = f'<line x1="0" x2="{W}" y1="{Y(0):.0f}" y2="{Y(0):.0f}" class="z"/>'
    for i in range(1, len(t)):
        if np.isfinite(st[i]) and np.isfinite(st[i - 1]):
            q = (w[i] + w[i - 1]) / 2
            s += f'<line x1="{X(t[i-1]):.1f}" y1="{Y(st[i-1]):.1f}" x2="{X(t[i]):.1f}" y2="{Y(st[i]):.1f}" stroke-width="{1+3*q:.1f}" class="{"m" if q > .4 else "q"}"/>'
    return f'<svg viewBox="0 0 {W} {H}">{s}</svg>'


play = lambda f, n: f'<button onclick="p(\'{f}\')">▶ {n}</button>'
# 1. people: the first two sentences of the hash order, one woman and one man, all six emotions
R = pickle.loads((B / "learn/repr.pkl").read_bytes()); I = pickle.loads((B / "learn/instability.pkl").read_bytes())
base = {s: np.median(np.concatenate([12 * np.log2(r["hz"][r["hz"] > 0]) for r in R if r["speaker_id"] == s])) for s in {r["speaker_id"] for r in R}}
PL = {"neutral": "obojętnie", "anger": "złość", "fear": "strach", "happiness": "radość", "sadness": "smutek", "surprised": "zdziwienie"}
import zlib
S = sorted({r["raw_text"] for r in R}, key=lambda s: zlib.crc32(s.encode())); h1 = ""
for s, sp in zip(S[:2], [next(x for x in sorted(base) if base[x] > 12 * np.log2(165)), next(x for x in sorted(base) if base[x] < 12 * np.log2(165))]):
    C = {r["emotion"]: (r, i) for i, r in enumerate(R) if r["raw_text"] == s and r["speaker_id"] == sp}
    D = max(r["t"][-1] for r, _ in C.values()); h1 += f"<h3>„{html.escape(s)}”</h3><div class='g'>"
    for e in PL:
        if e in C:
            r, i = C[e]; f = f"n-{r['file_id']}.wav"
            save(parselmouth.Sound(str(B / f"corpora/nEMO/wav/{r['file_id']}.wav")).convert_to_mono(), f)
            st = np.where(r["hz"] > 0, 12 * np.log2(np.maximum(r["hz"], 1)) - base[sp], np.nan)
            sg = lambda v: "wyraźnie więcej" if v > .7 else "więcej" if v > .25 else "jak zwykle" if v > -.25 else "mniej" if v > -.7 else "wyraźnie mniej"
            h1 += f"<div>{play(f, PL[e])}{svg(r['t'], st, r['w'], dur=D)}<small>wysokość: {sg(I['X'][i, 0])}<br>niestabilność melodii: {sg(I['X'][i, 9])}</small></div>"
    h1 += "</div>"
ix = {(a, b, c): i for i, (a, b, c) in enumerate(zip(I["sen"], I["spk"], I["emo"]))}
bar = lambda e, j: 100 * np.mean([I["X"][i, j] > I["X"][ix[a, b, "neutral"], j] for (a, b, c), i in ix.items() if c == e and (a, b, "neutral") in ix])
h1 += "<h3>Średnio, w 1010 porównaniach</h3><p>Jak często nagranie z emocją ma więcej danej cechy niż obojętne. Około 50% znaczy: bez różnicy.</p><table><tr><th><th>głos wyżej<th>melodia mniej stabilna</tr>"
h1 += "".join(f"<tr><td>{PL[e]}" + "".join(f"<td><b style='opacity:{.45 + min(abs(v - 50), 40) / 73:.2f}'>{v:.0f}%</b>" for v in (bar(e, 0), bar(e, 9))) + "</tr>" for e in ("fear", "anger", "happiness", "surprised", "sadness")) + "</table>"
print("comparisons", sum(c != "neutral" and (a, b, "neutral") in ix for a, b, c in ix))
# 2. stress on words, 14 lines; 3. end of the scene
get = lambda u: json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[3]}/{u}"))
POOLED = {6: "Well if it really bugged you Johnny you wouldn't do it", 7: "You think I wanna blow Sunday on a scene like this", 27: "Oh look I already lost an hour's sleep in the time change"}
h2, tab = "", []
for x in get("lines"):
    i = x["id"]; L = get(f"line/{i}?take=0"); en = next(t for t in T if t[0] == str(i))
    a = parselmouth.Sound(str(B / f"listen/rezyser/{i:04d}-0-oryginal.wav")).convert_to_mono(); g = B / f"learn/owner/curves-20261223/{i:04d}-good.wav"
    o = parselmouth.Sound(str(g)).convert_to_mono()
    try:
        Wa, Wo = words(a, " ".join(re.sub(r"[^a-z' ]", " ", (en[4] or POOLED[i]).lower()).split()), f"a{i}"), words(o, " ".join(words_of(L["text"])), f"o{i}")
    except Exception as ex:
        print(i, "skipped:", repr(ex)[:150]); continue
    save(a, f"a{i}.wav"); save(o, f"o{i}.wav"); tab.append((i, Wa, Wo))
    h2 += f"<div class='l'><b>{i}</b><div>{play(f'a{i}.wav', 'aktor')} {row(Wa)}</div><div>{play(f'o{i}.wav', 'my')} {row(Wo)}</div></div>"
h3 = ""
for n in ("55", "56", "58", "59", "60"):
    t_ = next(t for t in T if t[0] == n); a = parselmouth.Sound(rd(VOC, t_[2], t_[3]), SR); f = B / f"learn/one/pick/{int(n):04d}.wav"
    if not f.exists(): print(n, "no clip"); continue
    o = parselmouth.Sound(str(f)).convert_to_mono(); save(a, f"e{n}.wav"); save(o, f"k{n}.wav"); c = ""
    ma, mo = (259, 258) if t_[1] == "S0" else (143, 113)  # each character's median, bench/line_height.py
    for snd, med, nm, fn in ((a, ma, "aktor", f"e{n}.wav"), (o, mo, "my", f"k{n}.wav")):
        t, hz, db = track(snd); c += f"<div>{play(fn, nm)}{svg(t, np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1) / med), np.nan), weight(db, t))}</div>"
    h3 += f"<div class='l'><b>{n}</b> „{html.escape(t_[5])}”<div class='g two'>{c}</div></div>"
(O / "index.html").write_text(f"""<!DOCTYPE html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><link rel="icon" href="data:,"><title>Co słychać w emocjach</title><style>
:root{{color-scheme:light dark;--me:light-dark(#c2410c,#fb923c);--q:light-dark(#9db8e8,#4a6494);--l:light-dark(#ddd,#444)}}body{{max-width:1050px;margin:auto;padding:20px;font:16px/1.5 system-ui}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:16px}}.two{{grid-template-columns:repeat(2,minmax(0,1fr))}}svg{{width:100%;display:block;margin:6px 0;border:1px solid var(--l);border-radius:6px}}.m{{stroke:var(--me);stroke-linecap:round}}.q{{stroke:var(--q)}}.z{{stroke:light-dark(#888,#999);stroke-dasharray:4 4}}
button{{font:inherit;padding:4px 10px;border:1px solid var(--l);border-radius:6px;background:none;color:inherit;cursor:pointer}}.l{{border-top:1px solid var(--l);padding:12px 0}}.l>div{{margin:6px 0}}i{{opacity:.6;font-size:13px;border:1px dashed;border-radius:4px;padding:0 5px}}small{{opacity:.75}}td,th{{padding:4px 22px 4px 0;text-align:left}}</style>
<h1>Co słychać w emocjach</h1><p>Nic tu nie trzeba oceniać. Przerywana linia to zwykła wysokość głosu tej osoby: krzywa nad nią znaczy, że mówi wyżej niż zwykle.</p>
<h2>1. To samo zdanie w sześciu emocjach</h2>{h1}
<h2>2. Akcenty i pauzy w filmie i u nas</h2><p>Im większy wyraz, tym mocniej wybija się w zdaniu: jest głośniejszy, wyższy albo wolniejszy. Najmocniejszy jest pogrubiony, a w ramkach są pauzy. „My” to twoje wersje z edytora.</p>{h2}
<h2>3. Koniec sceny</h2><p>Aktorzy mówią tu znacznie wyżej niż zwykle, a my nie. Każda postać ma tu własną linię.</p>{h3}
<script>let a;function p(f){{if(a)a.pause();a=new Audio(f);a.play()}}</script></html>""")
for i, Wa, Wo in tab:
    f = lambda W: " ".join((f"[{a - W[k-1][2]:.2f}s] " if k and a - W[k-1][2] > .08 else "") + f"{w}{e:+.1f}" for k, (w, a, b, e) in enumerate(W))
    print(i, "|", f(Wa), "\n    ", f(Wo))
