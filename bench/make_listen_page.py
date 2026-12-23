"""Build a local listening page from benchmark outputs: same corpus lines across voices, plus lektor mixes.

Usage: python make_listen_page.py BENCH_DIR   (writes BENCH_DIR/listen/index.html; audio linked by relative path)
Voices = every out/<run>/ that has NNN.wav files; WER from out/<run>/asr.json when present (lower is better).
"""
import html
import json
import re
import sys
from pathlib import Path

base = Path(sys.argv[1])
listen = base / "listen"
corpus = [l.strip() for l in open(Path(__file__).with_name("corpus-pl.txt"), encoding="utf-8") if l.strip()]
PICK = [4, 9, 14, 21, 22, 26]  # plain, time "7:45", foreign name, long, very long, tongue twister

runs = sorted(d for d in (base / "out").iterdir() if d.is_dir() and (d / "000.wav").exists())
rows = []
for d in runs:
    s = json.load(open(d / "result.json")).get("summary", {}) if (d / "result.json").exists() else {}
    a = json.load(open(d / "asr.json"))["summary"] if (d / "asr.json").exists() else {}
    rows.append((d, s, a))

CSS = ("<style>body{font:15px/1.45 system-ui;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}"
       "h1{margin:0 0 .2em}h2{margin:1.6em 0 .4em;padding-top:.4em;border-top:2px solid #333}"
       "h3{margin:1.2em 0 .3em}.lead{color:#444;margin:.2em 0 .8em}"
       ".toc{background:#f4f4f6;border-radius:6px;padding:6px 12px;margin:0 0 1em}.toc a{margin-right:1.2em}"
       "td,th{padding:4px 8px;border-bottom:1px solid #ddd;vertical-align:top}audio{width:220px;height:32px}"
       ".lines{margin:0 -200px}.line{border-top:1px solid #ccc;padding:10px 0}.pl{font-size:17px;font-weight:600}"
       ".en{color:#555;font-style:italic;margin:2px 0}.plan{margin:4px 0 8px}.chip{display:inline-block;background:#eef;"
       "border-radius:10px;padding:1px 8px;margin:2px 4px 2px 0;font-size:13px}"
       ".grid{display:grid;grid-template-columns:repeat(var(--n,6),minmax(150px,1fr));gap:6px 10px}.cell audio{width:100%}"
       ".ch{font-size:12px;color:#444;min-height:2.6em}.end{font-size:12px;padding:0 4px;border-radius:4px}.end.ok{background:#d7f5d7}"
       ".end.bad{background:#f8d4d4}.legend{margin:.3em 0;padding-left:1.2em}.legend li{margin:1px 0}"
       "small{color:#666}.mix{padding:8px 0;border-bottom:1px solid #ddd}audio.wide{width:100%;height:36px;margin-top:4px}"
       "details{margin:.4em 0}details>summary{cursor:pointer}details.arch{margin:.5em 0}details.arch>summary{"
       "font-weight:600;background:#f4f4f6;border-radius:6px;padding:5px 10px}details.arch>summary small{font-weight:400}"
       "details.arch[open]>summary{margin-bottom:.5em}"
       "</style>")
SECTIONS = []  # (page, anchor, title, sub, body); page = "index" or "arch"
h = []


def begin(page, anchor, title, sub="", order=50):
    """Start a page section; the code below appends its HTML to the global h. Sections are laid out by order
    (stable), so the code order need not match the page order."""
    global h
    h = []
    SECTIONS.append((order, page, anchor, title, sub, h))


# newest first; optional listen/mix/notes.json: {"FILE": {"desc": "...", "old": true}} (old = earlier pipeline)
mixes = sorted((listen / "mix").glob("*.m4a"), key=lambda m: m.stat().st_mtime, reverse=True) \
    if (listen / "mix").exists() else []
notes = json.load(open(listen / "mix" / "notes.json")) if (listen / "mix" / "notes.json").exists() else {}
if mixes:
    import time as _t
    begin("index", "sciezki", "Pełne ścieżki na filmie", order=20)
    h.append("<p class=lead><small>Całe sceny z lektorem lub dubbingiem, od najnowszej. Widoczne są trzy "
             "najnowsze, reszta jest zwinięta.</small></p>")
    cur = [m for m in mixes if not notes.get(m.name, {}).get("old")]
    old = [m for m in mixes if notes.get(m.name, {}).get("old")]

    def card(m, first=False):
        n = notes.get(m.name, {})
        when = _t.strftime("%d.%m %H:%M", _t.localtime(m.stat().st_mtime))
        badge = " <b style='background:#2a7;color:#fff;padding:1px 6px;border-radius:4px'>najnowsze</b>" if first else ""
        return (f"<div class=mix><div><b>{html.escape(m.stem)}</b>{badge} <small>{when}</small></div>"
                f"<div><small>{html.escape(n.get('desc', ''))}</small></div>"
                f"<audio class=wide controls preload=none src='mix/{m.name}'></audio></div>")
    SHOW = 3
    h += [card(m, i == 0) for i, m in enumerate(cur[:SHOW])]
    if cur[SHOW:]:
        h.append(f"<details><summary>Starsze ścieżki ({len(cur[SHOW:])})</summary>")
        h += [card(m) for m in cur[SHOW:]]
        h.append("</details>")
    if old:
        h.append(f"<details><summary>Pierwsze próby, wcześniejszy pipeline ({len(old)})</summary>")
        h += [card(m) for m in old]
        h.append("</details>")

ak = listen / "akcent"
if (ak / "rows.json").exists():
    begin("arch", "akcent", "Akcent w dubbingu", "22.12", order=60)
    h.append("<p><small>Chatterbox z angielską kwestią aktora jako "
             "wzorcem mówi po polsku z obcym akcentem. <b>a</b>: jak w dubbingu (cfg_weight 0,5); <b>b</b>: cfg_weight 0 "
             "(rada producenta, gdy wzorzec jest w innym języku); <b>c</b>: polski Edge TTS, potem Chatterbox VC podmienia "
             "tylko barwę na aktora (wymowa polska, intonacja z Edge). <b>z puli</b>: wzorzec ~10 s (ta kwestia + sąsiednie "
             "kwestie tej samej osoby) zamiast samej kwestii.</small></p>"
             "<table><tr><th>kwestia</th><th>oryginał</th><th>Edge</th><th>a: cfg 0,5</th><th>b: cfg 0</th><th>c: Edge→barwa aktora</th><th>a z puli</th><th>c z puli</th></tr>")
    for r in json.load(open(ak / "rows.json")):
        i = r["id"]
        cells = "".join(f"<td><audio style='width:170px' controls preload=none src='akcent/{i:04d}-{n}.wav'></audio></td>"
                        for n in ("0-oryginal", "edge", "a-cfg05", "b-cfg0", "c-vc", "a-pool", "c-pool"))
        h.append(f"<tr><td>{html.escape(r['say'])}</td>{cells}</tr>")
    h.append("</table>")

if (ak / "0003-c-st.wav").exists():
    begin("arch", "barwa", "Barwa aktora na polskim głosie: porównanie źródeł", "22.12", order=61)
    h.append("<p><small>Polski TTS mówi kwestię, "
             "Chatterbox VC podmienia barwę na aktora (wzorzec ~10 s tej samej osoby). Supertonic: głos 7 (m) / 0 (k); "
             "Piper: darkman / gosia.</small></p><table><tr><th>kwestia</th><th>oryginał</th><th>Edge → aktor</th>"
             "<th>Supertonic</th><th>Supertonic → aktor</th><th>Piper</th><th>Piper → aktor</th></tr>")
    for r in json.load(open(ak / "rows.json")):
        i = r["id"]
        cells = "".join(f"<td><audio style='width:170px' controls preload=none src='akcent/{i:04d}-{n}.wav'></audio></td>"
                        for n in ("0-oryginal", "c-pool", "src-st", "c-st", "src-piper", "c-piper"))
        h.append(f"<tr><td>{html.escape(r['say'])}</td>{cells}</tr>")
    h.append("</table>")

def table(title, note, cols, d=ak, anchor="", sub="22.12", order=50):
    """One block per line (same layout as the director table): the line's text full width (text variants such as
    "stare: ... · Sonnet: ... ⟶ ..." split into separate small lines), then the players in a grid."""
    begin("arch", anchor or d.name, title, sub, order)
    h.append(f"<p><small>{note}</small></p><div class=lines>")
    for r in json.load(open(d / "rows.json")):
        i = r["id"]
        parts = list(dict.fromkeys(x.strip() for x in re.split(r" · |\s+⟶\s+", r["say"]) if x.strip()))
        main = re.sub(r"^stare:\s*", "", parts[0]) if parts else ""
        rest = "".join(f"<div class=en>{html.escape(x)}</div>" for x in parts[1:])
        h.append(f"<div class=line><div class=pl>{i}. {html.escape(main)}</div>{rest}"
                 f"<div class=grid style='grid-template-columns:repeat({len(cols)},minmax(140px,1fr))'>")
        for c, n in cols:
            ok = (d / f"{i:04d}-{n}.wav").exists()
            h.append(f"<div class=cell><div class=ch>{c}</div>"
                     + (f"<audio controls preload=none src='{d.name}/{i:04d}-{n}.wav'></audio>" if ok else "")
                     + "</div>")
        h.append("</div></div>")
    h.append("</div>")


sl = listen / "slowa"
if (sl / "rows.json").exists():
    table("Intonacja słowo w słowo z angielskiego",
          "LLM paruje polskie słowa z angielskimi („Dżoni” ↔ „John”), Whisper daje czasy angielskich słów w oryginale, "
          "Edge czasy polskich. Każde polskie słowo dostaje wysokość i głośność swojego angielskiego odpowiednika "
          "(względem reszty kwestii), ruch wewnątrz słowa zostaje z Edge'a. „poziom”: tylko wysokość całej kwestii "
          "(jak w dubbingu ze stałym profilem). „słowa + kształt” (nowe): w sparowanym słowie także ruch wysokości angielskiego słowa (wznoszenie, opadanie), 30 % ruchu Edge'a zostaje dla polskich sylab. „szczyt na akcent”: szczyt angielskiego słowa trafia w polską akcentowaną (przedostatnią) sylabę. „rytm i pauzy”: pauzy między słowami jak cisze aktora, słowa, które aktor przeciąga, też przeciągnięte. „wzorzec wg emocji”: zamiast jednego wzorca postać ma trzy (spokój / podniesiony / krzyk) z własnych kwestii, kwestia dostaje najbliższy. Wszystkie „→ aktor”: Chatterbox VC ze stałym profilem postaci.",
          [("oryginał", "0-oryginal"), ("Edge surowy → aktor", "c-raw"), ("poziom → aktor", "c-level"),
           ("słowa → aktor", "c-words"), ("słowa + kształt → aktor", "c-shape"),
           ("+ szczyt na akcent → aktor", "c-stress"), ("+ rytm i pauzy → aktor", "c-timing"),
           ("+ rytm, wzorzec wg emocji → aktor", "c-bank"), ("słowa + kształt (bez barwy)", "shape")], sl, order=55)
_fitp = base / "out/film/word-prosody-fit/length.json"
FIT = json.load(open(_fitp)) if _fitp.exists() else {}  # the length-budget translation per line (length_translate.py)


def table_lines(title, intro, cols, d, legend=""):
    """One block per line: the Polish text full width, English and the director's plan under it, then a grid of
    players with the measured end movement under each (green = agrees with the plan, red = against it)."""
    h.append(f"{title}{intro}{legend}")
    h.append("<div class=lines>")
    cj = json.load(open(d / "contours.json")) if (d / "contours.json").exists() else {}

    def sketch(pts, dur):
        """The melody as a line (semitones against the clip's median, -8..+8), darker = louder; under it a loudness
        strip (darker = louder, white = silence); time on a scale shared by the row."""
        W, H, S = 300, 60, 8
        X = lambda t: t / dur * W
        Y = lambda v: (H - S) / 2 - max(min(v, 8), -8) / 8 * ((H - S) / 2 - 3)
        ink = lambda db: max(0.08, min(1.0, (db + 30) / 30))
        el = [f"<line x1=0 x2={W} y1={(H - S) / 2} y2={(H - S) / 2} stroke='#ddd' />"]
        for p0, p1 in zip(pts[::2], pts[2::2]):
            if p0[1] is not None and p1[1] is not None and p1[0] - p0[0] < 0.05:
                el.append(f"<line x1={X(p0[0]):.1f} y1={Y(p0[1]):.1f} x2={X(p1[0]):.1f} y2={Y(p1[1]):.1f} "
                          f"stroke='#000' stroke-opacity={ink(p0[2] if len(p0) > 2 else 0):.2f} stroke-width=3 "
                          f"stroke-linecap=round vector-effect=non-scaling-stroke />")
            if len(p0) > 2:
                el.append(f"<rect x={X(p0[0]):.1f} y={H - S} width={X(p1[0]) - X(p0[0]) + 0.3:.1f} height={S} "
                          f"fill='#000' fill-opacity={ink(p0[2]) * 0.7:.2f} />")
        return (f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio=none style='width:100%;height:64px;background:#fafafa'>"
                + "".join(el) + "</svg>")
    for r in json.load(open(d / "rows2.json")):
        i = r["id"]
        cl = cj.get(str(i), {})
        dur = max([p[-1][0] for p in cl.values() if p] + [1.0])
        plan = " ".join(f"<span class=chip>„{html.escape(p['text'])}”: akcent <b>{html.escape(p['accent'])}</b>, "
                        f"koniec <b>{p['end']}</b></span>" for p in r["phrases"])
        h.append(f"<div class=line><div class=pl>{i}. {html.escape(r['pl'])}</div>"
                 f"<div class=en>{html.escape(r['en'])}</div>"
                 f"<div class=plan><span class=chip>{r['type']}</span>{plan}"
                 + (f"<span class=chip>też wyróżnione: <b>{html.escape(', '.join(r['emph']))}</b></span>" if r.get("emph") else "")
                 + f" <small>{html.escape(r['why'])}</small></div>"
                 f"<div class=grid style='--n:{len(cols)}'>")
        for c, n in cols:
            e = r["ends"].get(n, {})
            cls = {True: "ok", False: "bad"}.get(e.get("ok"), "")
            v = e.get("v", "")
            v = "" if v in ("", "-") else f"{float(v):+.1f}"
            src = f"{d.name}/{i:04d}-{n}.wav"
            fit = FIT.get(str(i)) if n in ("c-dirgfit", "c-dirk", "c-v2") else None
            h.append(f"<div class=cell><div class=ch>{c}</div>"
                     + (f"<audio controls preload=none src='{src}'></audio>" if (d / f"{i:04d}-{n}.wav").exists() else "")
                     + (sketch(cl[n], dur) if n in cl else "")
                     + f"<div class='end {cls}'>{('koniec ' + v + ' st') if v else ''}</div>"
                     + (f"<div class=ch><b>{html.escape(fit['say'])}</b> (czas mowy ×{fit.get('ratio', '?')} aktora)</div>"
                        if fit and fit.get("say") else "") + "</div>")
        h.append("</div></div>")
    h.append("</div>")


rz = listen / "rezyser"
if (rz / "rows2.json").exists():
    begin("index", "rezyser", "Reżyser intonacji: 14 kwestii", order=10)
    sc = json.load(open(rz / "score.json")) if (rz / "score.json").exists() else {}
    # 23:45: older columns (c-bank "rytm + wzorzec", c-dirn25 "reżyser na 25 %") dropped from the table to keep it
    # short (owner, 22:06); their files stay in listen/rezyser
    RZ_COLS = [("oryginał", "0-oryginal", "głos aktora z filmu, przycięty wg słów."),
               ("nowa wersja", "c-v2",
                "nowe tłumaczenie, własna melodia Edge'a (bez partytury); mowa zwolniona na czas podmiany głosu, "
                "najlepsze z 6 podejść, dłuższe wybrzmiewanie końców, pauzy tylko tam, gdzie robi je aktor; pytania bez doklejanego „tak”, które psuło ich wznoszenie."),
               ("partytura od LLM", "c-dirg",
                "agent opisuje melodię aktora słowami i pisze partyturę na polskie sylaby; stare tłumaczenie."),
               ("głos Edge'a", "dirgpre", "to samo co „partytura od LLM”, przed podmianą głosu na aktora."),
               ("LLM, nowe tłumaczenie", "c-dirgfit",
                "partytura od LLM na tekście tłumaczonym na długość aktora; tekst pod wykresem."),
               ("korpus, nowe tłumaczenie", "c-dirk",
                "partytura z korpusu nEMO: 5 najbliższych polskich zdań (sylaby, akcent, emocja) uśrednione z "
                "szablonem, bez LLM; końcówka pytań z reguły (w korpusie nie ma pytań).")]
    score = ", ".join(f"{c} {sc[n]}" for c, n, _ in RZ_COLS if n in sc)
    table_lines(
        "",
        "<p class=lead>Każda kwestia: tekst, angielski oryginał, plan reżysera (etykiety), potem kolumny:</p>"
        "<ul class=legend>" + "".join(f"<li><b>{c}</b>: {html.escape(t)}</li>" for c, _, t in RZ_COLS) + "</ul>"
        "<p><small><b>Wykres</b> pod odtwarzaczem: linia = wysokość głosu w czasie (szara = średnia kwestii), "
        "ciemniej = głośniej; pasek = głośność. Kolumny jednej kwestii mają wspólną skalę czasu.<br>"
        "<b>Koniec ±x st</b>: zmierzony ruch wysokości na ostatnich 0,12 s w półtonach (+ rośnie, − opada; +4 to "
        "wyraźne pytanie). <span class='end ok'>zielony</span> = zgodnie z planem reżysera, "
        "<span class='end bad'>czerwony</span> = wbrew."
        + (f" Zgodnych na 14: {score}." if score else "") + "</small></p>"
        "<details><summary>Wytyczne agenta dla każdej kwestii</summary>" + "".join(
            f"<p><small><b>{int(f.stem[6:])}:</b> " + " ".join(html.escape(g) for g in json.load(open(f))["guidelines"])
            + "</small></p>" for f in sorted(rz.glob("score-*.json"))) + "</details>"
        "<details><summary>Historia zmian</summary><ul class=legend style='font-size:13px;color:#555'>"
        "<li>17:40: melodia wg wytycznych agenta (partytura na sylaby, z 4 podejść podmiany głosu wybrane "
        "najbliższe zamierzonej); klipy oryginału przycięte wg słów (wcześniej 9 z 14 zaczynało się za późno).</li>"
        "<li>21:20: ostatnia samogłoska dźwięczna (Edge szeptał końcówki); załamanie głosu aktora w 7 pominięte; "
        "„w”/„z” bez samogłoski doklejone do następnej sylaby; 59 z własnym nagraniem aktora jako wzorcem barwy.</li>"
        "<li>21:45: nowe tłumaczenie na długość aktora (LLM widzi całą scenę, kwestie odstające o ponad 15 % wracają "
        "do poprawki); 38 wybrane ręcznie.</li>"
        "<li>22:40: (1) wyrównanie słów aktora z sąsiednimi kwestiami, więc w 5 nie ma już „drive back”, a w 6 "
        "sapania na początku; (2) długości sylab z polskiego rytmu (przedostatnia ×1,1, koniec frazy ×1,25), nie od "
        "LLM; (3) końcówki: łagodne wygaszenie 90 ms zamiast 15 ms i 0,3 s ciszy na wejściu podmiany głosu "
        "(wcześniej końce były ucięte); (4) nowe tłumaczenie: 4 warianty na kwestię prosto z angielskiego, każdy "
        "zmierzony Edge, wybrany najbliższy czasowi aktora.</li>"
        "<li>23:45: wnioski z korpusu nEMO (4481 polskich nagrań): rytm wydłuża już tylko koniec kwestii (×1,34), "
        "przedostatnią sylabę ostatniego słowa (×1,21) i sylabę przed przecinkiem (×1,32), bo Edge sam wydłuża akcent, "
        "więc dawne ×1,1 dublowało; nowe dzielenie na sylaby; nowa kolumna „korpus”: partytura bez LLM, z 5 "
        "najbliższych zdań korpusu i szablonu (w pomiarach na korpusie tak samo dobra jak najlepszy LLM, długości "
        "sylab dużo lepsze). Kolumny „rytm + wzorzec” i „reżyser na 25 %” zdjęte z tabeli.</li>"
        "<li>23.12, 10:20: „nowa wersja”: Twoje oceny dały własnej melodii Edge'a 4,5 na 5, a melodii aktora 3,8, więc "
        "partytura wypada; reszta zmian w opisie kolumny.</li></ul></details>",
        [(c, n) for c, n, _ in RZ_COLS], rz)
mo = listen / "mono"
if (mo / "rows.json").exists():
    table("Monotonny lektor + intonacja aktora",
          "Baza: Edge spłaszczony do monotonu (styl reportażowy; zostają tylko drgania głosu krótsze niż ~40 ms), "
          "więc jego własne opadanie na końcu („Barbaro”) znika: pomiar na kwestii 52, ostatni kawałek słowa: aktor "
          "−0,6 półtonu, dotychczasowy rytm+wzorzec −3,6, nowe −1,2 / −0,7. Rytm jak w „rytm + wzorzec wg emocji” "
          "(pauzy aktora, słowo 0,9–1,2×, tempo stałe w słowie), kwestia najwyżej lekko skrócona, nigdy rozciągana. "
          "„słowa”: każde polskie słowo niesie ruch swojego angielskiego odpowiednika (szczyt na polskiej sylabie "
          "akcentowanej), więc przy przestawionym szyku melodia idzie za słowem. „fraza”: melodia fraza v1 w czasie, "
          "teraz na dokładnych granicach słów (wav2vec2). Dwa tłumaczenia: stare i Sonnet pod melodię (tekst Sonnet po strzałce).",
          [("oryginał", "0-oryginal"), ("rytm + wzorzec wg emocji", "c-bank"), ("stare + fraza v1", "c-phr1-old"),
           ("mono + słowa", "c-mword-old"), ("mono + fraza", "c-mphrase-old"),
           ("Sonnet, mono + słowa", "c-mword-sonnet"), ("Sonnet, mono + fraza", "c-mphrase-sonnet")], mo, sub="22.12 12:05", order=51)
sy = listen / "sylaby"
if (sy / "rows.json").exists():
    table("Aktorstwo sylaba w sylabę",
          "Nowe podejście. (1) Granice angielskich słów z wymuszonego wyrównania wav2vec2 zamiast z Whispera (Whisper "
          "mylił się o 0,2–0,3 s: „Barbara” zaczynała się u niego na „bra”; <a href='granice/index.html'>spektrogramy "
          "z trzema podziałami</a>), sylaby z pików głośności. (2) To samo angielskie zdanie czyta neutralny Edge EN; "
          "aktorstwo = różnica aktor − neutralny: o ile słowo dłuższe (aktor przeciąga „Barbra” 1,55× → „Barbaro” "
          "ok. 1,5× dłuższe niż neutralny polski Edge, wszystkie trzy sylaby), cała kwestia tak wolna jak u aktora "
          "(najwyżej do początku następnej). (3) Najmocniejsza sylaba słowa u aktora trafia na polską akcentowaną "
          "(przedostatnią), sylaby przed i po na sylaby przed i po. „sylaby”: polska sylaba dostaje melodię "
          "odpowiadającego jej kawałka aktora wprost. „sylaby Δ”: polski Edge + tylko to, co aktor zagrał ponad neutralny "
          "Edge EN w tym miejscu słowa. Tempo stałe w obrębie sylaby. Tłumaczenie stare.",
          [("oryginał", "0-oryginal"), ("rytm + wzorzec wg emocji", "c-bank"),
           ("stare + fraza v1", "c-phr1-old"), ("sylaby → aktor", "c-syll"), ("sylaby Δ → aktor", "c-sylld")], sy, sub="22.12 11:45", order=52)
fz = listen / "fraza"
if (fz / "rows.json").exists():
    table("Melodia całej frazy + rytm aktora",
          "Punkt wyjścia: „+ rytm, wzorzec wg emocji” (najlepsze dotąd). „fraza”: melodia całej kwestii idzie za "
          "aktorem w czasie (wygładzona), sparowane słowa są tylko kotwicami, więc słowa bez pary (np. „Już”) dostają "
          "melodię miejsca, w którym stoją, a nie Edge'a; v1: odcinki między kotwicami trwały tyle co u aktora "
          "(0,7–1,8×), co dawało skoki tempa (luźne granice słów Whispera, zmieniony szyk). v2 (10:10): tempo stałe w "
          "obrębie słowa, słowa przeciągane przez aktora lekko dłuższe (0,9–1,15×), całość co najwyżej skrócona do "
          "długości napisu, nigdy spowolniona. Trzy tłumaczenia: stare, pod melodię od Claude Sonnet i od Codex (gpt-6-luna).",
          [("oryginał", "0-oryginal"), ("rytm + wzorzec wg emocji", "c-bank"),
           ("stare + fraza v1 (skoki tempa)", "c-phr1-old"), ("stare + fraza v2", "c-phr-old"),
           ("Sonnet + fraza v2", "c-phr-sonnet"), ("Codex + fraza v2", "c-phr-codex")], fz, sub="22.12 10:10", order=53)
ml = listen / "melodia"
if (ml / "rows.json").exists():
    table("Tłumaczenie pod melodię",
          "Tłumacz (Claude Sonnet) dostaje melodię oryginału słowo po słowie: sylaby, wysokość (low/mid/high/PEAK), "
          "ruch (rising/falling), pauzy, i pisze polską kwestię o podobnej liczbie sylab, z odpowiednikiem szczytu w tym "
          "samym miejscu frazy. Dalej to samo co w „+ rytm, wzorzec wg emocji”. Porównanie: stare tłumaczenie tą samą "
          "drogą.", [("oryginał", "0-oryginal"), ("stare tłumaczenie → aktor", "c-old"),
                     ("pod melodię → aktor", "c-melody"), ("pod melodię (bez barwy)", "melody")], ml, order=56)
if (ak / "0003-c-canora.wav").exists():
    table("Nowe polskie źródła + barwa aktora",
          "Canora: polski fine-tune Kokoro-82M (Apache-2.0, lokalnie na CPU, 2× szybciej niż czas rzeczywisty), głosy "
          "jakub / zofia. Edge Multilingual: Andrew/Brian (m), Ava/Emma (k) mówiące po polsku. „→ aktor”: Chatterbox VC, "
          "wzorzec ~10 s tej samej osoby.",
          [("oryginał", "0-oryginal"), ("Canora", "canora"), ("Canora → aktor", "c-canora"), ("Andrew/Ava", "ml0"),
           ("→ aktor", "c-ml0"), ("Brian/Emma", "ml1"), ("→ aktor", "c-ml1")], anchor="zrodla", order=62)
if (ak / "0003-ctx.wav").exists():
    table("Kwestia czytana w kontekście",
          "Edge dostaje poprzednią kwestię + tę + następną jako jeden tekst, a z wyniku wycinamy tylko tę kwestię "
          "(czasy słów z Edge). Pytanie: czy otoczenie poprawia intonację?",
          [("oryginał", "0-oryginal"), ("Edge sama kwestia", "edge"), ("Edge w kontekście", "ctx"),
           ("sama → aktor", "c-pool"), ("w kontekście → aktor", "c-ctx")], anchor="kontekst", order=63)

cb = listen / "chatterbox"
if (cb / "rows.json").exists():
    begin("arch", "chatterbox", "Chatterbox Multilingual na GTX 970 (jmpc): emocja z oryginału", "21/22.12", order=70)
    h.append("<p><small>"
             "<b>płasko</b>: wbudowany głos; <b>z głośności</b>: głos aktora, poziom emocji (exaggeration) ustawiony z "
             "głośności oryginału; <b>z kwestii</b>: próbką głosu jest ta sama kwestia aktora (styl i emocja z niej). "
             "Szybkość: 1,3–2,5 × czas nagrania (wolniej niż czas rzeczywisty), 3,3 GB pamięci karty.</small></p>"
             "<table><tr><th>kwestia</th><th>oryginał</th><th>płasko</th><th>z głośności</th><th>z kwestii</th></tr>")
    for r in json.load(open(cb / "rows.json")):
        i = r["id"]
        cells = "".join(f"<td><audio style='width:170px' controls preload=none src='chatterbox/{i:04d}-{n}.wav'></audio></td>"
                        for n in ("0-oryginal", "flat", "mapped", "perline"))
        h.append(f"<tr><td>{html.escape(r['pl'])}<br><small>{html.escape(r['en'])}</small></td>{cells}</tr>")
    h.append("</table>")

it = listen / "intonacja"
if (it / "report.json").exists():
    begin("arch", "intonacja", "Intonacja: Edge TTS + prozodia aktora", "21/22.12", order=71)
    h.append("<p><small>Dla każdej kwestii: oryginał (głos "
             "aktora wyciągnięty z filmu), surowy Edge TTS, <b>energia</b> (polska melodia z TTS, ale wysokość "
             "względem normy aktora, rozpiętość i głośność z oryginału) i <b>krzywa</b> (cały kontur wysokości "
             "aktora rozciągnięty na polskie zdanie), <b>nacisk</b> (energia + akcent na 1–2 słowach: wysokość +3 półtony, "
             "+4 dB, 15 % dłużej; słowa wybrał LLM na podstawie słów zaakcentowanych przez aktora, zmierzonych z "
             "wysokości i głośności). Przetworzone metodą PSOLA (Praat).</small></p>"
             "<table><tr><th>kwestia</th><th>oryginał</th><th>Edge</th><th>energia</th><th>krzywa</th><th>nacisk</th></tr>")
    emph = {r["id"]: r for r in json.load(open(it / "emphasis.json"))} if (it / "emphasis.json").exists() else {}
    for r in json.load(open(it / "report.json")):
        i = r["id"]
        cells = "".join(f"<td><audio style='width:160px' controls preload=none src='intonacja/{i:03d}-{n}.wav'></audio></td>"
                        for n in ("0-oryginal", "1-edge", "2-energia", "3-krzywa", "4-nacisk"))
        e = emph.get(i)
        note = (f"<br><small>aktor: {html.escape(e['en_marked'])} → nacisk: {html.escape(', '.join(e['pl_stress']))}"
                f"</small>") if e else ""
        h.append(f"<tr><td>{html.escape(r['say'])}<br><small>wysokość {r['level_st']:+} półtonu, rozpiętość "
                 f"×{r['range_x']}, głośność {r['gain_db']:+} dB</small>{note}</td>{cells}</tr>")
    h.append("</table>")

v2 = listen / "voices2"
if v2.exists():
    lab = {"edge": "Edge TTS (online, Microsoft)", "supertonic3": "Supertonic 3 (lokalnie, CPU)", "piper": "Piper (obecny)"}
    begin("arch", "voices2", "Bardziej naturalne głosy: to samo zdanie", "21.12", order=72)
    h.append("<p><small>„Zmianę czasu powinni zrobić pierwszego dnia "
             "lata. Jest ósma, a wciąż jest jasno. Matka chce pamiętać, a my jedziemy dwieście mil.” "
             "Supertonic: głosy 0–4 żeńskie, 5–9 męskie (z wysokości głosu).</small></p><table>")
    for f in sorted(v2.iterdir(), key=lambda f: (not f.name.startswith("edge"), f.name)):
        h.append(f"<tr><td>{lab.get(f.stem.split('-')[0], '')}</td><td>{html.escape(f.stem)}</td>"
                 f"<td style='width:60%'><audio class=wide controls preload=none src='voices2/{f.name}'></audio></td></tr>")
    h.append("</table>")

begin("arch", "glosy", "Te same zdania, różne głosy (RTF, WER)", "21.12", order=73)
h.append("<p><small>RTF = czas syntezy ÷ długość nagrania (mniej = szybciej; poniżej 1 = szybciej niż czas "
         "rzeczywisty). WER = odsetek słów, których Whisper medium nie rozpoznał (mniej = wyraźniej). Wszystko "
         "zmierzone na laptopie (i7-1265U), chyba że nazwa zaczyna się od jmpc.</small></p>"
         "<table><tr><th>głos</th><th>RTF</th><th>WER</th>")
h += [f"<th>{html.escape(corpus[i])}</th>" for i in PICK]
h.append("</tr>")
for d, s, a in rows:
    rel = Path("..") / "out" / d.name
    wer = f"{a['corpus_wer'] * 100:.1f} %" if "corpus_wer" in a else ""
    h.append(f"<tr><td><b>{html.escape(d.name)}</b></td><td>{s.get('rtf', '')}</td><td>{wer}</td>")
    h += [f"<td><audio controls preload=none src='{rel}/{i:03d}.wav'></audio></td>" for i in PICK]
    h.append("</tr>")
h.append("</table>")

ref = base / "src" / "pocket-pl" / "reference.wav"
if ref.exists():
    begin("arch", "pocket-ref", "Próbka, z której Pocket TTS sklonował głos (reference.wav z karty modelu)", "21.12",
          order=74)
    h.append("<p><audio controls preload=none src='../src/pocket-pl/reference.wav'></audio> "
             "<small>Każdy plik WAV może być takim głosem; tę samą próbkę dostaną Chatterbox i konwersja barwy "
             "w nocy na jmpc.</small></p>")

card = listen / "pocket-card"
if card.exists():
    begin("arch", "pocket-card", "Pocket TTS po polsku: próbki z karty modelu (autora, nie nasz pomiar)", "21.12",
          order=75)
    h.append("<table>")
    texts = {}
    if (card / "texts.txt").exists():
        texts = dict(l.split("\t", 1) for l in (card / "texts.txt").read_text(encoding="utf-8").splitlines() if "\t" in l)
    for w in sorted(card.glob("*.wav")):
        h.append(f"<tr><td>{html.escape(texts.get(w.stem, w.stem))}</td>"
                 f"<td><audio controls preload=none src='pocket-card/{w.name}'></audio></td></tr>")
    h.append("</table>")

# owner, 2026-12-22: index.html = current work (director table, then full-length tracks); every older experiment goes
# to archiwum.html, one collapsed block each, newest first. Nothing linked before may drop off both pages.
SECTIONS.sort(key=lambda x: x[0])
TITLE = "lektor: odsłuch"
idx = [x for x in SECTIONS if x[1] == "index"]
arc = [x for x in SECTIONS if x[1] == "arch"]
head = lambda t: f"<!DOCTYPE html><html lang=pl><meta charset=utf-8><title>{t}</title>{CSS}"

page = [head(TITLE), f"<h1>{TITLE}</h1>",
        "<p class=lead>Polski lektor i dubbing na filmie z domeny publicznej (<i>Noc żywych trupów</i>, 1968). "
        "Na górze bieżąca praca: intonacja 14 kwestii w kilku wariantach. Niżej całe sceny. "
        "Starsze eksperymenty (akcent, barwa, głosy TTS) są w archiwum.</p>",
        "<nav class=toc>" + "".join(f"<a href='#{a}'>{html.escape(t)}</a>" for _, _, a, t, _, _ in idx)
        + f"<a href='archiwum.html'>Archiwum ({len(arc)} eksperymentów) →</a></nav>"]
for _, _, a, t, sub, body in idx:
    page.append(f"<h2 id={a}>{html.escape(t)}</h2>")
    page += body
page.append(f"<h2 id=archiwum>Archiwum</h2><p><a href='archiwum.html'>Starsze eksperymenty ({len(arc)}) →</a></p>")
(listen / "index.html").write_text("\n".join(page), encoding="utf-8")

page = [head(TITLE + ": archiwum"), f"<h1>{TITLE}: archiwum</h1>",
        "<p class=lead><a href='index.html'>← bieżąca praca</a>. Eksperymenty, których już nie rozwijamy, od "
        "najnowszego. Każdy jest zwinięty: kliknij tytuł, żeby rozwinąć.</p>"]
for _, _, a, t, sub, body in arc:
    page.append(f"<details class=arch id={a}><summary>{html.escape(t)} <small>{html.escape(sub)}</small></summary>")
    page += body
    page.append("</details>")
(listen / "archiwum.html").write_text("\n".join(page), encoding="utf-8")
print(listen / "index.html", listen / "archiwum.html")
