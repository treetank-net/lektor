"""A play from Wolne Lektury (XML) -> its text in reading order: [{kind: name | dir | cue | head, who, text, cue}]. `cue` numbers the speeches; a direction inside a speech keeps its number."""
import re, sys, json
import xml.etree.ElementTree as ET
SKIP = {"pe", "pa", "pr", "pt", "motyw", "begin", "end", "extra", "nota_red", "abstrakt", "uwaga", "autor_utworu", "nazwa_utworu", "podtytul", "lista_osob", "motto_podpis", "dedykacja"}
clean = lambda s: re.sub(r"\s+", " ", s.replace("---", " — ").replace(",,", "„").replace('"', "”")).strip()


def read(path):
    r = ET.fromstring(re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", open(path, encoding="utf-8").read())); r = next(e for e in r if e.tag != "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF"); out, st = [], {"who": None, "cue": -1}
    def add(kind, s, inside=False):
        s = clean(s)
        if re.search(r"\w", s):
            if out and out[-1]["kind"] == kind == "cue" and out[-1]["cue"] == st["cue"]: out[-1]["text"] += " " + s
            else: out.append({"kind": kind, "who": st["who"], "text": s, "cue": st["cue"] if kind == "cue" or inside else None})
    def flat(e): return "" if e.tag in SKIP else (e.text or "") + "".join(flat(c) + (c.tail or "") for c in e)
    def speech(e):
        add("cue", e.text or "")
        for c in e:
            if c.tag in SKIP: pass
            elif c.tag in ("didaskalia", "didask_tekst"): add("dir", flat(c), True)
            elif c.tag in ("akap", "strofa", "wers_normalny", "akap_dialog"): speech(c)
            else: add("cue", flat(c))
            add("cue", c.tail or "")
    def walk(e):
        for c in e:
            if c.tag in SKIP: continue
            if c.tag == "naglowek_osoba": st["who"] = clean(flat(c)); add("name", flat(c))
            elif c.tag == "kwestia": st["cue"] += 1; speech(c)
            elif c.tag in ("didaskalia", "didask_tekst", "miejsce_czas"): add("dir", flat(c))
            elif c.tag.startswith("naglowek"): add("head", flat(c))
            else: walk(c)
    walk(r); return out


if __name__ == "__main__":
    s = read(sys.argv[1]); print(len(s), "pieces", {k: sum(x["kind"] == k for x in s) for k in ("head", "name", "dir", "cue")}, "words of speech", sum(len(x["text"].split()) for x in s if x["kind"] == "cue")); [print(x) for x in s[int(sys.argv[2]):int(sys.argv[2]) + 14]]
