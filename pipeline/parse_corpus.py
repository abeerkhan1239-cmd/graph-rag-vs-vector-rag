"""Turn raw Wikipedia HTML into clean prose + the wiki links found in it.

Output: data/corpus/docs.json — one record per article:
  {id, title, url, paragraphs: [{section, text, links: [{text, target}]}]}
Only body paragraphs are kept (no infobox, tables, navboxes, references).
"""
import html, json, pathlib, re, urllib.parse
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "corpus"
SKIP_SECTIONS = {"References", "External links", "See also", "Notes", "Further reading", "Sources", "Citations", "Bibliography"}
MAX_WORDS = 2200  # cap per article so one huge page can't dominate the corpus


class Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paras, self.section = [], "Introduction"
        self.in_p = self.in_h2 = False
        self.skip_depth = 0  # inside <sup>, <style>, tables, infobox…
        self.buf, self.links, self.a_href, self.a_text, self.h2 = [], [], None, [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if self.skip_depth or tag in ("sup", "style", "table", "script") or "mw-editsection" in cls or "noprint" in cls:
            if tag not in ("br", "img", "wbr", "meta", "link"):
                self.skip_depth += 1
            return
        if tag == "h2":
            self.in_h2, self.h2 = True, []
        elif tag == "p":
            self.in_p, self.buf, self.links = True, [], []
        elif tag == "a" and self.in_p:
            href = a.get("href", "")
            self.a_href = href if href.startswith("/wiki/") and ":" not in href[6:] else None
            self.a_text = []

    def handle_endtag(self, tag):
        if self.skip_depth:
            if tag not in ("br", "img", "wbr", "meta", "link"):
                self.skip_depth -= 1
            return
        if tag == "h2" and self.in_h2:
            self.in_h2, self.section = False, "".join(self.h2).strip()
        elif tag == "a" and self.in_p and self.a_href:
            target = urllib.parse.unquote(self.a_href[6:].split("#")[0]).replace("_", " ")
            text = "".join(self.a_text).strip()
            if target and text:
                self.links.append({"text": text, "target": target})
            self.a_href = None
        elif tag == "p" and self.in_p:
            self.in_p = False
            text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            if len(text.split()) >= 8 and self.section not in SKIP_SECTIONS:
                self.paras.append({"section": self.section, "text": text, "links": self.links})

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.in_h2:
            self.h2.append(data)
        if self.in_p:
            self.buf.append(data)
            if self.a_href is not None:
                self.a_text.append(data)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = []
    for f in sorted(RAW.glob("*.json")):
        page = json.loads(f.read_text())
        p = Parser()
        p.feed(page["text"])
        kept, words = [], 0
        for para in p.paras:
            if words > MAX_WORDS:
                break
            kept.append(para)
            words += len(para["text"].split())
        title = page["title"]
        docs.append({"id": f"d{len(docs):02d}", "title": title,
                     "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                     "revid": page.get("revid"), "paragraphs": kept})
        print(f"{title:32s} {len(kept):3d} paras {words:5d} words")
    (OUT / "docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1))
    print(len(docs), "docs,", sum(len(x["text"].split()) for d in docs for x in d["paragraphs"]), "words")


if __name__ == "__main__":
    main()
