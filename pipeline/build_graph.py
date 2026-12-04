"""Build chunks (for vector RAG) and an entity co-occurrence graph (for GraphRAG).

Index-time approach follows Microsoft's LazyGraphRAG idea: no LLM calls while indexing.
- Entities: every wiki-linked page + each article's own subject. Wikipedia links resolve
  entity names for free ("N26 GmbH", "N26" -> one node). Later unlinked mentions are found
  by matching each entity's aliases (link texts + title without "(company)").
- Relations: two entities mentioned in the same sentence; the sentence is the evidence.
- Communities: Louvain on the weighted graph (networkx).
Outputs data/chunks.json and data/graph.json (embedded later by scripts/embed.mjs).
"""
import json, pathlib, re
from collections import Counter, defaultdict
import networkx as nx

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = json.loads((ROOT / "data/corpus/docs.json").read_text())
CHUNK_WORDS = 110

# Targets that are links but not useful entities (dates, generic concepts).
GENERIC = re.compile(r"^(\d{1,4}s?|\d+ (BC|AD)|January|February|March|April|May|June|July|August|September|October|November|December)\b|^(List of|Timeline of)")
GENERIC_WORDS = {"Smartphone", "Mobile app", "Startup company", "Venture capital", "Initial public offering", "Chief executive officer",
                 "Unicorn (finance)", "E-commerce", "Fintech", "Subsidiary", "Holding company", "Public company", "Private company",
                 "Stock exchange", "Euro", "United States dollar", "Bank", "Software", "Online shopping", "Brand", "Cryptocurrency",
                 "Electric vehicle", "Lithium-ion battery", "Bitcoin", "Covid-19 pandemic", "COVID-19 pandemic", "Pound sterling",
                 "Ride-hailing", "Food delivery", "Online food ordering", "Mergers and acquisitions", "Chief financial officer"}

GENERIC_RE = re.compile(r"( language| people|^Swedes|^Germans|^Americans| krona|^Euro|dollar$|sterling$|^Series [A-Z]|^CEO$|^GmbH$|^Aktiengesellschaft|^Societas Europaea|^On$|^Chief |^Board of directors|^Limited company|^Unicorn|^Initial public|^Subsidiary|^Stock|^Shareholder|^Valuation|^Funding round|^(German|Swedish|Dutch|British|American|Turkish|Nigerian|French|Spanish|Estonian|Finnish|Danish|Swiss|Austrian|Chinese|Indian|Brazilian|Israeli|Russian|European|Italian|Polish|Irish|African|Asian|South African|Singaporean|Australian|Norwegian|Kenyan|Egyptian|Japanese|Korean)$|^German Empire$)", re.I)

SUFFIX = re.compile(r"\s+(GmbH|AB|SE|AG|N\.V\.|Inc\.?|Ltd\.?|Technologies|Management|Holdings|Group)$")

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def clean_title(t: str) -> str:
    return re.sub(r"\s*\((company|business|company\)|software|bank|service|website|app)\)\s*$", "", t).strip()


def main():
    # ---- entities & aliases -------------------------------------------------------------
    canon = {}            # link target -> canonical name
    aliases = defaultdict(set)
    for d in DOCS:
        name = clean_title(d["title"])
        canon[d["title"]] = name
        aliases[name] |= {name, d["title"]}
        for p in d["paragraphs"]:
            for l in p["links"]:
                tgt = l["target"]
                if GENERIC.search(tgt) or tgt in GENERIC_WORDS or GENERIC_RE.search(tgt):
                    continue
                canon.setdefault(tgt, clean_title(tgt))
    # the corpus' own articles are reached via redirects too ("Flix SE" -> FlixBus)
    for extra, to in {"Flix SE": "FlixBus", "Kinnevik": "Kinnevik AB", "Volocopter": "Volocopter Technologies",
                      "Lilium": "Lilium GmbH", "Just Eat Takeaway.com": "Just Eat Takeaway", "Rocket Internet SE": "Rocket Internet"}.items():
        canon[extra] = clean_title(to)
    for d in DOCS:
        for p in d["paragraphs"]:
            for l in p["links"]:
                if l["target"] in canon:
                    txt = l["text"].strip()
                    # anchor texts become aliases only when they look like names
                    if len(txt) >= 3 and txt[0].isupper() and len(txt.split()) <= 5:
                        aliases[canon[l["target"]]].add(txt)
        # article subject: also its short form ("Delivery Hero SE" style handled by title)
    for name in list(aliases) + list(set(canon.values())):
        aliases[name].add(name)
        short = SUFFIX.sub("", name).strip()
        if short != name and (len(short) >= 5 or " " in short):
            aliases[name].add(short)
    # an alias claimed by several entities is ambiguous -> drop it (keep exact names)
    owner = defaultdict(set)
    for name, al in aliases.items():
        for a in al:
            owner[a].add(name)
    alias_to = {a: next(iter(n)) for a, n in owner.items() if len(n) == 1 and len(a) >= 3 and not GENERIC_RE.search(a)}
    for a, n in owner.items():
        if a in n and not GENERIC_RE.search(a):  # an exact name always maps to itself
            alias_to[a] = a
    pattern = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, alias_to), key=len, reverse=True)) + r")(?![\w-])")

    # ---- chunks & sentences -------------------------------------------------------------
    chunks, sentences = [], []
    mention_count = Counter()
    for d in DOCS:
        subject = clean_title(d["title"])
        buf, sect = [], None
        def flush():
            if buf:
                chunks.append({"id": f"c{len(chunks):04d}", "doc": d["id"], "title": d["title"], "url": d["url"],
                               "section": sect, "text": " ".join(s["text"] for s in buf), "sents": [s["id"] for s in buf]})
                for s in buf:
                    s["chunk"] = chunks[-1]["id"]
                buf.clear()
        for p in d["paragraphs"]:
            if p["section"] != sect:
                flush(); sect = p["section"]
            for st in SENT_SPLIT.split(p["text"]):
                st = st.strip()
                if len(st) < 25:
                    continue
                ents = {alias_to[m.group(1)] for m in pattern.finditer(st)}
                # in an article, "The company…" sentences are about the subject
                if subject not in ents and re.match(r"^(The company|It|The firm|The bank|The startup|The group)\b", st):
                    ents.add(subject)
                s = {"id": f"s{len(sentences):05d}", "doc": d["id"], "text": st, "ents": sorted(ents), "about": subject}
                sentences.append(s)
                mention_count.update(ents)
                buf.append(s)
                if sum(len(x["text"].split()) for x in buf) >= CHUNK_WORDS:
                    flush()
            flush() if sum(len(x["text"].split()) for x in buf) >= CHUNK_WORDS * 0.6 else None
        flush()

    # ---- graph ----------------------------------------------------------------------------
    G = nx.Graph()
    subjects = {clean_title(d["title"]) for d in DOCS}
    for s in sentences:
        ents = s["ents"]
        for i, a in enumerate(ents):
            for b in ents[i + 1:]:
                if G.has_edge(a, b):
                    G[a][b]["weight"] += 1
                    G[a][b]["sents"].append(s["id"])
                else:
                    G.add_edge(a, b, weight=1, sents=[s["id"]])
    for e, c in mention_count.items():
        if e in G:
            G.nodes[e]["mentions"] = c
    # drop isolated one-off entities that never co-occur (noise)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=7)
    comm_of = {n: i for i, c in enumerate(comms) for n in c}

    nodes = []
    for n in G.nodes:
        doc_ids = sorted({s["doc"] for s in sentences if n in s["ents"]})
        nodes.append({"id": n, "mentions": G.nodes[n].get("mentions", 0), "degree": G.degree(n),
                      "community": comm_of[n], "isArticle": n in subjects, "docs": doc_ids,
                      "aliases": sorted(a for a, t in alias_to.items() if t == n and a != n)[:8]})
    edges = [{"a": a, "b": b, "w": d["weight"], "sents": d["sents"][:12]} for a, b, d in G.edges(data=True)]
    communities = []
    for i, c in enumerate(comms):
        top = sorted(c, key=lambda n: -G.degree(n, weight="weight"))
        communities.append({"id": i, "size": len(c), "top": top[:12]})

    data = ROOT / "data"
    (data / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    (data / "graph.json").write_text(json.dumps({"nodes": nodes, "edges": edges, "communities": communities,
                                                 "sentences": {s["id"]: {"doc": s["doc"], "chunk": s["chunk"], "text": s["text"], "ents": s["ents"], "about": s["about"]} for s in sentences},
                                                 "docs": {d["id"]: {"title": d["title"], "url": d["url"]} for d in DOCS}},
                                                ensure_ascii=False))
    print(f"{len(chunks)} chunks, {len(sentences)} sentences, {G.number_of_nodes()} entities, {G.number_of_edges()} relations, {len(comms)} communities")
    for c in sorted(communities, key=lambda c: -c["size"])[:8]:
        print(f"  community {c['id']:2d} ({c['size']:3d}): {', '.join(c['top'][:8])}")
    print("top entities:", ", ".join(n for n, _ in sorted(((n, G.degree(n, weight='weight')) for n in G), key=lambda x: -x[1])[:30]))


if __name__ == "__main__":
    main()
