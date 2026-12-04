# GraphRAG vs Vector RAG: a side-by-side comparison

**Live demo: https://graph-rag-vs-vector-rag.vercel.app**

Ask one question. Two retrievers pick context from the same corpus with the same 3,200-character budget, and the app shows what each one found, which required facts made it in, and the part of the knowledge graph the graph retriever used.

## The problem

Standard RAG takes the text chunks most similar to the question. That works when the answer sits in one passage. It struggles when the answer is **spread across documents**: *"Which companies did Rocket Internet back?"* has its answer in the Zalando, Jumia, HelloFresh and Foodpanda articles, not in the Rocket Internet article. GraphRAG claims to fix this by following entity links. This project measures how much it actually helps, and where it hurts.

## Results (34 questions, 3 question sets)

Score = share of the facts an answer must contain (names, dates, amounts) that reach the model's context. If a fact never reaches the context, no model can answer it faithfully.

![Benchmark: share of answer facts found by method and question type](docs/charts/benchmark.png)

| Question type | n | Vector RAG | GraphRAG | Hybrid |
|---|---|---|---|---|
| Single fact ("Who founded Klarna?") | 11 | **100%** | 91% | **100%** |
| Multi-hop ("Which companies did Index Ventures back?") | 15 | 73% | **96%** | **96%** |
| Across the corpus ("Which companies are in Munich?") | 8 | 56% | 67% | **75%** |

| Question set | n | Vector RAG | GraphRAG | Hybrid |
|---|---|---|---|---|
| Dev (used while building) | 19 | 75% | 90% | 91% |
| Held-out (exposed 2 bugs, re-run after fixing) | 9 | 83% | 93% | 96% |
| **Blind (written first, run once)** | 6 | 79% | 74% | **91%** |

What this shows:
- **Graph wins when the answer spans documents.** On multi-hop questions it gets 96% vs 73%, and it draws on 5.5 source articles per answer vs 2.7.
- **Vector wins on simple facts.** The graph spreads its budget across many entities and can crowd out a one-sentence answer ("Who founded Bolt?"). On the blind set, graph alone does *worse* than vector.
- **Hybrid** (half the budget each) is best on every set. Use the graph as an extra retriever, not a replacement.

## How it was checked

- **Same everything except retrieval:** same corpus, same embedding model, same character budget, same answer prompt.
- **A strong baseline:** vector RAG is hybrid dense + BM25 with reciprocal rank fusion, not plain cosine search.
- **Deterministic metric:** gold-fact recall in the context. No LLM judge, and the same result every run (`npm run eval`).
- **Three question sets so tuning can't hide:** the dev set was used to tune. The held-out set found two indexing bugs (missing short names like "Tiger Global", and sentences with no named entity that the graph couldn't reach). Before the fixes it scored **vector 83% vs graph 70%**. The 6 blind questions were written before the fix and run exactly once. The pre-fix run is saved in `eval/results-v1.json`.
- Gold answers were checked against the corpus text. One error was found and corrected *against* GraphRAG: Tencent also backed Scalable Capital.

## Stack

| Step | What | Where |
|---|---|---|
| Corpus | 37 English Wikipedia articles (European startups + investors), MediaWiki API, body paragraphs only | `pipeline/fetch_corpus.py`, `parse_corpus.py` |
| Graph | Entities from wiki links + aliases, sentence co-occurrence edges with evidence, Louvain communities (networkx). **No LLM at index time** (the LazyGraphRAG idea): 652 entities, 1,874 relations | `pipeline/build_graph.py` |
| Embeddings | `multilingual-e5-small`, run locally via transformers.js | `scripts/embed.mjs` |
| Retrieval | Vector: dense + BM25 + RRF. Graph: seed entities (alias + embedding + top passages) → personalized PageRank → hub-damped evidence scoring. Hybrid: half each | `lib/rag.mjs` |
| App | Next.js 14, d3-force graph view, Claude (`claude-opus-5-5`) answers with the same prompt for every method | `app/`, `components/` |
| Eval | 34 questions with gold facts, 3 sets | `eval/questions.json`, `scripts/eval.mjs` |

## Run it

```bash
python3 pipeline/fetch_corpus.py && python3 pipeline/parse_corpus.py && python3 pipeline/build_graph.py
npm install && npm run embed && npm run eval
npm run dev        # http://localhost:4960
```

Retrieval and the benchmark run with **no API key**. Set `ANTHROPIC_API_KEY` in `.env.local` to also get Claude's answer from each context.

## Limitations

- Small benchmark that I wrote myself, on one 37-article corpus. The differences are directional, not significance-tested.
- Edges mean "mentioned in the same sentence", not typed relations ("invested in"). LLM extraction would add relation types and better entity coverage, at a much higher indexing cost.
- Link targets aren't resolved through Wikipedia redirects, so a few entities are split in two ("Kinnevik AB" vs "Investment AB Kinnevik"). That's the next fix. I left it alone to keep the blind set clean.
- The metric scores retrieval, not how well the final answer is written.

Corpus text © Wikipedia contributors, CC BY-SA 4.0.
