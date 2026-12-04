import fs from "fs";
import path from "path";
import Compare from "@/components/Compare";
import Benchmark from "@/components/Benchmark";

export type Question = { id: string; set: string; type: string; q: string; gold: string[][] };

function load() {
  const read = (f: string) => JSON.parse(fs.readFileSync(path.join(process.cwd(), f), "utf8"));
  const questions: Question[] = read("eval/questions.json");
  const results = read("data/eval-results.json");
  const graph = read("data/graph.json");
  const stats = {
    docs: Object.keys(graph.docs).length,
    sentences: Object.keys(graph.sentences).length,
    entities: graph.nodes.length,
    relations: graph.edges.length,
    communities: graph.communities.length,
  };
  return { questions, results, stats };
}

export default function Page() {
  const { questions, results, stats } = load();
  const s = results.summary;
  const pct = (x: number) => `${Math.round(x * 100)}%`;

  return (
    <main>
      <header className="hero">
        <p className="eyebrow">Retrieval experiment · {stats.docs} Wikipedia articles on European tech companies</p>
        <h1>Does a knowledge graph find what plain vector search misses?</h1>
        <p className="lede">
          Ask one question. Two retrievers pick context from the same {stats.sentences.toLocaleString()} sentences, with the same {results.budget.toLocaleString()}-character budget.
          <b> Vector RAG</b> takes the passages closest to your question. <b>GraphRAG</b> finds the companies, people and investors you mention, then follows their links across articles.
        </p>
        <div className="kpis">
          <div className="kpi"><span>{pct(s["blind set"].hybrid)}</span>Hybrid, blind test</div>
          <div className="kpi"><span>{pct(s["blind set"].vector)}</span>Vector RAG, blind test</div>
          <div className="kpi"><span>{pct(s["blind set"].graph)}</span>GraphRAG, blind test</div>
          <div className="kpi"><span>{pct(s["multi-hop"].graph)}</span>GraphRAG on multi-hop<small>vs {pct(s["multi-hop"].vector)} vector</small></div>
        </div>
        <p className="kpi-note">Share of required answer facts that reach the model&apos;s context. Blind test = {s["blind set"].n} questions written before their only run.</p>
      </header>

      <Compare questions={questions} />

      <Benchmark results={results} questions={questions} stats={stats} />

      <footer>
        <p>
          Corpus: English Wikipedia (CC BY-SA 4.0), fetched December 2026. Embeddings: multilingual-e5-small, run locally. Graph: entity co-occurrence + Louvain
          communities, built without LLM calls (the LazyGraphRAG approach). Answers: Claude, with the identical prompt for every method.
        </p>
      </footer>
    </main>
  );
}
