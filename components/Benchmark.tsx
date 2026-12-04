import type { Question } from "@/app/page";

type Rec = { recall: number; found: boolean[]; docs: number };
type Row = { id: string; set: string; type: string; q: string; gold: string[]; vector: Rec; graph: Rec; hybrid: Rec };
type Sum = { n: number; vector: number; graph: number; hybrid: number; vectorDocs: number; graphDocs: number };
type Results = { budget: number; summary: Record<string, Sum>; rows: Row[] };
type Stats = { docs: number; sentences: number; entities: number; relations: number; communities: number };

const pct = (x: number) => `${Math.round(x * 100)}%`;
const METHODS = ["vector", "graph", "hybrid"] as const;
const LABEL = { vector: "Vector RAG", graph: "GraphRAG", hybrid: "Hybrid" };

function Bar({ v, m }: { v: number; m: string }) {
  return (
    <div className="bar">
      <i className={m} style={{ width: `${Math.max(2, v * 100)}%` }} />
      <span>{pct(v)}</span>
    </div>
  );
}

export default function Benchmark({ results, stats }: { results: Results; questions: Question[]; stats: Stats }) {
  const groups: [string, string][] = [
    ["single-fact", "Single fact — “Who founded Klarna?”"],
    ["multi-hop", "Multi-hop — “Which companies did Index Ventures back?”"],
    ["global", "Across the corpus — “Which companies are in Munich?”"],
  ];
  const sets: [string, string][] = [
    ["dev set", "Dev — used while building"],
    ["held-out set", "Held-out — exposed 2 bugs, then re-run"],
    ["blind set", "Blind — written first, run once"],
  ];
  const s = results.summary;

  return (
    <section className="bench" id="benchmark">
      <h2>Benchmark</h2>
      <p className="sub">
        {s.all.n} questions, each with a list of facts the answer must contain (names, dates, amounts). Score = share of those facts that reach the model&apos;s
        context. If a fact never reaches the context, no model can answer it faithfully, so this is a ceiling on answer quality. It needs no LLM judge and gives the same result every run.
      </p>

      <div className="tables">
        {[["By question type", groups], ["By question set", sets]].map(([title, list]) => (
          <table key={title as string} className="sum">
            <caption>{title as string}</caption>
            <thead><tr><th /><th>n</th>{METHODS.map((m) => <th key={m}>{LABEL[m]}</th>)}</tr></thead>
            <tbody>
              {(list as [string, string][]).map(([k, label]) => (
                <tr key={k}>
                  <th scope="row">{label}</th>
                  <td className="num">{s[k].n}</td>
                  {METHODS.map((m) => <td key={m}><Bar v={s[k][m]} m={m} /></td>)}
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>

      <div className="findings">
        <div>
          <h4>Graph wins when the answer is spread across articles</h4>
          <p>On multi-hop questions, GraphRAG gets {pct(s["multi-hop"].graph)} of required facts vs {pct(s["multi-hop"].vector)} for vector. Ask about Rocket Internet&apos;s portfolio and vector search returns six passages from the Rocket Internet article. The graph follows its links into the Zalando, Jumia, HelloFresh and Foodpanda articles, where those facts actually are. It uses {s.all.graphDocs.toFixed(1)} source articles per answer vs {s.all.vectorDocs.toFixed(1)}.</p>
        </div>
        <div>
          <h4>Vector wins on simple facts</h4>
          <p>The graph spreads its budget across many entities, so a one-sentence answer can get crowded out. It misses &ldquo;Who founded Bolt?&rdquo;, which vector gets right away. On the blind set, graph alone ({pct(s["blind set"].graph)}) does worse than vector ({pct(s["blind set"].vector)}).</p>
        </div>
        <div>
          <h4>Hybrid is best on every set</h4>
          <p>Half the budget goes to the top passages, half to graph evidence: {pct(s["blind set"].hybrid)} on the blind set and {pct(s.all.hybrid)} overall. In practice: use a graph as an extra retriever, not a replacement.</p>
        </div>
      </div>

      <details className="perq">
        <summary>All {results.rows.length} questions</summary>
        <table>
          <thead><tr><th>Question</th><th>Set</th>{METHODS.map((m) => <th key={m}>{LABEL[m]}</th>)}</tr></thead>
          <tbody>
            {results.rows.map((r) => (
              <tr key={r.id}>
                <td>{r.q}<br /><small>{r.gold.join(" · ")}</small></td>
                <td><small>{r.set === "heldout" ? "held-out" : r.set}<br />{r.type}</small></td>
                {METHODS.map((m) => (
                  <td key={m} className={`cell ${r[m].recall === 1 ? "full" : r[m].recall === 0 ? "none" : "part"}`}>{pct(r[m].recall)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>

      <h2 className="how-h">How it works</h2>
      <ol className="steps">
        <li><b>Corpus.</b> {stats.docs} English Wikipedia articles: European startups (Zalando, N26, Klarna, Delivery Hero…) and the investors linking them (Rocket Internet, Kinnevik, Prosus, Index Ventures…). Body paragraphs only, at most ~2,200 words each.</li>
        <li><b>Vector index.</b> ~110-word chunks, embedded with multilingual-e5-small, plus BM25 keyword search, merged by reciprocal rank fusion. This is a strong standard baseline, not a weak one.</li>
        <li><b>Knowledge graph, no LLM.</b> Entities come from Wikipedia&apos;s own links, and each link&apos;s text becomes an alias, so different spellings of a name mostly end up on one node without any LLM. Two entities named in the same sentence get an edge, and that sentence is stored as evidence. Result: {stats.entities} entities, {stats.relations.toLocaleString()} relations, {stats.communities} Louvain communities. Microsoft&apos;s LazyGraphRAG uses the same no-LLM indexing idea, which costs far less than LLM extraction.</li>
        <li><b>Graph retrieval.</b> Find the entities in the question (by alias and by embedding, plus entities from the top passages), run personalized PageRank from them, damp hubs like &ldquo;Germany&rdquo;, then pick evidence sentences that link the highest-ranked entities.</li>
        <li><b>Answering.</b> Each context goes to Claude with the same prompt (&ldquo;use only this context, cite passages&rdquo;). The benchmark scores the context, so it doesn&apos;t depend on the model.</li>
      </ol>

      <h2 className="how-h">Limitations, stated plainly</h2>
      <ul className="limits">
        <li>Small benchmark ({s.all.n} questions) that I wrote myself, against one {stats.docs}-article corpus. The differences are directional, not statistically tested.</li>
        <li>The dev set was used to tune the retriever. The held-out set exposed two indexing bugs (missing short names like &ldquo;Tiger Global&rdquo;, and sentences with no named entity that the graph couldn&apos;t reach). I fixed them and re-ran it, so it isn&apos;t clean anymore. Only the blind set is untouched. Before the fixes, the held-out score was vector 83% vs graph 70%.</li>
        <li>Edges mean &ldquo;mentioned together&rdquo;, not a typed relation like &ldquo;invested in&rdquo;. LLM extraction would add relation types and better entity coverage, at a much higher indexing cost.</li>
        <li>Link targets aren&apos;t resolved through Wikipedia redirects, so a few entities are split in two (&ldquo;Kinnevik AB&rdquo; vs &ldquo;Investment AB Kinnevik&rdquo;). That is the next fix. I left it alone so the blind set stays untouched.</li>
        <li>The score measures retrieval (are the facts in the context?), not whether the final answer is well written.</li>
      </ul>
    </section>
  );
}
