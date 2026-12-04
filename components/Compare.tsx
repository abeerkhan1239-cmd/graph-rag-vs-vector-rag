"use client";

import { useState } from "react";
import GraphView, { SubGraph } from "./GraphView";
import type { Question } from "@/app/page";

type Item = { kind: "chunk" | "entity" | "sentence"; id: string; text: string; source: string; url?: string; section?: string };
type Side = { items: Item[]; chars: number; ms?: number };
type Result = {
  question: string;
  budget: number;
  vector: Side;
  graph: Side & { seeds: { id: string; w: number }[]; subgraph: SubGraph };
  hybrid: Side;
  canAnswer: boolean;
};
type Answer = { text?: string; error?: string; loading?: boolean };

const PRESETS = ["m6", "m2", "g3", "b5", "g5", "f1", "b1", "h9"];

const ctxOf = (items: Item[]) => items.map((i) => `(${i.source}) ${i.text}`).join("\n").toLowerCase();
const found = (items: Item[], gold: string[][]) => gold.map((alts) => alts.some((a) => ctxOf(items).includes(a.toLowerCase())));

function Highlight({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length) return <>{text}</>;
  const re = new RegExp(`(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  const parts = text.split(re);
  return <>{parts.map((p, i) => (i % 2 ? <mark key={i}>{p}</mark> : p))}</>;
}

function GoldChips({ gold, hits }: { gold: string[][]; hits: boolean[] }) {
  const n = hits.filter(Boolean).length;
  return (
    <div className="gold">
      <span className={`score ${n === gold.length ? "full" : n === 0 ? "none" : "part"}`}>{n}/{gold.length} answer facts in context</span>
      {gold.map((g, i) => (
        <span key={i} className={`chip ${hits[i] ? "hit" : "miss"}`}>{hits[i] ? "✓" : "✗"} {g[0]}</span>
      ))}
    </div>
  );
}

export default function Compare({ questions }: { questions: Question[] }) {
  const [q, setQ] = useState("");
  const [res, setRes] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [answers, setAnswers] = useState<Record<string, Answer>>({});

  const byId = Object.fromEntries(questions.map((x) => [x.id, x]));
  const preset = res ? questions.find((x) => x.q.toLowerCase() === res.question.toLowerCase()) : undefined;
  const terms = preset ? preset.gold.flat() : [];

  async function run(question: string) {
    const text = question.trim();
    if (!text) return;
    setQ(text);
    setBusy(true);
    setErr("");
    setAnswers({});
    try {
      const r = await fetch("/api/retrieve", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ question: text }) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Retrieval failed");
      setRes(data);
      if (data.canAnswer) {
        for (const m of ["vector", "graph"] as const) {
          setAnswers((a) => ({ ...a, [m]: { loading: true } }));
          fetch("/api/answer", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ question: text, items: data[m].items }) })
            .then((x) => x.json())
            .then((x) => setAnswers((a) => ({ ...a, [m]: x.answer ? { text: x.answer } : { error: x.error || "No answer" } })))
            .catch(() => setAnswers((a) => ({ ...a, [m]: { error: "Could not reach the answer service." } })));
        }
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  }

  const column = (m: "vector" | "graph") => {
    if (!res) return null;
    const side = res[m];
    const hits = preset ? found(side.items, preset.gold) : null;
    const docs = new Set(side.items.map((i) => i.source).filter((s) => s !== "knowledge graph")).size;
    const ans = answers[m];
    return (
      <section className={`col ${m}`}>
        <div className="col-head">
          <h3>{m === "vector" ? "Vector RAG" : "GraphRAG"}</h3>
          <p className="how">
            {m === "vector"
              ? "Hybrid dense + keyword search, top passages until the budget is full."
              : `Seeds: ${res.graph.seeds.slice(0, 5).map((s) => s.id).join(", ") || "none"} → personalized PageRank over the entity graph → linked evidence.`}
          </p>
          <p className="meta">{side.items.length} snippets · {docs} source article{docs === 1 ? "" : "s"} · {side.chars.toLocaleString()} chars</p>
        </div>
        {preset && hits && <GoldChips gold={preset.gold} hits={hits} />}
        <div className="answer">
          {!res.canAnswer && <p className="muted">Live answers need a Claude API key on the server. Below is exactly the context Claude would receive.</p>}
          {ans?.loading && <p className="muted pulse">Claude is answering from this context…</p>}
          {ans?.text && <p>{ans.text}</p>}
          {ans?.error && <p className="muted">{ans.error}</p>}
        </div>
        {m === "graph" && <GraphView data={res.graph.subgraph} />}
        <ol className="items">
          {side.items.map((it, k) => (
            <li key={it.id + k} className={it.kind}>
              <span className="n">{k + 1}</span>
              <div>
                <span className="src">
                  {it.kind === "entity" ? "graph neighbourhood" : it.url ? <a href={it.url} target="_blank" rel="noreferrer">{it.source}</a> : it.source}
                  {it.section && it.section !== "Introduction" ? ` · ${it.section}` : ""}
                </span>
                <p><Highlight text={it.text} terms={terms} /></p>
              </div>
            </li>
          ))}
        </ol>
      </section>
    );
  };

  const hybridHits = res && preset ? found(res.hybrid.items, preset.gold) : null;

  return (
    <section className="compare" id="try">
      <form className="ask" onSubmit={(e) => { e.preventDefault(); run(q); }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. Which companies did Rocket Internet found or invest in?" aria-label="Question" maxLength={300} />
        <button disabled={busy || !q.trim()}>{busy ? "Retrieving…" : "Compare"}</button>
      </form>
      <div className="presets">
        <span>Try:</span>
        {PRESETS.map((id) => byId[id] && (
          <button key={id} className="preset" onClick={() => run(byId[id].q)} disabled={busy}>
            <em>{byId[id].type}</em> {byId[id].q}
          </button>
        ))}
      </div>
      {err && <p className="error">{err}</p>}
      {!res && !busy && <p className="empty">Pick a question above. Benchmark questions show which required facts each method found.</p>}
      {res && (
        <>
          {preset && hybridHits && (
            <div className="hybrid-strip">
              <b>Hybrid</b> (half the budget for each method) would get
              <GoldChips gold={preset.gold} hits={hybridHits} />
            </div>
          )}
          <div className="cols">
            {column("vector")}
            {column("graph")}
          </div>
        </>
      )}
    </section>
  );
}
