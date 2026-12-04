// Scores both retrievers on eval/questions.json.
// Metric: gold-answer recall in the retrieved context — the share of required answer items
// (names, dates, amounts) that appear in what each method hands the LLM (passages + their
// source titles), at the same character budget.
// If an item isn't in the context, no LLM can answer it faithfully, so this is an upper bound
// on answer quality that needs no LLM judge and is fully reproducible.
import fs from "fs";
import { embed, loadData, vectorRetrieve, graphRetrieve, hybridRetrieve, contextText, BUDGET } from "../lib/rag.mjs";

const qs = JSON.parse(fs.readFileSync("eval/questions.json", "utf8"));
const data = loadData();
const hit = (ctx, alts) => alts.some((a) => ctx.toLowerCase().includes(a.toLowerCase()));

const rows = [];
for (const q of qs) {
  const [qv] = await embed([q.q], "query");
  const res = { vector: vectorRetrieve(qv, q.q, data), graph: graphRetrieve(qv, q.q, data), hybrid: hybridRetrieve(qv, q.q, data) };
  const row = { id: q.id, set: q.set, type: q.type, q: q.q, gold: q.gold.map((g) => g[0]) };
  for (const [m, r] of Object.entries(res)) {
    const ctx = contextText(r.items); // exactly what the LLM sees, incl. "(source title)"
    const found = q.gold.map((g) => hit(ctx, g));
    row[m] = { recall: found.filter(Boolean).length / found.length, found, docs: new Set(r.items.map((i) => i.source)).size, chars: r.chars };
  }
  rows.push(row);
  console.log(`${{ dev: " ", heldout: "*", blind: "!" }[q.set]}${q.id.padEnd(3)} vec ${(row.vector.recall * 100).toFixed(0).padStart(3)}%  graph ${(row.graph.recall * 100).toFixed(0).padStart(3)}%  hybrid ${(row.hybrid.recall * 100).toFixed(0).padStart(3)}%  ${q.q}`);
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const summary = {};
const groups = { "single-fact": (r) => r.type === "single-fact", "multi-hop": (r) => r.type === "multi-hop", global: (r) => r.type === "global",
  "dev set": (r) => r.set === "dev", "held-out set": (r) => r.set === "heldout", "blind set": (r) => r.set === "blind", all: () => true };
for (const [t, f] of Object.entries(groups)) {
  const rs = rows.filter(f);
  summary[t] = { n: rs.length, vector: mean(rs.map((r) => r.vector.recall)), graph: mean(rs.map((r) => r.graph.recall)), hybrid: mean(rs.map((r) => r.hybrid.recall)),
    vectorDocs: mean(rs.map((r) => r.vector.docs)), graphDocs: mean(rs.map((r) => r.graph.docs)) };
}
console.log("\n type          n   vector  graph  hybrid   sources/answer (vec → graph)");
for (const [t, s] of Object.entries(summary))
  console.log(` ${t.padEnd(12)} ${String(s.n).padStart(2)}   ${(s.vector * 100).toFixed(0).padStart(4)}%  ${(s.graph * 100).toFixed(0).padStart(4)}%  ${(s.hybrid * 100).toFixed(0).padStart(4)}%    ${s.vectorDocs.toFixed(1)} → ${s.graphDocs.toFixed(1)}`);
fs.writeFileSync("data/eval-results.json", JSON.stringify({ budget: BUDGET, summary, rows, ranAt: new Date().toISOString() }, null, 1));
