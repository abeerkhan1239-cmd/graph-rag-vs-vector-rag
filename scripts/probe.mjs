// Debug helper: node scripts/probe.mjs "question" — prints what each retriever would hand the LLM.
import { embed, loadData, vectorRetrieve, graphRetrieve } from "../lib/rag.mjs";
const q = process.argv.slice(2).join(" ");
const data = loadData();
const [qv] = await embed([q], "query");
const v = vectorRetrieve(qv, q, data), g = graphRetrieve(qv, q, data);
console.log("Q:", q, "\n--- VECTOR", v.chars);
for (const it of v.items) console.log(` • (${it.source}) ${it.text.slice(0, 160)}`);
console.log("--- GRAPH", g.chars, "seeds:", g.seeds.map((s) => `${s.id}:${s.w}`).join(", "));
for (const it of g.items) console.log(` • [${it.kind}] (${it.source}) ${it.text.slice(0, 220)}`);
