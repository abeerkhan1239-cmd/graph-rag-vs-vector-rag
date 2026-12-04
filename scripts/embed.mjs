// Embeds every chunk (vector RAG) and every entity profile (graph RAG seed matching)
// with the same local model, into data/vectors.bin (Float32, chunks first then entities).
import fs from "fs";
import { embed, DIM } from "../lib/rag.mjs";

const chunks = JSON.parse(fs.readFileSync("data/chunks.json", "utf8"));
const graph = JSON.parse(fs.readFileSync("data/graph.json", "utf8"));

// entity profile = name + aliases + the first sentences that mention it
const firstSents = new Map();
for (const s of Object.values(graph.sentences)) {
  for (const e of s.ents) {
    const arr = firstSents.get(e) || [];
    if (arr.length < 2) arr.push(s.text);
    firstSents.set(e, arr);
  }
}
const profiles = graph.nodes.map((n) => `${n.id}${n.aliases?.length ? ` (${n.aliases.join(", ")})` : ""}. ${(firstSents.get(n.id) || []).join(" ")}`.slice(0, 900));
const texts = [...chunks.map((c) => `${c.title}. ${c.text}`), ...profiles];

const out = new Float32Array(texts.length * DIM);
const B = 16;
for (let i = 0; i < texts.length; i += B) {
  const v = await embed(texts.slice(i, i + B), "passage");
  v.forEach((row, k) => out.set(row, (i + k) * DIM));
  if ((i / B) % 10 === 0) process.stdout.write(`\r  ${i + v.length}/${texts.length}`);
}
fs.writeFileSync("data/vectors.bin", Buffer.from(out.buffer));
console.log(`\n✓ ${chunks.length} chunk + ${graph.nodes.length} entity vectors -> data/vectors.bin (${(out.byteLength / 1e6).toFixed(1)} MB)`);
