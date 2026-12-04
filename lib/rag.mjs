// Both retrievers, shared by the Next.js API route and the Node scripts (embed, eval).
// Same corpus, same embedding model, same context budget: the only difference is HOW
// context is picked — nearest text chunks (vector) vs. walking the entity graph (graph).

import fs from "fs";
import path from "path";

export const EMBED_MODEL = "Xenova/multilingual-e5-small";
export const DIM = 384;
export const BUDGET = 3200; // characters of context each method may hand to the LLM

// ---------- embeddings -----------------------------------------------------------------
let extractorPromise = null;
export async function getExtractor() {
  if (!extractorPromise) {
    extractorPromise = import("@huggingface/transformers")
      .then(({ pipeline, env }) => {
        const local = path.join(process.cwd(), "models");
        if (fs.existsSync(path.join(local, EMBED_MODEL, "onnx", "model_quantized.onnx"))) {
          env.localModelPath = local;
          env.allowRemoteModels = false;
        }
        if (process.env.VERCEL) env.cacheDir = "/tmp/.transformers-cache";
        return pipeline("feature-extraction", EMBED_MODEL, { dtype: "q8" });
      })
      .catch((e) => {
        extractorPromise = null;
        throw e;
      });
  }
  return extractorPromise;
}

// e5 models expect "query: " / "passage: " prefixes.
export async function embed(texts, kind = "passage") {
  const extractor = await getExtractor();
  const out = await extractor(texts.map((t) => `${kind}: ${t}`), { pooling: "mean", normalize: true });
  return out.tolist();
}

const dot = (a, b, off) => {
  let s = 0;
  for (let i = 0; i < DIM; i++) s += a[i] * b[off + i];
  return s;
};

// ---------- data -------------------------------------------------------------------------
let cache = null;
export function loadData(root = process.cwd()) {
  if (cache) return cache;
  const d = (f) => path.join(root, "data", f);
  const chunks = JSON.parse(fs.readFileSync(d("chunks.json"), "utf8"));
  const graph = JSON.parse(fs.readFileSync(d("graph.json"), "utf8"));
  const buf = fs.readFileSync(d("vectors.bin"));
  const vecs = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  // vectors.bin = all chunk vectors, then all entity vectors (same order as the JSON files)
  const entOffset = chunks.length * DIM;

  const nodeIdx = new Map(graph.nodes.map((n, i) => [n.id, i]));
  const adj = graph.nodes.map(() => []);
  graph.edges.forEach((e, k) => {
    const a = nodeIdx.get(e.a), b = nodeIdx.get(e.b);
    adj[a].push({ to: b, w: e.w, k });
    adj[b].push({ to: a, w: e.w, k });
  });
  const chunkIdx = new Map(chunks.map((c, i) => [c.id, i]));

  // alias matcher for spotting entities in a question (case-insensitive, whole words)
  const aliasList = [];
  graph.nodes.forEach((n, i) => {
    for (const a of [n.id, ...(n.aliases || [])]) if (a.length >= 3) aliasList.push([a.toLowerCase(), i]);
  });
  aliasList.sort((x, y) => y[0].length - x[0].length);

  // keyword index (BM25) so the vector baseline is a strong, standard hybrid retriever
  const bm25 = buildBm25(chunks.map((c) => `${c.title} ${c.text}`));

  cache = { chunks, graph, vecs, entOffset, nodeIdx, adj, chunkIdx, aliasList, bm25 };
  return cache;
}

// ---------- BM25 -------------------------------------------------------------------------
const STOP = new Set("the a an and or of to in on for is are was were be with at by from as it its this that what which who whom how do does did has have had been their there they them than into about over most more many".split(" "));
export const tokenize = (t) => (t.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter((x) => x.length > 1 && !STOP.has(x));

function buildBm25(texts) {
  const df = new Map();
  const docs = texts.map((t) => {
    const toks = tokenize(t), tf = new Map();
    for (const x of toks) tf.set(x, (tf.get(x) || 0) + 1);
    for (const x of tf.keys()) df.set(x, (df.get(x) || 0) + 1);
    return { tf, len: toks.length };
  });
  const avg = docs.reduce((a, d) => a + d.len, 0) / docs.length, N = docs.length;
  return (query) => {
    const q = [...new Set(tokenize(query))];
    return docs.map((d) => {
      let s = 0;
      for (const t of q) {
        const f = d.tf.get(t);
        if (!f) continue;
        const idf = Math.log(1 + (N - df.get(t) + 0.5) / (df.get(t) + 0.5));
        s += (idf * f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (d.len / avg)));
      }
      return s;
    });
  };
}

// ---------- vector RAG -------------------------------------------------------------------
// Hybrid dense + BM25 with reciprocal rank fusion, then fill the budget with whole chunks.
export function vectorRetrieve(qvec, question, data = loadData()) {
  const { chunks, vecs, bm25 } = data;
  const dense = chunks.map((_, i) => dot(qvec, vecs, i * DIM));
  const kw = bm25(question);
  const rank = (arr) => {
    const order = arr.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    const r = new Array(arr.length);
    order.forEach(([, i], k) => (r[i] = k));
    return r;
  };
  const rd = rank(dense), rk = rank(kw);
  const fused = chunks.map((_, i) => 1 / (60 + rd[i]) + 1 / (60 + rk[i]));
  const order = fused.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);

  const items = [];
  let used = 0;
  for (const [score, i] of order) {
    const c = chunks[i];
    if (used + c.text.length > BUDGET) {
      if (used > BUDGET * 0.85) break;
      continue;
    }
    items.push({ kind: "chunk", id: c.id, text: c.text, source: c.title, url: c.url, section: c.section, score: +(score * 100).toFixed(2), dense: +dense[i].toFixed(3) });
    used += c.text.length;
  }
  return { items, chars: used };
}

// ---------- graph RAG --------------------------------------------------------------------
export function findSeeds(qvec, question, data = loadData()) {
  const { graph, vecs, entOffset, aliasList } = data;
  const q = ` ${question.toLowerCase().replace(/[^\p{L}\p{N}\s.&-]/gu, " ")} `;
  const seeds = new Map(); // node index -> weight
  let masked = q;
  for (const [a, i] of aliasList) {
    const re = new RegExp(`(?<![\\p{L}\\p{N}])${a.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}])`, "u");
    if (re.test(masked)) {
      seeds.set(i, Math.max(seeds.get(i) || 0, 1));
      masked = masked.replace(re, " "); // longest alias wins ("Just Eat Takeaway" before "Just Eat")
    }
  }
  // semantic entity matches for questions that don't name an entity ("food delivery in Asia")
  const sims = graph.nodes.map((_, i) => [dot(qvec, vecs, entOffset + i * DIM), i]).sort((a, b) => b[0] - a[0]);
  for (const [s, i] of sims.slice(0, 4)) if (!seeds.has(i)) seeds.set(i, 0.35 * Math.max(0, (s - 0.75) / 0.15));
  // text anchor: entities mentioned in the best-matching passages. Covers concepts that never
  // became graph nodes ("bankruptcy", "the Samwer brothers") — the graph walk starts from there.
  const top = vectorRetrieve(qvec, question, data).items.slice(0, 4);
  const counts = new Map();
  for (const it of top) {
    const c = data.chunks[data.chunkIdx.get(it.id)];
    for (const sid of c.sents) for (const e of graph.sentences[sid].ents) counts.set(e, (counts.get(e) || 0) + 1);
    counts.set(c.title.replace(/\s*\(.*\)$/, ""), (counts.get(c.title.replace(/\s*\(.*\)$/, "")) || 0) + 2);
  }
  const maxC = Math.max(1, ...counts.values());
  for (const [e, c] of counts) {
    const i = data.nodeIdx.get(e);
    if (i === undefined || seeds.get(i) >= 1) continue;
    const deg = graph.nodes[i].degree;
    seeds.set(i, Math.max(seeds.get(i) || 0, (0.4 * c) / maxC / Math.sqrt(1 + deg / 20)));
  }
  return [...seeds.entries()].filter(([, w]) => w > 0.02);
}

// Personalized PageRank from the seed entities: who is structurally close to them?
function ppr(seeds, adj, n, alpha = 0.25, iters = 30) {
  const restart = new Float64Array(n);
  const tot = seeds.reduce((a, [, w]) => a + w, 0) || 1;
  for (const [i, w] of seeds) restart[i] = w / tot;
  const wsum = adj.map((es) => es.reduce((a, e) => a + Math.log1p(e.w), 0));
  let p = Float64Array.from(restart);
  for (let it = 0; it < iters; it++) {
    const next = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (!p[i] || !wsum[i]) continue;
      for (const e of adj[i]) next[e.to] += ((1 - alpha) * p[i] * Math.log1p(e.w)) / wsum[i];
    }
    for (let i = 0; i < n; i++) next[i] += alpha * restart[i];
    p = next;
  }
  return p;
}

export function graphRetrieve(qvec, question, data = loadData()) {
  const { graph, adj, nodeIdx, chunks, chunkIdx, vecs } = data;
  const n = graph.nodes.length;
  const seeds = findSeeds(qvec, question, data);
  const p = ppr(seeds, adj, n);
  // hub-dampened relevance: "Germany" or "Europe" touch everything and shouldn't win by default
  const rel = graph.nodes.map((node, i) => p[i] / Math.sqrt(1 + node.degree));
  const maxRel = Math.max(...rel) || 1;

  const items = [];
  let used = 0;
  const push = (it) => {
    if (used + it.text.length > BUDGET) return false;
    items.push(it);
    used += it.text.length;
    return true;
  };

  // 1) entity map: what each named seed entity is connected to (structure the chunks can't show)
  const strongSeeds = seeds.filter(([, w]) => w >= 1).map(([i]) => i);
  const mapSeeds = strongSeeds.length ? strongSeeds : seeds.sort((a, b) => b[1] - a[1]).slice(0, 1).map(([i]) => i);
  for (const i of mapSeeds.slice(0, 3)) {
    const node = graph.nodes[i];
    const nb = adj[i]
      .map((e) => ({ name: graph.nodes[e.to].id, w: e.w, art: graph.nodes[e.to].isArticle, r: rel[e.to] }))
      .sort((a, b) => b.art - a.art || b.w - a.w || b.r - a.r)
      .slice(0, 18);
    push({ kind: "entity", id: node.id, text: `${node.id} — co-mentioned with: ${nb.map((x) => `${x.name}${x.w > 1 ? ` (${x.w})` : ""}`).join(", ")}.`, source: "knowledge graph" });
  }

  // 2) evidence sentences, scored by the graph relevance of the entities they mention
  const seedSet = new Set(seeds.map(([i]) => i));
  const scored = [];
  for (const [sid, s] of Object.entries(graph.sentences)) {
    let g = 0, seedHits = 0;
    for (const e of s.ents) {
      const i = nodeIdx.get(e);
      if (i === undefined) continue;
      g += rel[i] / maxRel;
      if (seedSet.has(i)) seedHits++;
    }
    // every sentence also belongs to the article it comes from (half weight), so plain
    // statements like "It filed for insolvency in 2024" stay reachable through the graph
    const ai = s.about && !s.ents.includes(s.about) ? nodeIdx.get(s.about) : undefined;
    if (ai !== undefined) {
      g += (0.5 * rel[ai]) / maxRel;
      if (seedSet.has(ai)) seedHits += 0.5;
    }
    if (g < 0.02) continue;
    const ci = chunkIdx.get(s.chunk);
    const sem = dot(qvec, vecs, ci * DIM);
    // relational sentences (2+ entities) carry the links; semantic fit keeps them on-topic
    const score = g * (s.ents.length >= 2 ? 1.4 : 1) * (1 + 0.5 * Math.min(seedHits, 2)) + 3 * Math.max(0, sem - 0.78);
    scored.push([score, sid, s]);
  }
  scored.sort((a, b) => b[0] - a[0]);
  for (const [score, sid, s] of scored) {
    if (used > BUDGET * 0.97) break;
    const doc = graph.docs[s.doc];
    push({ kind: "sentence", id: sid, text: s.text, source: doc.title, url: doc.url, ents: s.ents, score: +score.toFixed(3) });
  }

  // subgraph for the UI: seeds + most relevant entities + the edges between them
  const top = rel.map((r, i) => [r, i]).sort((a, b) => b[0] - a[0]).slice(0, 22).map(([, i]) => i);
  const keep = new Set([...seeds.map(([i]) => i), ...top]);
  const used_ents = new Set(items.flatMap((it) => it.ents || []));
  const sub = {
    nodes: [...keep].map((i) => ({ id: graph.nodes[i].id, seed: seedSet.has(i), article: graph.nodes[i].isArticle, rel: +(rel[i] / maxRel).toFixed(3), community: graph.nodes[i].community, inContext: used_ents.has(graph.nodes[i].id) })),
    edges: graph.edges.filter((e) => keep.has(nodeIdx.get(e.a)) && keep.has(nodeIdx.get(e.b))).map((e) => ({ a: e.a, b: e.b, w: e.w })),
  };
  return { items, chars: used, seeds: seeds.map(([i, w]) => ({ id: graph.nodes[i].id, w: +w.toFixed(2) })), subgraph: sub };
}

export function contextText(items) {
  return items.map((it, k) => `[${k + 1}] (${it.source}) ${it.text}`).join("\n");
}

// ---------- hybrid -----------------------------------------------------------------------
// Half the budget each: the top text chunks first (precise local facts), then graph
// evidence (cross-document links), skipping sentences the chunks already contain.
export function hybridRetrieve(qvec, question, data = loadData()) {
  const v = vectorRetrieve(qvec, question, data), g = graphRetrieve(qvec, question, data);
  const items = [];
  let used = 0;
  for (const it of v.items) {
    if (used + it.text.length > BUDGET / 2) break;
    items.push(it);
    used += it.text.length;
  }
  const have = items.map((i) => i.text).join(" ");
  for (const it of g.items) {
    if (have.includes(it.text) || used + it.text.length > BUDGET) continue;
    items.push(it);
    used += it.text.length;
  }
  return { items, chars: used, seeds: g.seeds, subgraph: g.subgraph };
}
