import { NextResponse } from "next/server";
// @ts-ignore — plain ESM shared with the Node scripts
import { embed, loadData, vectorRetrieve, graphRetrieve, hybridRetrieve, BUDGET } from "@/lib/rag.mjs";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(req: Request) {
  const { question } = await req.json();
  const q = String(question || "").trim().slice(0, 300);
  if (!q) return NextResponse.json({ error: "Ask a question." }, { status: 400 });

  const t0 = Date.now();
  const data = loadData();
  const [qv] = await embed([q], "query");
  const t1 = Date.now();
  const vector = vectorRetrieve(qv, q, data);
  const t2 = Date.now();
  const graph = graphRetrieve(qv, q, data);
  const t3 = Date.now();
  const hybrid = hybridRetrieve(qv, q, data);

  return NextResponse.json({
    question: q,
    budget: BUDGET,
    vector: { ...vector, ms: t2 - t1 },
    graph: { ...graph, ms: t3 - t2 },
    hybrid: { items: hybrid.items, chars: hybrid.chars },
    embedMs: t1 - t0,
    canAnswer: Boolean(process.env.ANTHROPIC_API_KEY),
  });
}
