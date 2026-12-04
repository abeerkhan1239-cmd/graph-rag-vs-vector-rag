import { NextResponse } from "next/server";
import Anthropic from "@anthropic-ai/sdk";

export const runtime = "nodejs";
export const maxDuration = 60;

// Identical prompt for every method: the only variable is the context it is given.
const SYSTEM = `You answer questions about European tech companies using ONLY the numbered context passages provided.
Rules:
- Use only facts stated in the context. If the context does not contain the answer, say what is missing.
- Cite passages inline like [2] or [1][4].
- Be brief: 1–4 sentences, or a short list when the question asks for several items.`;

type Item = { source: string; text: string };

export async function POST(req: Request) {
  if (!process.env.ANTHROPIC_API_KEY) {
    return NextResponse.json({ error: "no-key" }, { status: 501 });
  }
  const { question, items } = (await req.json()) as { question: string; items: Item[] };
  const context = (items || []).slice(0, 60).map((it, k) => `[${k + 1}] (${it.source}) ${it.text}`).join("\n");

  try {
    const client = new Anthropic();
    const msg = await client.beta.messages.create({
      model: "claude-opus-5-5",
      max_tokens: 2000,
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      output_config: { effort: "low" },
      system: [{ type: "text", text: SYSTEM, cache_control: { type: "ephemeral" } }],
      messages: [{ role: "user", content: `CONTEXT\n${context}\n\nQUESTION\n${String(question).slice(0, 300)}` }],
    });
    if (msg.stop_reason === "refusal") return NextResponse.json({ answer: "The model declined to answer this one." });
    const answer = msg.content.map((b) => (b.type === "text" ? b.text : "")).join("").trim();
    return NextResponse.json({ answer });
  } catch (e) {
    if (e instanceof Anthropic.RateLimitError) return NextResponse.json({ error: "Rate limited — try again in a moment." }, { status: 429 });
    if (e instanceof Anthropic.APIError) return NextResponse.json({ error: `Claude API error ${e.status}` }, { status: 502 });
    return NextResponse.json({ error: "Could not reach Claude." }, { status: 502 });
  }
}
