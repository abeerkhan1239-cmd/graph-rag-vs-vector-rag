"use client";

import { useEffect, useMemo, useState } from "react";
import { forceSimulation, forceLink, forceManyBody, forceCenter, forceCollide, SimulationNodeDatum } from "d3-force";

export type SubGraph = {
  nodes: { id: string; seed: boolean; article: boolean; rel: number; community: number; inContext: boolean }[];
  edges: { a: string; b: string; w: number }[];
};
type N = SubGraph["nodes"][number] & SimulationNodeDatum;

const W = 560, H = 340;

// The neighbourhood the graph retriever walked: seeds (ring), corpus companies (filled),
// other entities (small). Lines = co-mentioned in the same sentence; thicker = more often.
export default function GraphView({ data }: { data: SubGraph }) {
  const [layout, setLayout] = useState<{ nodes: N[]; links: { s: N; t: N; w: number }[] } | null>(null);
  const [hover, setHover] = useState<string | null>(null);

  const key = useMemo(() => data.nodes.map((n) => n.id).join("|"), [data]);

  useEffect(() => {
    const nodes: N[] = data.nodes.map((n) => ({ ...n }));
    const idx = new Map(nodes.map((n) => [n.id, n]));
    const links = data.edges.filter((e) => idx.has(e.a) && idx.has(e.b)).map((e) => ({ source: e.a, target: e.b, w: e.w }));
    const sim = forceSimulation(nodes)
      .force("link", forceLink(links).id((d) => (d as N).id).distance(90).strength(0.3))
      .force("charge", forceManyBody().strength(-320))
      .force("center", forceCenter(W / 2, H / 2))
      .force("collide", forceCollide(20))
      .stop();
    for (let i = 0; i < 260; i++) sim.tick();
    for (const n of nodes) {
      n.x = Math.max(26, Math.min(W - 26, n.x ?? 0));
      n.y = Math.max(18, Math.min(H - 18, n.y ?? 0));
    }
    setLayout({ nodes, links: links.map((l) => ({ s: l.source as unknown as N, t: l.target as unknown as N, w: l.w })) });
  }, [key, data]);

  if (!layout) return <div className="graph-box" style={{ height: H }} />;
  const near = (id: string) => !hover || id === hover || layout.links.some((l) => (l.s.id === hover && l.t.id === id) || (l.t.id === hover && l.s.id === id));

  return (
    <figure className="graph-box">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Entity neighbourhood used by GraphRAG">
        {layout.links.map((l, i) => (
          <line key={i} x1={l.s.x} y1={l.s.y} x2={l.t.x} y2={l.t.y} className="edge"
            strokeWidth={Math.min(4, 0.6 + Math.log1p(l.w))}
            opacity={hover ? (l.s.id === hover || l.t.id === hover ? 0.9 : 0.06) : 0.35} />
        ))}
        {layout.nodes.map((n) => {
          const r = n.article ? 7 + 6 * n.rel : 3.5 + 4 * n.rel;
          return (
            <g key={n.id} transform={`translate(${n.x},${n.y})`} opacity={near(n.id) ? 1 : 0.2}
              onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)} className="node">
              <circle r={r} className={`${n.article ? "art" : "ent"} ${n.inContext ? "ctx" : ""}`} />
              {n.seed && <circle r={r + 4} className="seed" />}
              {(n.article || n.seed || n.rel > 0.35 || hover === n.id) && (
                <text y={-r - 5} textAnchor="middle">{n.id.length > 22 ? n.id.slice(0, 21) + "…" : n.id}</text>
              )}
            </g>
          );
        })}
      </svg>
      <figcaption>
        <span><i className="lg seed" /> question entity</span>
        <span><i className="lg art" /> company in corpus</span>
        <span><i className="lg ent" /> other entity</span>
        <span>line = mentioned in the same sentence</span>
      </figcaption>
    </figure>
  );
}
