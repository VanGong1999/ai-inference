import { useMemo, useRef, useState } from "react";
import { byId, documents, groups, semanticEdges } from "./content";
import { Svg } from "./scene";
export function KnowledgeGraph({
  topic,
  onTopic,
}: {
  topic: string;
  onTopic: (id: string) => void;
}) {
  const [filter, setFilter] = useState("all"),
    [hover, setHover] = useState(topic);
  const [moved, setMoved] = useState<Record<string, { x: number; y: number }>>(
    {},
  );
  const dragging = useRef<{
    id: string;
    x: number;
    y: number;
    moved: boolean;
  } | null>(null);
  const nodes = useMemo(
    () =>
      documents
        .filter((d) => filter === "all" || d.group === filter)
        .map((d) => {
          const gi = groups.findIndex((g) => g.id === d.group),
            siblings = documents.filter((x) => x.group === d.group),
            i = siblings.findIndex((x) => x.id === d.id);
          if (filter !== "all") {
            const angle = (2 * Math.PI * i) / siblings.length;
            return {
              ...d,
              x: 450 + Math.cos(angle) * 310,
              y: 260 + Math.sin(angle) * 190,
            };
          }
          const angle =
            -Math.PI / 2 +
            (gi * 2 * Math.PI) / 5 +
            (i / (siblings.length - 1 || 1) - 0.5) * 0.96;
          const radius = i % 2 ? 190 : 231;
          return {
            ...d,
            x: 450 + Math.cos(angle) * radius * 1.55,
            y: 260 + Math.sin(angle) * radius,
          };
        }),
    [filter],
  );
  const placed = nodes.map((n) => ({ ...n, ...moved[n.id] }));
  const position = Object.fromEntries(placed.map((n) => [n.id, n]));
  const focus = hover || topic;
  const edges = [
    ...semanticEdges,
    ...documents.flatMap((d) =>
      d.related.map((to) => ({
        from: d.id,
        to,
        type: "原文关联",
        description: `${d.title}原文链接到${byId[to].title}；不额外假定前置依赖关系`,
      })),
    ),
  ].filter((e) => position[e.from] && position[e.to]);
  const related = new Set(
    edges
      .filter((e) => e.from === focus || e.to === focus)
      .flatMap((e) => [e.from, e.to]),
  );
  const chosen = edges
    .filter((e) => e.from === focus || e.to === focus)
    .filter(
      (e, i, a) => a.findIndex((x) => x.from === e.from && x.to === e.to) === i,
    );
  return (
    <div className="knowledge-graph">
      <div className="gpu-presets">
        {[{ id: "all", title: "全部 85 篇" }, ...groups].map((g) => (
          <button
            key={g.id}
            aria-pressed={filter === g.id}
            onClick={() => setFilter(g.id)}
          >
            {g.title}
          </button>
        ))}
      </div>
      <Svg label="全部 GPU 知识概念的真实文档关联和类型化语义关系图">
        {edges.map((e, i) => {
          const a = position[e.from],
            b = position[e.to],
            active = e.from === focus || e.to === focus;
          return (
            <g key={i} data-hint={`${e.type}：${e.description}`}>
              <path
                d={`M${a.x} ${a.y}L${b.x} ${b.y}`}
                className={`graph-edge ${active ? "active" : ""}`}
                markerEnd={active ? "url(#gpu-arrow)" : undefined}
              />
              <path d={`M${a.x} ${a.y}L${b.x} ${b.y}`} className="wire-hit" />
            </g>
          );
        })}
        <text x={450} y={251} textAnchor="middle" className="graph-center">
          GPU
        </text>
        <text x={450} y={276} textAnchor="middle" className="chart-tick">
          {nodes.length} concepts
        </text>
        {placed.map((n) => (
          <g
            key={n.id}
            transform={`translate(${n.x} ${n.y})`}
            role="button"
            tabIndex={0}
            aria-label={`学习 ${n.title}`}
            data-topic={n.id}
            onMouseEnter={() => setHover(n.id)}
            onFocus={() => setHover(n.id)}
            onPointerDown={(e) => {
              e.stopPropagation();
              dragging.current = {
                id: n.id,
                x: e.clientX,
                y: e.clientY,
                moved: false,
              };
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              const drag = dragging.current;
              if (!drag || drag.id !== n.id) return;
              if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 4)
                return;
              const matrix = e.currentTarget.ownerSVGElement?.getScreenCTM();
              if (!matrix) return;
              drag.moved = true;
              const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(
                matrix.inverse(),
              );
              setMoved((prev) => ({
                ...prev,
                [n.id]: {
                  x: Math.max(25, Math.min(875, point.x)),
                  y: Math.max(25, Math.min(495, point.y)),
                },
              }));
            }}
            onPointerUp={(e) => {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }}
            onPointerCancel={() => {
              dragging.current = null;
            }}
            onClick={() => {
              if (!dragging.current?.moved) onTopic(n.id);
              dragging.current = null;
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") onTopic(n.id);
            }}
            className={`graph-node group-${n.group} ${n.id === focus ? "selected" : ""} ${related.has(n.id) ? "related" : ""}`}
          >
            <circle r={n.id === focus ? 10 : 6} />
            <text
              x={n.x < 450 ? -13 : 13}
              y={5}
              textAnchor={n.x < 450 ? "end" : "start"}
              className={
                n.id === focus || related.has(n.id)
                  ? "graph-label show"
                  : "graph-label"
              }
            >
              {n.title.length > 15 ? n.title.slice(0, 15) + "…" : n.title}
            </text>
          </g>
        ))}
      </Svg>
      <div className="graph-relations">
        <h3>{byId[focus]?.title} · 直接关系</h3>
        {chosen.slice(0, 12).map((e, i) => (
          <button
            key={i}
            onClick={() => onTopic(e.from === focus ? e.to : e.from)}
          >
            <span>{e.type}</span>
            <b>{byId[e.from === focus ? e.to : e.from].title}</b>
            <small>{e.description}</small>
          </button>
        ))}
        {!chosen.length && (
          <p>当前分类下没有直接相邻节点；选择全部知识查看跨领域联系。</p>
        )}
      </div>
    </div>
  );
}
