import { useLibraryTheme } from "./library/LibraryTheme";
import { bookAccent, topic } from "../lib/editions";
import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D, { type NodeObject } from "react-force-graph-2d";
import { useNavigate } from "react-router-dom";
import { catalog, type GraphNode } from "../lib/catalog";

type Props = {
  group: string;
  selectedId: string;
  onSelect: (node: GraphNode) => void;
};
type Point = NodeObject<GraphNode>;
export function ForceGraphPanel({ group, selectedId, onSelect }: Props) {
  const navigate = useNavigate();
  const { theme } = useLibraryTheme();
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const ro = new ResizeObserver(([e]) =>
      setSize({ width: e.contentRect.width, height: e.contentRect.height }),
    );
    ro.observe(ref.current!);
    return () => ro.disconnect();
  }, []);
  const compact = size.width < 540;
  const data = useMemo(() => {
    const books = catalog.books.filter((b) => topic(b) === group);
    const nodes: Point[] = [
      { id: "hub", label: group, val: 20, category: "hub", fx: 0, fy: 0 },
    ];
    // Space the two branches deterministically. The user can still drag any node.
    books.forEach((b, i) => {
      const side = i % 2 ? 1 : -1;
      const count =
        side === 1 ? Math.floor(books.length / 2) : Math.ceil(books.length / 2);
      const row = Math.floor(i / 2) - (count - 1) / 2;
      const y = compact
        ? side * (67 + Math.floor(i / 4) * 62)
        : row * Math.min(100, (size.height - 104) / Math.max(1, count - 1));
      const x = compact
        ? (Math.floor(i / 2) % 2 ? 1 : -1) * size.width * 0.24
        : side * size.width * (0.326 - 0.027 * Math.abs(row));
      nodes.push({
        id: b.id,
        bookId: b.id,
        label: b.short,
        val: 12,
        category: group,
        fx: x,
        fy: y,
      });
    });
    return {
      nodes,
      links: books.map((b) => ({ source: "hub", target: b.id })),
    };
  }, [size, compact, group]);
  const dark = theme === "dark";
  const width = compact
    ? Math.min(size.width * 0.44, 152)
    : Math.min(size.width * 0.29, 196);
  const box = (n: Point, ctx: CanvasRenderingContext2D) => {
    const w = n.bookId ? width : 126;
    ctx.beginPath();
    ctx.roundRect((n.x ?? 0) - w / 2, (n.y ?? 0) - 20, w, 40, 10);
  };
  return (
    <div ref={ref} className="library-force-map">
      {size.width > 0 && (
        <ForceGraph2D<GraphNode>
          key={size.width}
          width={size.width}
          height={size.height}
          graphData={data}
          minZoom={1}
          maxZoom={1}
          enableZoomInteraction={false}
          enablePanInteraction={false}
          cooldownTicks={1}
          enableNodeDrag
          linkColor={() => (dark ? "#497469" : "#9bc8bc")}
          linkWidth={1.4}
          linkCurvature={0.08}
          nodeCanvasObject={(n, ctx) => {
            const active = n.id === selectedId;
            const x = n.x ?? 0,
              y = n.y ?? 0;
            box(n, ctx);
            ctx.fillStyle = n.bookId ? (dark ? "#21332f" : "#fff") : "#08685f";
            ctx.fill();
            ctx.strokeStyle = active ? "#159885" : dark ? "#445e54" : "#cadeda";
            ctx.lineWidth = active ? 2 : 1;
            ctx.stroke();
            if (n.bookId) {
              ctx.beginPath();
              ctx.arc(x - width / 2 + 14, y, 4, 0, 2 * Math.PI);
              ctx.fillStyle = bookAccent(n.id);
              ctx.fill();
            }
            ctx.fillStyle = dark || !n.bookId ? "white" : "#15282c";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.font = "600 14px sans-serif";
            ctx.fillText(
              n.label,
              x + (n.bookId ? 6 : 0),
              y,
              n.bookId ? width - 34 : 110,
            );
          }}
          nodePointerAreaPaint={(n, color, ctx) => {
            box(n, ctx);
            ctx.fillStyle = color;
            ctx.fill();
          }}
          onNodeClick={(n) => {
            if (n.bookId) navigate("/books/" + n.bookId);
          }}
          onNodeHover={(n) => {
            if (n?.bookId) onSelect(n);
          }}
        />
      )}
    </div>
  );
}
