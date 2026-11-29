import type { ReactNode } from "react";
export type SceneProps = {
  id: string;
  params: Record<string, number>;
  step: number;
  onTopic: (id: string) => void;
  onStep: (step: number) => void;
  onParam: (key: string, value: number) => void;
};
export function Node({
  x,
  y,
  w = 160,
  h = 70,
  title,
  sub,
  tone = "",
  active = false,
  topic,
  onTopic,
  hint,
}: {
  x: number;
  y: number;
  w?: number;
  h?: number;
  title: string;
  sub?: string;
  tone?: string;
  active?: boolean;
  topic?: string;
  onTopic?: (id: string) => void;
  hint?: string;
}) {
  return (
    <g
      transform={`translate(${x} ${y})`}
      className={`gpu-node ${tone} ${active ? "is-active" : ""}`}
      role={topic ? "button" : undefined}
      tabIndex={topic ? 0 : undefined}
      aria-label={topic ? `学习 ${title}` : undefined}
      data-topic={topic}
      data-hint={hint ?? `${title}：${sub ?? "点击固定详细解释"}`}
      onClick={() => topic && onTopic?.(topic)}
      onKeyDown={(e) => {
        if (topic && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          onTopic?.(topic);
        }
      }}
    >
      <rect width={w} height={h} rx={9} />
      <text
        x={w / 2}
        y={sub ? h / 2 - 4 : h / 2 + 5}
        textAnchor="middle"
        className="node-title"
      >
        {title}
      </text>
      {sub && (
        <text x={w / 2} y={h / 2 + 17} textAnchor="middle" className="node-sub">
          {sub}
        </text>
      )}
    </g>
  );
}
export function Wire({
  d,
  label,
  x,
  y,
  active = false,
  tone = "blue",
  hint = "数据或控制关系；方向由箭头表示",
}: {
  d: string;
  label?: string;
  x?: number;
  y?: number;
  active?: boolean;
  tone?: string;
  hint?: string;
}) {
  return (
    <g
      className={`gpu-wire ${tone} ${active ? "is-active" : ""}`}
      data-hint={hint}
    >
      <path d={d} markerEnd="url(#gpu-arrow)" />
      <path d={d} className="wire-hit" />
      {label && (
        <text x={x} y={y} className="wire-label">
          {label}
        </text>
      )}
    </g>
  );
}
export function Svg({
  children,
  label,
}: {
  children: ReactNode;
  label: string;
}) {
  return (
    <svg
      viewBox="0 0 900 520"
      className="gpu-svg"
      role="group"
      aria-label={label}
    >
      <defs>
        <pattern
          id="gpu-dots"
          width="20"
          height="20"
          patternUnits="userSpaceOnUse"
        >
          <circle cx="1" cy="1" r=".8" fill="currentColor" opacity=".12" />
        </pattern>
        <marker
          id="gpu-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill="context-stroke" />
        </marker>
      </defs>
      <rect width="900" height="520" fill="url(#gpu-dots)" />
      {children}
    </svg>
  );
}
export function Caption({
  x = 40,
  y = 40,
  children,
}: {
  x?: number;
  y?: number;
  children: ReactNode;
}) {
  return (
    <text x={x} y={y} className="scene-caption">
      {children}
    </text>
  );
}
export function Metrics({
  items,
}: {
  items: {
    label: string;
    value: string | number;
    hint: string;
    tone?: string;
  }[];
}) {
  return (
    <div className="gpu-metrics">
      {items.map((m) => (
        <div
          key={m.label}
          className={m.tone ?? ""}
          tabIndex={0}
          data-hint={m.hint}
        >
          <span>{m.label}</span>
          <strong>{m.value}</strong>
        </div>
      ))}
    </div>
  );
}
