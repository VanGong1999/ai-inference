import { memo } from "react";

// Sample the same surface in two directions so the wire grid follows each ridge.
function point(x: number, z: number) {
  const hill = (a: number, b: number) => Math.exp(-(a * a + b * b));
  const height =
    100 * hill((x - 260) / 108, (z - 0.28) / 0.34) +
    176 * hill((x - 548) / 123, (z - 0.39) / 0.32) +
    102 * hill((x - 850) / 140, (z - 0.43) / 0.45) +
    67 * hill((x - 332) / 152, (z - 0.87) / 0.25) +
    57 * hill((x - 770) / 106, (z - 0.88) / 0.22);
  const y =
    163 +
    239 * z -
    height +
    22 * Math.sin(x / 72 + z * 6.4) +
    13 * Math.cos(x / 54 - z * 4);
  return [x + z * 85 + Math.sin(5 * z) * 25, y];
}
function curve(steps: number, sample: (t: number) => number[]) {
  return (
    "M" +
    Array.from({ length: steps + 1 }, (_, i) =>
      sample(i / steps)
        .map((v) => v.toFixed(1))
        .join(","),
    ).join(" ")
  );
}
const rows = Array.from({ length: 52 }, (_, i) =>
  curve(144, (t) => point(-100 + 1010 * t, i / 51)),
);
const columns = Array.from({ length: 114 }, (_, i) =>
  curve(57, (t) => point(i * 8 - 42, t)),
);
const pins = [
  [250, 0.28, 44],
  [398, 0.58, 78],
  [552, 0.39, 38],
  [699, 0.65, 60],
];

export const Terrain = memo(function Terrain() {
  return (
    <svg
      className="terrain"
      viewBox="0 0 820 324"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <pattern
          id="field"
          width="18"
          height="18"
          patternUnits="userSpaceOnUse"
        >
          <circle cx="2" cy="2" r=".9" fill="currentColor" opacity=".23" />
        </pattern>
        <linearGradient id="slope" x2="0" y2="1">
          <stop stopColor="var(--crest)" />
          <stop offset="1" stopColor="var(--mist)" />
        </linearGradient>
        <linearGradient id="net" x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".95" />
          <stop offset=".76" stopColor="currentColor" stopOpacity=".58" />
          <stop offset="1" stopColor="currentColor" stopOpacity=".12" />
        </linearGradient>
      </defs>
      <path fill="url(#field)" d="M0 0H820V324H0Z" />
      <g fill="none" stroke="currentColor">
        {[
          [131, 66],
          [370, 42],
          [765, 50],
          [60, 152],
          [483, 283],
          [692, 129],
        ].map(([x, y]) => (
          <path key={x} opacity=".52" d={`M${x - 4} ${y}h8m-4 -4v8`} />
        ))}
        {rows.map((d, i) => (
          <path
            key={i}
            d={d + " V430 H-100Z"}
            fill="url(#slope)"
            fillOpacity=".048"
            strokeWidth=".86"
            strokeOpacity=".73"
          />
        ))}
        <path
          d={columns.join(" ")}
          stroke="url(#net)"
          strokeWidth=".65"
          opacity=".73"
        />
        {pins.map(([x, z, h]) => {
          const [cx, cy] = point(x, z);
          return (
            <g key={x} transform={`translate(${cx} ${cy})`}>
              <path d={`M0 0v-${h}`} strokeDasharray="2.5 3" opacity=".72" />
              <circle
                r="8.5"
                fill="currentColor"
                fillOpacity=".12"
                strokeOpacity=".34"
              />
              <circle
                r="4.6"
                fill="currentColor"
                stroke="var(--mist)"
                strokeWidth="1.8"
              />
              <circle cy={-h} r="2.3" fill="currentColor" stroke="none" />
            </g>
          );
        })}
      </g>
    </svg>
  );
});
