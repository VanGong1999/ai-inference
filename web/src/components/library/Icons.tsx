import type { CSSProperties } from "react";
const paths: Record<string, string> = {
  bookmark: "M6 4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17l-6-4-6 4Z",
  list: "M8 5h13M8 12h13M8 19h13M3 5h.4M3 12h.4M3 19h.4",
  down: "m6 9 6 6 6-6",
  sort: "M4 6h16M4 12h11M4 18h6",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  book: "M12 6C9 4 6 4 2 4v15c4 0 7 0 10 2 3-2 6-2 10-2V4c-4 0-7 0-10 2Zm0 0v15",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  chip: "M7 7h10v10H7zM9 2v5m6-5v5M9 17v5m6-5v5M2 9h5m-5 6h5M17 9h5m-5 6h5",
  lab: "M9 3h6m-5 0v6L4 19a1.3 1.3 0 0 0 1 2h14a1.3 1.3 0 0 0 1-2L14 9V3M8 14h8",
  search: "m20 20-4.5-4.5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z",
  chevron: "m9 5 7 7-7 7",
  back: "m14 5-7 7 7 7",
  menu: "M4 6h16M4 12h16M4 18h16",
  sun: "M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
  moon: "M20 14a8.5 8.5 0 0 1-10-10 8.5 8.5 0 1 0 10 10Z",
  external:
    "M14 3h7v7m0-7L10 14M10 3H4a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h16a1 1 0 0 0 1-1v-6",
  code: "m8 6-6 6 6 6m8-12 6 6-6 6m-3-15-2 18",
  layers: "m12 2 10 5-10 5L2 7l10-5Zm-10 10 10 5 10-5M2 17l10 5 10-5",
  close: "m6 6 12 12M6 18 18 6",
  check: "m5 12 4 4L19 6",
  width: "M3 5v14M21 5v14M7 12h10m-7-3-3 3 3 3m4-6 3 3-3 3",
  github:
    "M9 19c-4.3 1.3-4.3-2.1-6-2.5M15 22v-3.3c0-1 .1-1.4-.5-2 3.2-.4 6.5-1.6 6.5-7.1A5.5 5.5 0 0 0 19.5 6a5 5 0 0 0-.1-3.6S18.2 2 15 3.8a12 12 0 0 0-6 0C5.8 2 4.6 2.4 4.6 2.4A5 5 0 0 0 4.5 6 5.5 5.5 0 0 0 3 9.6c0 5.5 3.3 6.7 6.5 7.1-.6.6-.6 1.3-.5 2V22",
  map: "M9 3 3 6v15l6-3 6 3 6-3V3l-6 3-6-3Zm0 0v15m6-12v15",
};
export function Icon({
  name,
  size = 20,
  style,
}: {
  name: string;
  size?: number;
  style?: CSSProperties;
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={style}
    >
      <path d={paths[name] ?? paths.book} />
    </svg>
  );
}
