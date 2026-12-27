import type { CSSProperties } from "react";
import { Link } from "react-router-dom";
import type { Book } from "../../lib/catalog";
import { Icon } from "./Icons";
const palettes: Record<string, [string, string, string]> = {
  vizuara: ["#237366", "#e3eee9", "#194f47"],
  kiely: ["#6867a0", "#ecebf5", "#484773"],
  "llm-notes": ["#b08137", "#f4eedf", "#79591f"],
  modelplane: ["#477b98", "#e8eff3", "#305970"],
  "small-llms-2026-zh": ["#94705f", "#f2e9e3", "#684d42"],
  "cuda-programming-guide-zh": ["#6d8552", "#ecf0e4", "#4b6137"],
  "cuda-programming-course": ["#2a6f97", "#e3f2fb", "#15516f"],
  "mxmaca-training": ["#2a9d8f", "#e5f5f2", "#17665c"],
  "fsdl-2022": ["#32755d", "#e5f3ee", "#215540"],
  "hung-yi-lee-drl": ["#7556aa", "#f1ebff", "#503786"],
  "hung-yi-lee-ml-next": ["#306c9c", "#e9f3fc", "#244a70"],
  "hung-yi-lee-diffusion": ["#aa5d3c", "#fff0e9", "#763d2b"],
  "hung-yi-lee-speed-up": ["#8b5cf6", "#f1ebff", "#5b21b6"],
  "stanford-mlsys-88": ["#a85f49", "#faece7", "#783d2e"],
  "pytorch101-course": ["#ee4c2c", "#fff0ec", "#a52e1e"],
  "vllm-class-notes": ["#6e56cf", "#f0edff", "#4a3b9a"],
  "vllm-office-hours": ["#14b8a6", "#e4f8f5", "#0f766e"],
  "moon-uncle-notes": ["#e07a5f", "#fff0eb", "#a84e38"],
  "build-reasoning-model": ["#3a86ff", "#eaf2ff", "#2457a6"],
  "cs336-course": ["#2f80ed", "#edf4ff", "#1f57a8"],
  "gpu-glossary": ["#476b61", "#e6eee9", "#274e43"],
};
export const bookAccent = (id: string) => (palettes[id] ?? palettes.vizuara)[0];
export function bookStyle(id: string): CSSProperties {
  const [accent, tint, ink] = palettes[id] ?? palettes.vizuara;
  return {
    "--book-accent": accent,
    "--book-tint": tint,
    "--book-ink": ink,
  } as CSSProperties;
}
export function BookCover({
  book,
  large = false,
}: {
  book: Book;
  large?: boolean;
}) {
  return (
    <div
      className={`book-cover ${large ? "large" : ""}`}
      style={bookStyle(book.id)}
      aria-hidden="true"
    >
      <div className="book-spine" />
      <span className="cover-kicker">
        INFERENCE
        <br />
        FIELD NOTES
      </span>
      <strong>{book.short}</strong>
      <svg viewBox="0 0 160 95" className="cover-drawing">
        <g fill="none" stroke="currentColor" strokeWidth="1">
          <path d="M18 70 50 23 87 65 140 20M18 70l69-5 53-45M50 23l90-3M50 23l37 42" />
          <circle cx="18" cy="70" r="8" />
          <circle cx="50" cy="23" r="10" />
          <circle cx="87" cy="65" r="13" />
          <circle cx="140" cy="20" r="7" />
        </g>
      </svg>
      <span className="cover-footer">
        {book.format === "interactive" ? "INTERACTIVE EDITION" : "中文学习版"}
      </span>
    </div>
  );
}
export function BookCard({ book }: { book: Book }) {
  return (
    <Link
      className="library-book-card"
      style={bookStyle(book.id)}
      to={`/books/${book.id}`}
    >
      <BookCover book={book} />
      <div className="book-card-body">
        <span className="book-card-category">{book.focus}</span>
        <h3>{book.title}</h3>
        <p>{book.summary}</p>
        <div className="book-card-footer">
          <span>
            {book.chapters.length}{" "}
            {book.format === "interactive" ? "个词条" : "个章节"}
          </span>
          <b>
            <Icon name="book" size={14} />
            查看目录
          </b>
        </div>
      </div>
    </Link>
  );
}
