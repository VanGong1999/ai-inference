import { memo } from "react";
import { Link } from "react-router-dom";
import type { Book } from "../../lib/catalog";
import { Icon } from "./Icons";
import { lastChapter } from "../../lib/reading";
import { useShelf } from "../../lib/shelf";

import { bookStyle, editions, label, topic } from "../../lib/editions";
export function LineArt({ variant }: { variant: number }) {
  return (
    <g stroke="currentColor" fill="none" strokeWidth=".84">
      {Array.from({ length: 25 }, (_, i) => {
        const t = i / 24;
        switch (variant) {
          case 0:
            return (
              <path
                key={i}
                d={`M-8 ${88 + t * 52} C45 ${25 + t * 170} 64 ${146 - t * 57} 123 ${54 + t * 62}`}
              />
            );
          case 1:
            return (
              <path
                key={i}
                d={`M10 ${82 + i * 1.86}l48 -21 48 21 -48 22Z`}
                strokeWidth=".66"
              />
            );
          case 2:
            return (
              <path
                key={i}
                d={`M${-26 + 3 * i} 164 Q${-4 + i * 6} ${60 + i * 1.3} 130 ${62 + 3 * i}`}
                strokeWidth="1.2"
              />
            );
          case 3:
            return (
              <ellipse
                key={i}
                cx="56"
                cy="100"
                rx="48"
                ry="18"
                transform={`rotate(${i * 7.2} 56 100)`}
              />
            );
          case 4:
            return (
              <path
                key={i}
                d={`M${i * 5 - 14} 54v${(i % 6) * 5 + 17}l19 19v46`}
                strokeDasharray={i % 3 === 1 ? "3 2" : undefined}
              />
            );
          default:
            return (
              <path
                key={i}
                d={`M-5 ${66 + 3 * i} Q${36 + i} ${54 + i * 5} 57 ${90 + 1.6 * i} T126 ${47 + i * 3}`}
              />
            );
        }
      })}
    </g>
  );
}
export const BookCover = memo(function BookCover({
  book,
  large = false,
}: {
  book: Book;
  large?: boolean;
}) {
  const [, , words, design] = editions[book.id] ?? [0, "", book.short, 0];
  const lines = words.split("|");
  const fontSize = Math.min(
    21,
    159 / Math.max(...lines.map((word) => word.length)),
  );
  return (
    <div
      className={large ? "jacket large" : "jacket"}
      style={bookStyle(book.id)}
      aria-hidden="true"
    >
      <svg viewBox="0 0 110 150" width="110" height="150">
        <g
          fill="white"
          fontFamily="Arial, sans-serif"
          fontWeight="bold"
          fontSize={fontSize}
          letterSpacing="-.4"
        >
          {lines.map((line, i) => (
            <text x="13" y={12 + (i + 1) * fontSize} key={i}>
              {line}
            </text>
          ))}
        </g>
        <g opacity=".79" color="#fff">
          <LineArt variant={design} />
        </g>
      </svg>
    </div>
  );
});

export function SaveButton({ book }: { book: Book }) {
  const { saved, toggleSave } = useShelf();
  const active = saved.includes(book.id);
  const title = active ? "取消收藏" : "收藏";
  return (
    <button
      className="save"
      onClick={() => toggleSave(book.id)}
      aria-pressed={active}
      aria-label={title + " " + book.title}
      title={title}
    >
      <Icon name="bookmark" size={20} />
    </button>
  );
}

export function BookCard({ book }: { book: Book }) {
  const recent = lastChapter(book);
  return (
    <article className="volume" style={bookStyle(book.id)}>
      <Link to={"/books/" + book.id} title={book.title}>
        <BookCover book={book} />
        <div className="volume-info">
          <span className="topic">{topic(book)}</span>
          <h3>{label(book)}</h3>
          <p>{book.author.split(" · ")[0]}</p>
          <span className="amount">
            <Icon name="book" size={15} />
            {book.chapters.length}{" "}
            {book.format === "interactive" ? "个词条" : "章"}
            {recent && <em>已读至 {recent.no}</em>}
          </span>
        </div>
      </Link>
      <SaveButton book={book} />
    </article>
  );
}
