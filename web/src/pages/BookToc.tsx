import { useMemo, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import { getBook } from "../lib/catalog";
import { readerPath } from "../lib/paths";
import { lastChapter } from "../lib/reading";
import { bookStyle, topic } from "../lib/editions";
import { BookCover, SaveButton } from "../components/library/BookCard";
import { Icon } from "../components/library/Icons";
export function BookToc() {
  const { bookId = "" } = useParams(),
    book = getBook(bookId),
    [query, setQuery] = useState("");
  const chapters = useMemo(
    () =>
      book?.chapters.filter((c) =>
        `${c.no} ${c.title} ${c.summary}`
          .toLocaleLowerCase()
          .includes(query.trim().toLocaleLowerCase()),
      ) ?? [],
    [book, query],
  );
  if (!book) return <Navigate to="/books" replace />;
  const recent = lastChapter(book);
  const root =
    book.format === "interactive" || book.format === "external"
      ? book.rootHref
      : readerPath({
          src: book.rootHref,
          kind: book.format === "html" ? "html" : "md",
          title: book.title,
        });
  return (
    <div className="book-toc-page" style={bookStyle(book.id)}>
      <Link to="/books" className="breadcrumb-link">
        <Icon name="back" size={15} />
        全部资料
      </Link>
      <div className="book-toc-layout">
        <aside className="book-about">
          <BookCover book={book} large />
          <div className="book-about-meta">
            <div className="toc-type">
              <span className="topic">{topic(book)}</span>
              <SaveButton book={book} />
            </div>
            <h1>{book.title}</h1>
            <p className="book-author">{book.author}</p>
            <div className="book-about-badges">
              <span>
                {book.chapters.length}{" "}
                {book.format === "interactive" ? "个词条" : "个章节"}
              </span>
              <span>
                {book.format === "external" ? "独立课程站 ↗" : "中文阅读"}
              </span>
            </div>
            <p className="book-description">{book.summary}</p>
            <Link
              to={
                recent
                  ? recent.kind === "route"
                    ? recent.href
                    : readerPath({
                        src: recent.href,
                        kind: recent.kind,
                        title: recent.title,
                      })
                  : root
              }
              className="button button-primary"
            >
              <Icon name="book" size={17} />
              {book.format === "interactive"
                ? "进入交互工作台"
                : recent
                  ? "继续阅读 · " + recent.no
                  : book.format === "external"
                    ? "进入独立课程站 ↗"
                    : "开始阅读"}
            </Link>
            <p className="book-focus">
              <Icon name="layers" size={15} />
              {book.focus}
            </p>
          </div>
        </aside>
        <section className="chapter-collection">
          <div className="chapter-collection-heading">
            <div>
              <h2>{book.format === "interactive" ? "词条目录" : "章节目录"}</h2>
            </div>
            <span>
              {chapters.length}{" "}
              {book.format === "interactive" ? "词条" : "章节"}
            </span>
          </div>
          <label className="library-search chapter-search">
            <Icon name="search" size={18} />
            <input
              aria-label="搜索章节"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                book.format === "interactive"
                  ? "搜索 SM、Warp、Tensor Core…"
                  : "搜索章节名称或关键词…"
              }
            />
          </label>
          <ol className="chapter-list">
            {chapters.map((ch) => (
              <li key={ch.id}>
                <Link
                  to={
                    ch.kind === "route"
                      ? ch.href
                      : readerPath({
                          src: ch.href,
                          kind: ch.kind,
                          title: `${ch.no} · ${ch.title}`,
                        })
                  }
                >
                  <span className="chapter-number">{ch.no}</span>
                  <div>
                    <h3>{ch.title}</h3>
                    <p>{ch.summary}</p>
                  </div>
                  <span className="chapter-open">
                    <Icon name="book" size={17} />
                    <span>阅读</span>
                  </span>
                </Link>
              </li>
            ))}
          </ol>
          {!chapters.length && (
            <div className="library-empty">
              <p>没有找到相关章节，请试试更短的关键词。</p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
