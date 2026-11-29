import { useMemo, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import { getBook } from "../lib/catalog";
import { readerPath } from "../lib/paths";
import { BookCover, bookStyle } from "../components/library/BookCard";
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
  const root =
    book.format === "interactive"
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
        全部书籍
      </Link>
      <div className="book-toc-layout">
        <aside className="book-about">
          <BookCover book={book} large />
          <div className="book-about-meta">
            <span className="eyebrow">
              {book.format === "interactive"
                ? "INTERACTIVE KNOWLEDGE BASE"
                : "READ AT YOUR OWN PACE"}
            </span>
            <h1>{book.title}</h1>
            <p className="book-author">{book.author}</p>
            <div className="book-about-badges">
              <span>
                {book.chapters.length}{" "}
                {book.format === "interactive" ? "个词条" : "个章节"}
              </span>
              <span>中文阅读</span>
            </div>
            <p className="book-description">{book.summary}</p>
            <Link to={root} className="button button-primary">
              <Icon name="book" size={17} />
              {book.format === "interactive" ? "进入交互工作台" : "打开全书"}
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
              <span className="eyebrow">TABLE OF CONTENTS</span>
              <h2>
                {book.format === "interactive"
                  ? "探索每个概念"
                  : "从这里，开始阅读。"}
              </h2>
            </div>
            <span>
              {book.chapters.length}{" "}
              {book.format === "interactive" ? "词条" : "章节"}
            </span>
          </div>
          <label className="library-search chapter-search">
            <Icon name="search" size={18} />
            <input
              aria-label="搜索本书章节"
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
