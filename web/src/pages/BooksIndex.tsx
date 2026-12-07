import { useMemo, useState } from "react";
import { catalog } from "../lib/catalog";
import { BookCard } from "../components/library/BookCard";
import { Icon } from "../components/library/Icons";
export function BooksIndex() {
  const [query, setQuery] = useState(""),
    [format, setFormat] = useState("all");
  const books = useMemo(
    () =>
      catalog.books.filter(
        (b) =>
          (format === "all" ||
            (format === "interactive"
              ? b.format === "interactive"
              : format === "hung-yi-lee"
                ? b.id.startsWith("hung-yi-lee-")
                : b.format !== "interactive")) &&
          `${b.title} ${b.author} ${b.focus} ${b.summary}`
            .toLocaleLowerCase()
            .includes(query.trim().toLocaleLowerCase()),
      ),
    [query, format],
  );
  return (
    <div className="books-page">
      <div className="page-heading">
        <div className="eyebrow">THE COMPLETE COLLECTION</div>
        <h1>找到你的下一本。</h1>
        <p>
          从硬件原理到生产实践，{catalog.books.length}{" "}
          本资料，各自独立、彼此相连。
        </p>
      </div>
      <div className="collection-toolbar">
        <div className="filter-tabs" aria-label="书籍类型">
          {[
            ["all", "全部资料"],
            ["books", "书籍与指南"],
            ["hung-yi-lee", "李宏毅课程"],
            ["interactive", "交互图解"],
          ].map(([id, title]) => (
            <button
              key={id}
              aria-pressed={format === id}
              onClick={() => setFormat(id)}
            >
              {title}
            </button>
          ))}
        </div>
        <label className="library-search">
          <Icon name="search" size={18} />
          <input
            aria-label="搜索书籍"
            placeholder="搜索书名、作者或学习方向"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {query && (
            <button onClick={() => setQuery("")} aria-label="清空书籍搜索">
              <Icon name="close" size={15} />
            </button>
          )}
        </label>
      </div>
      <div className="collection-count">
        {query
          ? `找到 ${books.length} 本相关资料`
          : `共 ${books.length} 本学习资料`}
      </div>
      <div className="book-card-grid">
        {books.map((b) => (
          <BookCard key={b.id} book={b} />
        ))}
      </div>
      {!books.length && (
        <div className="library-empty">
          <Icon name="search" size={32} />
          <h2>换个关键词试试</h2>
          <p>可以搜索 GPU、CUDA、推理、生产，或作者名字。</p>
          <button
            className="button button-secondary"
            onClick={() => {
              setQuery("");
              setFormat("all");
            }}
          >
            查看全部资料
          </button>
        </div>
      )}
    </div>
  );
}
