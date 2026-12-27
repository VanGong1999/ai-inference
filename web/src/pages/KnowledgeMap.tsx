import { lazy, Suspense, useState } from "react";
import { Link } from "react-router-dom";
import { catalog, type GraphNode } from "../lib/catalog";
import { topic } from "../lib/editions";
import { BookCover } from "../components/library/BookCard";
const ForceGraphPanel = lazy(() =>
  import("../components/ForceGraphPanel").then((m) => ({
    default: m.ForceGraphPanel,
  })),
);
const groups = [...new Set(catalog.books.map(topic))];
export function KnowledgeMap() {
  const [group, setGroup] = useState("推理系统");
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const books = catalog.books.filter((b) => topic(b) === group);
  const book = books.find((b) => b.id === selected?.bookId) ?? books[0];
  return (
    <section className="knowledge-map">
      <div className="page-heading">
        <h1>知识图谱</h1>
        <p>选择一个学习方向，拖动节点整理视图，点击资料名称进入目录。</p>
      </div>
      <div className="filter-tabs" aria-label="学习方向">
        {groups.map((g) => (
          <button
            key={g}
            onClick={() => {
              setGroup(g);
              setSelected(null);
            }}
            aria-pressed={g === group}
          >
            {g}
          </button>
        ))}
      </div>
      <div className="map-content">
        <Suspense
          fallback={<div className="library-empty">正在载入知识图谱…</div>}
        >
          <ForceGraphPanel
            key={group}
            group={group}
            selectedId={book.id}
            onSelect={setSelected}
          />
        </Suspense>
        <div className="map-detail">
          <BookCover book={book} />
          <b>{book.title}</b>
          <p>{book.summary}</p>
          <Link to={"/books/" + book.id} className="button button-primary">
            查看目录
          </Link>
        </div>
      </div>
      <nav className="map-index" aria-label="图谱资料">
        {books.map((b) => (
          <Link to={"/books/" + b.id} key={b.id}>
            {b.short}
          </Link>
        ))}
        <Link to="/lab">全部可视化实验</Link>
      </nav>
    </section>
  );
}
