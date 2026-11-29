import { lazy, Suspense, useState } from "react";
import { Link } from "react-router-dom";
import { catalog, totalChapters } from "../lib/catalog";
import { BookCard } from "../components/library/BookCard";
import { Icon } from "../components/library/Icons";
const ForceGraphPanel = lazy(() =>
  import("../components/ForceGraphPanel").then((module) => ({
    default: module.ForceGraphPanel,
  })),
);
import type { GraphNode } from "../lib/catalog";
export function ControlRoom() {
  const [showMap, setShowMap] = useState(false),
    [selected, setSelected] = useState<GraphNode | null>(null);
  return (
    <div className="home-page">
      <section className="library-hero">
        <div className="hero-copy">
          <div className="eyebrow">
            <span className="eyebrow-rule" />A FIELD GUIDE TO AI INFERENCE
          </div>
          <h1>
            读懂推理，
            <br />
            看见它如何运行。
          </h1>
          <p>
            从 GPU 架构到大模型服务，把系统阅读、交互实验与工程实践连接起来。
          </p>
          <div className="hero-actions">
            <Link to="/books" className="button button-primary">
              <Icon name="book" size={18} />
              开始阅读
            </Link>
            <Link to="/lab" className="button button-secondary">
              <Icon name="lab" size={18} />
              探索可视化
            </Link>
          </div>
          <div className="hero-stats">
            <div>
              <strong>
                {catalog.books.length.toString().padStart(2, "0")}
              </strong>
              <span>本精选学习资料</span>
            </div>
            <div>
              <strong>{totalChapters()}</strong>
              <span>章节与知识词条</span>
            </div>
            <div>
              <strong>{catalog.labs.length}</strong>
              <span>配套可视化讲解</span>
            </div>
          </div>
        </div>
        <div className="hero-visual">
          <div className="visual-topline">
            <span>FROM SILICON TO SYSTEMS</span>
            <Icon name="chip" size={17} />
          </div>
          <div className="inference-stack">
            <Link
              to="/gpu?topic=streaming-multiprocessor"
              className="stack-row"
            >
              <span className="stack-icon">
                <Icon name="chip" size={24} />
              </span>
              <div>
                <small>HARDWARE</small>
                <b>理解 GPU 如何工作</b>
              </div>
              <span className="stack-tag">SM · WARP · MEMORY</span>
            </Link>
            <div className="stack-connector" />
            <Link to="/books/llm-notes" className="stack-row">
              <span className="stack-icon">
                <Icon name="layers" size={24} />
              </span>
              <div>
                <small>MODELS & KERNELS</small>
                <b>看见计算与数据流动</b>
              </div>
              <span className="stack-tag">ATTENTION · KV CACHE</span>
            </Link>
            <div className="stack-connector" />
            <Link to="/books/kiely" className="stack-row">
              <span className="stack-icon">
                <Icon name="code" size={24} />
              </span>
              <div>
                <small>PRODUCTION</small>
                <b>走向真实的推理系统</b>
              </div>
              <span className="stack-tag">SERVING · PROFILING</span>
            </Link>
          </div>
          <div className="visual-bottomline">
            <span>从底层机制，建立系统视角。</span>
            <span className="visual-coordinate">GPU / LLM / INFRA</span>
          </div>
        </div>
      </section>
      <section className="library-shelf">
        <div className="section-heading">
          <div>
            <div className="eyebrow">YOUR LEARNING SHELF</div>
            <h2>一座书架，系统地学。</h2>
            <p>每本资料都有独立目录，按自己的节奏深入。</p>
          </div>
          <Link to="/books" className="text-link">
            浏览全部 {catalog.books.length} 本<Icon name="grid" size={16} />
          </Link>
        </div>
        <div className="book-card-grid">
          {catalog.books.map((book) => (
            <BookCard key={book.id} book={book} />
          ))}
        </div>
      </section>
      <section className="gpu-feature">
        <div className="gpu-feature-art" aria-hidden="true">
          <div className="feature-chip">
            <Icon name="chip" size={58} />
            <span>GPU</span>
          </div>
          <span className="chip-line line-a" />
          <span className="chip-line line-b" />
          <span className="chip-line line-c" />
          <span className="feature-memory">MEMORY</span>
          <span className="feature-warp">WARP 0 · 1 · 2 · 3</span>
        </div>
        <div>
          <div className="eyebrow">LEARN BY EXPLORING</div>
          <h2>不只读概念，亲手让它运行。</h2>
          <p>
            在 GPU
            交互工作台中调整参数、单步执行，看懂线程调度、内存访问与性能瓶颈。
          </p>
          <div className="feature-tags">
            <span>85 篇完整词条</span>
            <span>12 个核心交互实验</span>
            <span>第一性原理讲解</span>
          </div>
          <Link to="/gpu" className="button button-primary">
            <Icon name="chip" size={18} />
            进入 GPU 工作台
          </Link>
        </div>
      </section>
      <section className="library-map">
        <button
          className="map-toggle"
          aria-expanded={showMap}
          onClick={() => setShowMap((v) => !v)}
        >
          <span className="map-toggle-icon">
            <Icon name="map" size={23} />
          </span>
          <span>
            <b>换个角度，看看知识之间的联系</b>
            <small>书籍、实验与学习方向的交互式地图</small>
          </span>
          <Icon name={showMap ? "close" : "grid"} size={19} />
        </button>
        {showMap && (
          <div className="map-content">
            <Suspense
              fallback={<div className="library-empty">正在载入知识地图…</div>}
            >
              <ForceGraphPanel
                selectedId={selected?.id ?? null}
                onSelect={setSelected}
              />
            </Suspense>
            <div className="map-detail">
              <b>{selected?.label ?? "选择一个节点"}</b>
              <p>
                {selected?.desc ??
                  "拖动节点探索关系，点击书籍或实验节点进入对应内容。"}
              </p>
              {selected?.bookId && (
                <Link to={`/books/${selected.bookId}`} className="text-link">
                  打开本书目录
                </Link>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
