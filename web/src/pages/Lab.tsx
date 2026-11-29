import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { catalog } from "../lib/catalog";
import { readerPath } from "../lib/paths";
import { Icon } from "../components/library/Icons";
export function Lab() {
  const [query, setQuery] = useState(""),
    [track, setTrack] = useState("全部");
  const tracks = useMemo(
    () => Array.from(new Set(catalog.labs.map((l) => l.track))),
    [],
  );
  const labs = useMemo(
    () =>
      catalog.labs.filter(
        (l) =>
          (track === "全部" || l.track === track) &&
          `${l.title} ${l.summary} ${l.tags.join(" ")} ${l.track}`
            .toLocaleLowerCase()
            .includes(query.trim().toLocaleLowerCase()),
      ),
    [query, track],
  );
  return (
    <div className="labs-page">
      <div className="page-heading">
        <div className="eyebrow">EXPLORE THE MECHANISMS</div>
        <h1>让抽象的原理，变得可见。</h1>
        <p>
          从 KV Cache 到推理服务，沿着数据流理解系统。{catalog.labs.length}{" "}
          个配套可视化，随时进入探索。
        </p>
      </div>
      <Link to="/gpu" className="lab-feature">
        <span className="lab-feature-icon">
          <Icon name="chip" size={38} />
        </span>
        <div>
          <span className="eyebrow">GPU GLOSSARY LAB</span>
          <h2>走进 GPU 内部，亲手做一次实验。</h2>
          <p>85 篇中文词条 · 12 个核心交互实验 · 参数调节与单步动画</p>
        </div>
        <span className="button button-primary">进入工作台</span>
      </Link>
      <div className="collection-toolbar">
        <div className="filter-tabs lab-track-filters" aria-label="实验主题">
          {["全部", ...tracks].map((t) => (
            <button
              key={t}
              aria-pressed={track === t}
              onClick={() => setTrack(t)}
            >
              {t}
            </button>
          ))}
        </div>
        <label className="library-search">
          <Icon name="search" size={18} />
          <input
            aria-label="搜索实验室"
            placeholder="搜索 FlashAttention、Mamba、量化…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      </div>
      <div className="collection-count">{labs.length} 个可视化讲解</div>
      <div className="lab-card-grid">
        {labs.map((lab, i) => (
          <Link
            key={lab.id}
            to={readerPath({ src: lab.href, kind: lab.kind, title: lab.title })}
            className={`library-lab-card tone-${i % 4}`}
          >
            <div className="lab-card-visual">
              <span className="lab-track-label">{lab.track}</span>
              <svg viewBox="0 0 360 100" aria-hidden="true">
                <g fill="none" stroke="currentColor" strokeWidth="1.25">
                  <rect x="35" y="25" width="66" height="48" rx="7" />
                  <rect x="147" y="25" width="66" height="48" rx="7" />
                  <rect x="260" y="25" width="66" height="48" rx="7" />
                  <path d="M101 49h46m66 0h47" />
                  <circle cx="68" cy="49" r="10" />
                  <path d="M164 40h31m-31 9h31m-31 9h31M275 57l9-15 9 10 15-15" />
                </g>
              </svg>
              <span className="lab-visual-caption">
                INTERACTIVE WALKTHROUGH
              </span>
            </div>
            <div className="lab-card-body">
              <div className="lab-tags">
                {lab.tags.slice(0, 3).map((t) => (
                  <span key={t}>{t}</span>
                ))}
              </div>
              <h3>{lab.title}</h3>
              <p>{lab.summary}</p>
              <span className="lab-card-open">
                <Icon name="lab" size={16} />
                打开可视化讲解
              </span>
            </div>
          </Link>
        ))}
      </div>
      {!labs.length && (
        <div className="library-empty">
          <Icon name="search" size={30} />
          <p>没有匹配的实验，换个关键词试试。</p>
        </div>
      )}
    </div>
  );
}
