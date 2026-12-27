import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { catalog } from "../lib/catalog";
import { readerPath } from "../lib/paths";
import { LineArt } from "../components/library/BookCard";
import { Icon } from "../components/library/Icons";
const groups: Record<string, string> = {
  "lab-dna": "基础",
  "lab-fft": "基础",
  "lab-chip": "硬件",
  "lab-roofline": "硬件",
  "lab-receptive": "注意力",
  "lab-retrain": "注意力",
  "lab-deepseek-sparse": "注意力",
  "lab-mamba-sel": "Mamba",
  "lab-mamba-arch": "Mamba",
  "lab-radix": "KV Cache",
  "lab-eviction": "KV Cache",
  "lab-deepseek-v4": "KV Cache",
};
const experiments = catalog.labs.map((lab, i) => ({
  ...lab,
  track: groups[lab.id] ?? lab.track,
  art: i % 6,
}));
export function Lab() {
  const [query, setQuery] = useState(""),
    [track, setTrack] = useState("全部");
  const tracks = useMemo(
    () => Array.from(new Set(experiments.map((l) => l.track))),
    [],
  );
  const labs = useMemo(
    () =>
      experiments.filter(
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
        <h1>可视化实验</h1>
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
          <h2>GPU 图解工作台</h2>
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
            placeholder="搜索实验名称或关键词"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {query && (
            <button aria-label="清空搜索" onClick={() => setQuery("")}>
              <Icon name="close" size={18} />
            </button>
          )}
        </label>
      </div>
      <div className="collection-count">{labs.length} 个可视化讲解</div>
      <div className="lab-card-grid">
        {labs.map((lab) => (
          <Link
            key={lab.id}
            to={readerPath({ src: lab.href, kind: lab.kind, title: lab.title })}
            className={`library-lab-card tone-${lab.art % 4}`}
          >
            <div className="lab-card-visual">
              <span className="lab-track-label">{lab.track}</span>
              <svg viewBox="0 0 200 76" aria-hidden="true">
                <g transform="translate(58 -78) scale(1.3)">
                  <LineArt variant={lab.art} />
                </g>
              </svg>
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
                进入实验 <Icon name="arrow" size={16} />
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
