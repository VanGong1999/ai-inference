import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent, FocusEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { byId, documents, groups, prerequisites } from "../gpu/content";
import { defaults, experimentById, experiments } from "../gpu/experiments";
import { extensions } from "../gpu/extensions";
import { Formula, Markdown } from "../gpu/Markdown";
import { KnowledgeGraph } from "../gpu/KnowledgeGraph";
import { Visualizations } from "../gpu/Visualizations";
import { schedule, schedulerFrameForCode } from "../gpu/models";
import { staticUrl } from "../lib/paths";
import { usePrefersReducedMotion } from "../hooks/usePrefersReducedMotion";
import "../gpu/gpu.css";

type Progress = { bookmarks: string[]; completed: string[]; recent: string[] };
function readProgress(): Progress {
  try {
    const d = JSON.parse(
      localStorage.getItem("gpu-glossary-progress-v1") ?? "null",
    );
    const valid = (a: unknown) =>
      Array.isArray(a)
        ? a.filter((x): x is string => typeof x === "string" && !!byId[x])
        : [];
    return {
      bookmarks: valid(d?.bookmarks),
      completed: valid(d?.completed),
      recent: valid(d?.recent),
    };
  } catch {
    return { bookmarks: [], completed: [], recent: [] };
  }
}
const formulaFor: Record<string, string> = {
  roofline: "P \\leq \\min(P_{peak},B\\times I),\\quad I=F/Q",
  occupancy: "O=\\frac{B_{active}\\cdot\\lceil T/32\\rceil}{W_{max}}",
  banks: "bank=\\left\\lfloor addr/4\\right\\rfloor\\bmod 32",
  coalescing: "sector=\\left\\lfloor addr/32\\right\\rfloor",
  tensor: "C_{ij}=\\sum_{k=0}^{K-1}A_{ik}B_{kj}",
  scheduling: "L=\\lambda W",
};
export default function GpuGlossary() {
  const [search, setSearch] = useSearchParams();
  const topic = byId[search.get("topic") ?? ""]
    ? search.get("topic")!
    : "streaming-multiprocessor";
  const doc = byId[topic],
    mode = search.get("view") ?? "lab";
  const ext =
    extensions.find((e) => e.id === search.get("extension")) ?? extensions[0];
  const sceneId =
    mode === "infra"
      ? ext.experiment
      : experimentById[search.get("lab") ?? ""]
        ? search.get("lab")!
        : doc.experiment;
  const experiment = experimentById[sceneId] ?? experiments[0];
  const [parameterSets, setParameterSets] = useState<
    Record<string, Record<string, number>>
  >({});
  const params = useMemo(
    () => ({ ...defaults(experiment), ...parameterSets[sceneId] }),
    [experiment, parameterSets, sceneId],
  );
  const [manualStage, setManualStage] = useState<{
    frame: number;
    line: number;
  } | null>(null);
  const [frame, setFrame] = useState(0),
    [playing, setPlaying] = useState(false),
    [speed, setSpeed] = useState(1);
  const [progress, setProgress] = useState(readProgress),
    [query, setQuery] = useState(""),
    [navFilter, setNavFilter] = useState("all");
  const [closed, setClosed] = useState<string[]>(["about"]),
    [panel, setPanel] = useState("learn");
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("gpu-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const [mobilePanel, setMobilePanel] = useState("lab"),
    [notice, setNotice] = useState("");
  const [tooltip, setTooltip] = useState<{
    x: number;
    y: number;
    id?: string;
    hint?: string;
  } | null>(null);
  const [zoom, setZoom] = useState(1),
    [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false),
    drag = useRef<{ x: number; y: number; px: number; py: number } | null>(
      null,
    );
  const viewport = useRef<HTMLDivElement>(null),
    lessonScroll = useRef<HTMLDivElement>(null);
  const reduced = usePrefersReducedMotion();
  const scheduler = useMemo(
    () =>
      sceneId === "scheduling"
        ? schedule(params.warps, params.latency, params.compute)
        : null,
    [sceneId, params],
  );
  const frames = scheduler?.cycles ?? experiment.stages.length;
  const currentFrame = Math.min(frame, frames - 1);
  const stageIndex = scheduler
    ? manualStage?.frame === currentFrame
      ? manualStage.line
      : scheduler.events[currentFrame]?.operation === "load"
        ? 1
        : scheduler.events[currentFrame]?.operation === "alu"
          ? 4
          : 3
    : currentFrame;
  const stage =
    experiment.stages[Math.min(stageIndex, experiment.stages.length - 1)];
  const currentLesson = mode === "infra" ? ext : doc;
  const visibleDocs = useMemo(
    () =>
      documents
        .filter((d) => {
          if (navFilter === "bookmarks" && !progress.bookmarks.includes(d.id))
            return false;
          if (navFilter === "recent" && !progress.recent.includes(d.id))
            return false;
          const q = query.trim().toLocaleLowerCase();
          return (
            !q ||
            `${d.title} ${d.english} ${d.intuition} ${d.markdown}`
              .toLocaleLowerCase()
              .includes(q)
          );
        })
        .sort((a, b) =>
          navFilter === "recent"
            ? progress.recent.indexOf(a.id) - progress.recent.indexOf(b.id)
            : 0,
        ),
    [query, navFilter, progress],
  );
  useEffect(() => {
    document.title = `${mode === "infra" ? ext.title : doc.title} · GPU Glossary Lab`;
  }, [doc.title, mode, ext.title]);
  useEffect(() => {
    try {
      localStorage.setItem(
        "gpu-glossary-progress-v1",
        JSON.stringify(progress),
      );
    } catch {
      /* Learning stays available if storage is disabled. */
    }
  }, [progress]);
  useEffect(() => {
    setProgress((p) => ({
      ...p,
      recent: [topic, ...p.recent.filter((id) => id !== topic)].slice(0, 12),
    }));
    lessonScroll.current?.scrollTo(0, 0);
  }, [topic]);
  useEffect(() => {
    try {
      localStorage.setItem("gpu-theme", theme);
    } catch {
      /* Theme still applies for this visit. */
    }
  }, [theme]);
  useEffect(() => {
    setFrame(0);
    setPlaying(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [sceneId, mode]);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(
      () =>
        setFrame((f) => {
          if (f >= frames - 1) {
            setPlaying(false);
            return f;
          }
          return f + 1;
        }),
      Math.max(90, 1000 / speed),
    );
    return () => clearInterval(timer);
  }, [playing, speed, frames]);
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (
        el.closest('input,select,textarea,button,a,[role="button"]') ||
        el.isContentEditable
      )
        return;
      if (e.key === "/") {
        e.preventDefault();
        document.querySelector<HTMLInputElement>(".gpu-search input")?.focus();
        setMobilePanel("nav");
      }
      if (e.code === "Space" && mode !== "graph") {
        e.preventDefault();
        setPlaying((x) => !x);
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        setPlaying(false);
        setFrame((f) => Math.min(frames - 1, f + 1));
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setPlaying(false);
        setFrame((f) => Math.max(0, f - 1));
      }
      if (e.key === "Escape") {
        setTooltip(null);
        setMobilePanel("lab");
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [frames, mode]);
  const setParam = (key: string, value: number) => {
    setManualStage(null);
    setParameterSets((all) => ({
      ...all,
      [sceneId]: { ...all[sceneId], [key]: value },
    }));
    setFrame(0);
    setPlaying(false);
  };
  const openTopic = (id: string, keepScene = false) => {
    if (!byId[id]) return;
    setSearch({ topic: id, ...(keepScene ? { lab: sceneId } : {}) });
    if (!keepScene) {
      setFrame(0);
      setPlaying(false);
    }
    setPanel("learn");
    setTooltip(null);
    setMobilePanel(
      keepScene && window.matchMedia("(max-width: 800px)").matches
        ? "lesson"
        : "lab",
    );
  };
  const chooseLab = (id: string) => {
    setSearch({ topic: experimentById[id].topic, lab: id });
    setPanel("learn");
  };
  const chooseMode = (view: string) => {
    setSearch((prev) => {
      const next = new URLSearchParams(prev);
      view === "lab" ? next.delete("view") : next.set("view", view);
      return next;
    });
    setPlaying(false);
  };
  const toggleList = (key: "bookmarks" | "completed") =>
    setProgress((p) => ({
      ...p,
      [key]: p[key].includes(topic)
        ? p[key].filter((id) => id !== topic)
        : [...p[key], topic],
    }));
  const showTip = (element: Element, x: number, y: number) => {
    const target = element.closest(
      "[data-topic],[data-hint]",
    ) as HTMLElement | null;
    if (!target) {
      setTooltip(null);
      return;
    }
    setTooltip({
      x: Math.min(Math.max(12, x + 14), window.innerWidth - 334),
      y: Math.max(12, Math.min(y + 14, window.innerHeight - 310)),
      id: target.dataset.topic,
      hint: target.dataset.hint,
    });
  };
  const hover = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch") return;
    showTip(e.target as Element, e.clientX, e.clientY);
  };
  const focusTip = (e: FocusEvent<HTMLDivElement>) => {
    const r = e.target.getBoundingClientRect();
    showTip(e.target, r.right, r.top);
  };
  const related = doc.related.map((id) => byId[id]);
  const tooltipDoc = tooltip?.id ? byId[tooltip.id] : undefined;
  const jumpFrame = (n: number) => {
    setManualStage(null);
    setFrame(Math.max(0, Math.min(frames - 1, n)));
    setPlaying(false);
  };
  return (
    <div
      className={`gpu-workspace ${theme === "light" ? "gpu-light" : ""} ${reduced ? "reduced-motion" : ""} ${playing ? "gpu-playing" : "gpu-paused"}`}
      onPointerOver={hover}
      onPointerOut={(e) => {
        if (
          !(e.relatedTarget instanceof Node) ||
          !e.currentTarget.contains(e.relatedTarget)
        )
          setTooltip(null);
      }}
      onFocusCapture={focusTip}
      onBlurCapture={() => setTooltip(null)}
    >
      <header className="gpu-topbar">
        <Link className="gpu-back" to="/">
          AI 推理工程
        </Link>
        <span className="gpu-top-divider" />
        <a
          className="gpu-brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            chooseMode("lab");
          }}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <rect x="5" y="5" width="14" height="14" rx="3" />
            <path d="M9 1V5M15 1V5M9 19V23M15 19V23M1 9H5M1 15H5M19 9H23M19 15H23M9 9H15V15H9Z" />
          </svg>
          <b>
            GPU Glossary<span> / LAB</span>
          </b>
        </a>
        <nav className="gpu-mode-nav" aria-label="工作台视图">
          {[
            ["lab", "交互实验"],
            ["graph", "知识图谱"],
            ["infra", "AI Infra"],
          ].map(([v, l]) => (
            <button
              key={v}
              aria-pressed={mode === v}
              onClick={() => chooseMode(v)}
            >
              {l}
            </button>
          ))}
        </nav>
        <div className="gpu-top-actions">
          <span className="gpu-progress-label">
            {progress.completed.length}
            <small> / 85 已掌握</small>
          </span>
          <button
            aria-label={theme === "dark" ? "切换亮色模式" : "切换暗色模式"}
            title="切换主题"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? "☼" : "☾"}
          </button>
          <a
            href={staticUrl("gpu-glossary/coverage.json")}
            target="_blank"
            rel="noreferrer"
            className="coverage-link"
          >
            覆盖清单
          </a>
        </div>
      </header>
      <div className="gpu-mobile-nav">
        {[
          ["nav", "知识导航"],
          ["lab", "可视化"],
          ["lesson", "知识讲解"],
        ].map(([v, l]) => (
          <button
            key={v}
            aria-pressed={mobilePanel === v}
            onClick={() => setMobilePanel(v)}
          >
            {l}
          </button>
        ))}
      </div>
      <div className={`gpu-body mobile-${mobilePanel}`}>
        <aside className="gpu-sidebar" aria-label="完整知识导航">
          <div className="gpu-sidebar-top">
            <div className="gpu-eyebrow">THE KNOWLEDGE BASE</div>
            <div className="gpu-sidebar-title">
              从概念，走进芯片。<span>85 篇完整词条</span>
            </div>
            <label className="gpu-search">
              <span aria-hidden="true">⌕</span>
              <input
                aria-label="搜索 GPU 中英文知识"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="搜索术语、原理、代码…"
              />
              <kbd>/</kbd>
            </label>
            <div className="gpu-nav-filters">
              {[
                ["all", "全部"],
                ["bookmarks", "收藏"],
                ["recent", "最近"],
              ].map(([v, l]) => (
                <button
                  key={v}
                  aria-pressed={navFilter === v}
                  onClick={() => setNavFilter(v)}
                >
                  {l}
                </button>
              ))}
            </div>
            <div className="learning-progress">
              <span
                style={{ width: `${(progress.completed.length / 85) * 100}%` }}
              />
            </div>
          </div>
          <div className="gpu-knowledge-tree">
            {groups.map((group, gi) => {
              const children = visibleDocs.filter((d) => d.group === group.id),
                collapsed =
                  closed.includes(group.id) && !query && navFilter === "all";
              if (!children.length) return null;
              return (
                <section key={group.id}>
                  <button
                    className="gpu-group-toggle"
                    aria-expanded={!collapsed}
                    onClick={() =>
                      setClosed((c) =>
                        c.includes(group.id)
                          ? c.filter((x) => x !== group.id)
                          : [...c, group.id],
                      )
                    }
                  >
                    <span className="group-icon">
                      {["▧", "⌘", "▤", "◴", "◎"][gi]}
                    </span>
                    <b>{group.title}</b>
                    <small>{children.length}</small>
                    <span className={collapsed ? "chevron" : "chevron open"}>
                      ›
                    </span>
                  </button>
                  {!collapsed && (
                    <div className="gpu-group-items">
                      {children.map((d) => (
                        <button
                          key={d.id}
                          className={
                            topic === d.id && mode !== "infra" ? "selected" : ""
                          }
                          aria-current={topic === d.id ? "page" : undefined}
                          onClick={() => openTopic(d.id)}
                        >
                          <span
                            className={`tree-status ${progress.completed.includes(d.id) ? "done" : ""}`}
                          >
                            {progress.completed.includes(d.id) ? "✓" : "·"}
                          </span>
                          <span>{d.title}</span>
                          {progress.bookmarks.includes(d.id) && (
                            <span className="tree-star">★</span>
                          )}
                        </button>
                      ))}
                    </div>
                  )}
                </section>
              );
            })}
            {!visibleDocs.length && (
              <div className="gpu-empty">
                {navFilter === "bookmarks"
                  ? "点击讲解面板中的收藏按钮，保存感兴趣的概念。"
                  : "没有匹配词条，试试英文名或更短的关键词。"}
              </div>
            )}
          </div>
          <div className="gpu-sidebar-bottom">
            <button onClick={() => chooseMode("infra")}>
              <span>◇</span>
              <div>
                <b>从 GPU 到 AI Infra</b>
                <small>11 组独立扩展学习</small>
              </div>
              <span>＋</span>
            </button>
            <div>
              内容源自{" "}
              <a
                href="https://github.com/modal-labs/gpu-glossary"
                target="_blank"
                rel="noreferrer"
              >
                Modal
              </a>{" "}
              · CC BY 4.0
            </div>
          </div>
        </aside>
        <main className="gpu-center">
          <div className="gpu-experiment-header">
            <div className="gpu-eyebrow">
              {mode === "graph"
                ? "EXPLORE THE CONNECTIONS"
                : mode === "infra"
                  ? "EXTENDED LEARNING"
                  : "INTERACTIVE GPU WORKBENCH"}
            </div>
            <div className="gpu-title-line">
              <div>
                <h1>
                  {mode === "graph"
                    ? "知识并不孤立。"
                    : mode === "infra"
                      ? ext.title
                      : experiment.title}
                  <span>
                    {mode === "graph" ? "Knowledge Graph" : experiment.english}
                  </span>
                </h1>
                <p>
                  {mode === "graph"
                    ? "每条连接都有出处，每个节点都能继续探索。"
                    : experiment.subtitle}
                </p>
              </div>
              <span className="gpu-model-badge">
                {mode === "graph" ? "85 NODES" : "TEACHING MODEL"}
              </span>
            </div>
          </div>
          {mode !== "graph" && (
            <div
              className="gpu-scene-tabs"
              role="navigation"
              aria-label="实验场景"
            >
              {experiments.map((e, i) => (
                <button
                  key={e.id}
                  aria-pressed={sceneId === e.id}
                  onClick={() => chooseLab(e.id)}
                >
                  <span>{String(i + 1).padStart(2, "0")}</span>
                  {e.title}
                </button>
              ))}
            </div>
          )}
          {mode === "infra" && (
            <div className="gpu-infra-tabs" aria-label="AI Infra 扩展主题">
              {extensions.map((e) => (
                <button
                  key={e.id}
                  aria-pressed={e.id === ext.id}
                  onClick={() => {
                    setSearch({
                      view: "infra",
                      extension: e.id,
                      topic: experimentById[e.experiment].topic,
                    });
                    setPanel("learn");
                  }}
                >
                  {e.title}
                </button>
              ))}
            </div>
          )}
          {mode !== "graph" && (
            <div className="gpu-parameters">
              {experiment.parameters
                .filter((p) => !p.when || params[p.when[0]] === p.when[1])
                .map((p) => (
                  <label key={p.key}>
                    <span>
                      {p.label}
                      <output>
                        {params[p.key]} <small>{p.unit}</small>
                      </output>
                    </span>
                    {p.options ? (
                      <select
                        aria-label={p.label}
                        value={params[p.key]}
                        onChange={(e) =>
                          setParam(p.key, Number(e.target.value))
                        }
                      >
                        {p.options.map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        aria-label={p.label}
                        type="range"
                        min={p.min}
                        max={p.max}
                        step={p.step}
                        value={params[p.key]}
                        onChange={(e) =>
                          setParam(p.key, Number(e.target.value))
                        }
                      />
                    )}
                  </label>
                ))}
              <button
                className="gpu-reset-params"
                onClick={() => {
                  setParameterSets((s) => ({
                    ...s,
                    [sceneId]: defaults(experiment),
                  }));
                  jumpFrame(0);
                }}
                title="恢复当前实验默认参数"
                aria-label="恢复默认参数"
              >
                ↺
              </button>
            </div>
          )}
          <div className="gpu-stage-viewport" ref={viewport}>
            <div className="gpu-stage-tools">
              <span>
                {mode === "graph"
                  ? "拖动空白平移 · 悬停查看关系"
                  : "悬停释义 · 点击固定到右侧"}
              </span>
              <div>
                <button
                  aria-label="缩小画布"
                  onClick={() => setZoom((z) => Math.max(0.6, z - 0.15))}
                >
                  −
                </button>
                <button
                  aria-label="重置画布"
                  onClick={() => {
                    setZoom(1);
                    setPan({ x: 0, y: 0 });
                  }}
                >
                  {Math.round(zoom * 100)}%
                </button>
                <button
                  aria-label="放大画布"
                  onClick={() => setZoom((z) => Math.min(2.5, z + 0.15))}
                >
                  ＋
                </button>
                <button
                  aria-label="全屏画布"
                  onClick={() => {
                    if (document.fullscreenElement) {
                      void document.exitFullscreen();
                    } else {
                      void viewport.current
                        ?.closest<HTMLElement>(".gpu-workspace")
                        ?.requestFullscreen()
                        .catch(() =>
                          setNotice("当前环境不支持全屏，可使用缩放探索。"),
                        );
                    }
                  }}
                >
                  ⛶
                </button>
              </div>
            </div>
            <div
              className={`gpu-pan-surface ${dragging ? "dragging" : ""}`}
              onPointerDown={(e) => {
                if (
                  (e.target as Element).closest(
                    'button,input,select,[role="button"],a',
                  )
                )
                  return;
                if (
                  (e.target as Element).tagName.toLowerCase() !== "rect" &&
                  (e.target as Element).tagName.toLowerCase() !== "svg"
                )
                  return;
                drag.current = {
                  x: e.clientX,
                  y: e.clientY,
                  px: pan.x,
                  py: pan.y,
                };
                setDragging(true);
                e.currentTarget.setPointerCapture(e.pointerId);
              }}
              onPointerMove={(e) => {
                if (!drag.current) return;
                setPan({
                  x: drag.current.px + e.clientX - drag.current.x,
                  y: drag.current.py + e.clientY - drag.current.y,
                });
                setTooltip(null);
              }}
              onPointerUp={() => {
                drag.current = null;
                setDragging(false);
              }}
              onPointerCancel={() => {
                drag.current = null;
                setDragging(false);
              }}
            >
              <div
                className="gpu-visualization"
                style={{
                  transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`,
                }}
              >
                {mode === "graph" ? (
                  <KnowledgeGraph
                    topic={topic}
                    onTopic={(id) => openTopic(id)}
                  />
                ) : (
                  <Visualizations
                    id={sceneId}
                    params={params}
                    step={currentFrame}
                    onTopic={(id) => openTopic(id, true)}
                    onStep={jumpFrame}
                    onParam={setParam}
                  />
                )}
              </div>
            </div>
            <div className="gpu-legend" aria-label="可视化颜色图例">
              {[
                ["green", "执行 / 发射"],
                ["blue", "数据 / 就绪"],
                ["orange", "等待 / 限制"],
                ["red", "冲突 / 异常"],
                ["purple", "矩阵计算"],
              ].map(([c, l]) => (
                <span
                  key={c}
                  data-hint={`${l}；场景同时使用文字和状态符号，颜色不是唯一编码`}
                >
                  <i className={c} />
                  {l}
                </span>
              ))}
            </div>
            {mode !== "graph" && (
              <details className="gpu-assumptions">
                <summary>模型假设与适用范围</summary>
                <p>{experiment.assumption}</p>
                <a href={experiment.source} target="_blank" rel="noreferrer">
                  核实官方技术资料
                </a>
              </details>
            )}
          </div>
          <footer className="gpu-player">
            <div className="gpu-player-row">
              <button aria-label="重新开始动画" onClick={() => jumpFrame(0)}>
                ↺
              </button>
              <button
                aria-label="上一步"
                onClick={() => jumpFrame(currentFrame - 1)}
                disabled={currentFrame === 0}
              >
                ‹
              </button>
              <button
                className="gpu-play"
                aria-label={playing ? "暂停动画" : "播放动画"}
                onClick={() => {
                  setManualStage(null);
                  if (currentFrame === frames - 1) setFrame(0);
                  setPlaying((x) => !x);
                }}
                disabled={mode === "graph"}
              >
                {playing ? "Ⅱ" : "▶"}
                <span>{playing ? "暂停" : "播放"}</span>
              </button>
              <button
                aria-label="下一步"
                onClick={() => jumpFrame(currentFrame + 1)}
                disabled={currentFrame === frames - 1}
              >
                ›
              </button>
              <div className="gpu-player-title" aria-live="polite">
                <b>{mode === "graph" ? "探索真实知识关系" : stage.title}</b>
                <span>
                  {mode === "graph"
                    ? "悬停节点 · 点击进入学习"
                    : scheduler
                      ? `CYCLE ${currentFrame} / ${frames - 1}`
                      : `STEP ${currentFrame + 1} / ${frames}`}
                </span>
              </div>
              <select
                aria-label="动画播放速度"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                {[0.5, 1, 1.5, 2, 3].map((s) => (
                  <option key={s} value={s}>
                    {s}×
                  </option>
                ))}
              </select>
            </div>
            <input
              aria-label="动画时间轴"
              className="gpu-scrubber"
              type="range"
              min={0}
              max={frames - 1}
              value={currentFrame}
              onChange={(e) => jumpFrame(Number(e.target.value))}
              disabled={mode === "graph"}
            />
            <div className="gpu-player-footnote">
              <span>STATE-DRIVEN · 可复现教学模拟</span>
              <span>空格 播放 / 暂停 · ← → 单步</span>
            </div>
          </footer>
        </main>
        <aside className="gpu-lesson" aria-label="实时知识讲解">
          <div className="gpu-lesson-head">
            <div>
              <span className="gpu-eyebrow">
                {mode === "infra"
                  ? "EXTENSION · 扩展知识"
                  : "CONCEPT INSPECTOR"}
              </span>
              <h2>{currentLesson.title}</h2>
              <p>{currentLesson.english}</p>
            </div>
            {mode !== "infra" && (
              <button
                className={
                  progress.bookmarks.includes(topic) ? "is-bookmarked" : ""
                }
                aria-label={
                  progress.bookmarks.includes(topic)
                    ? "取消收藏"
                    : "收藏当前知识点"
                }
                aria-pressed={progress.bookmarks.includes(topic)}
                onClick={() => toggleList("bookmarks")}
              >
                {progress.bookmarks.includes(topic) ? "★" : "☆"}
              </button>
            )}
          </div>
          <div className="gpu-lesson-tabs">
            {[
              ["learn", "原理讲解"],
              ["source", mode === "infra" ? "来源与延伸" : "完整原文"],
              ["relations", "知识关联"],
            ].map(([v, l]) => (
              <button
                key={v}
                aria-pressed={panel === v}
                onClick={() => setPanel(v)}
              >
                {l}
              </button>
            ))}
          </div>
          <div className="gpu-lesson-scroll" ref={lessonScroll}>
            {panel === "learn" ? (
              <>
                <div className="gpu-intuition">
                  <span>从第一性原理出发</span>
                  <p>{currentLesson.intuition}</p>
                </div>
                {mode !== "graph" && (
                  <section className="gpu-current-stage">
                    <div>
                      <i />
                      当前{scheduler ? "周期" : "步骤"} ·{" "}
                      {scheduler ? currentFrame : currentFrame + 1}
                    </div>
                    <h3>{stage.title}</h3>
                    <p>{stage.text}</p>
                  </section>
                )}
                <section>
                  <h3>为什么需要它，如何工作</h3>
                  <p>{currentLesson.mechanism}</p>
                </section>
                {formulaFor[sceneId] && (
                  <section>
                    <h3>把直觉写成公式</h3>
                    <Formula
                      text={
                        mode === "infra" && "formula" in ext && ext.formula
                          ? ext.formula
                          : formulaFor[sceneId]
                      }
                    />
                    <p className="gpu-muted">
                      结合实验参数检查每个变量的单位；公式表达当前模型中的关系，不能替代真实测量。
                    </p>
                  </section>
                )}
                <section className="gpu-pitfall">
                  <h3>一个容易混淆的地方</h3>
                  <p>{currentLesson.pitfall}</p>
                </section>
                <section>
                  <h3>工程实践：接下来验证什么</h3>
                  <p>{currentLesson.practice}</p>
                </section>
                {mode !== "graph" && (
                  <section>
                    <h3>
                      代码与状态联动 <small>点击代码行跳转</small>
                    </h3>
                    <div className="gpu-linked-code">
                      {experiment.code.map((line, i) => (
                        <button
                          key={i}
                          disabled={
                            !!scheduler &&
                            schedulerFrameForCode(scheduler.events, i) === null
                          }
                          className={i === stage.line ? "current" : ""}
                          data-hint={`第 ${i + 1} 行：${line}；点击查看相应动画步骤`}
                          onClick={() => {
                            const target = scheduler
                              ? schedulerFrameForCode(scheduler.events, i)
                              : Math.min(i, frames - 1);
                            if (target === null) return;
                            jumpFrame(target);
                            if (scheduler)
                              setManualStage({ frame: target, line: i });
                          }}
                        >
                          <span>{i + 1}</span>
                          <code>{line}</code>
                        </button>
                      ))}
                    </div>
                  </section>
                )}
                <section>
                  <h3>继续深入</h3>
                  <button
                    className="gpu-text-button"
                    onClick={() => setPanel("source")}
                  >
                    {mode === "infra"
                      ? "查看一手技术来源"
                      : "阅读完整中文原文、公式和代码"}
                  </button>
                  <p className="gpu-muted">
                    {mode === "infra"
                      ? "扩展内容独立于原始词条，不能替代原文覆盖。"
                      : `原文完整保留 · ${doc.markdown.length.toLocaleString()} 字符 · ${doc.related.length} 个关联词条`}
                  </p>
                </section>
              </>
            ) : panel === "source" ? (
              mode === "infra" ? (
                <>
                  <div className="gpu-callout">
                    扩展学习 ·
                    本站新增。下列来源支撑本节概念，详细实现和适用限制以其文档为准。
                  </div>
                  <h3>{ext.title}</h3>
                  <p>{ext.mechanism}</p>
                  <a
                    className="gpu-source-link"
                    href={ext.source}
                    target="_blank"
                    rel="noreferrer"
                  >
                    论文或官方技术资料
                  </a>
                  <a className="gpu-source-link" href={staticUrl(ext.local)}>
                    仓库内相关可视化文章
                  </a>
                </>
              ) : (
                <>
                  <div className="gpu-source-banner">
                    <b>中文翻译 · 完整正文</b>
                    <span>原文保留；补充讲解与纠错见「原理讲解」。</span>
                    <a
                      href={staticUrl(`gpu-glossary/${doc.path}`)}
                      target="_blank"
                      rel="noreferrer"
                    >
                      打开 Markdown 源文件
                    </a>
                  </div>
                  <Markdown doc={doc} onTopic={(id) => openTopic(id)} />
                  <div className="gpu-source-attribution">
                    <a
                      href="https://github.com/modal-labs/gpu-glossary"
                      target="_blank"
                      rel="noreferrer"
                    >
                      Modal GPU Glossary
                    </a>{" "}
                    ·{" "}
                    <a
                      href="https://github.com/miter6/gpu-glossary-zh"
                      target="_blank"
                      rel="noreferrer"
                    >
                      中文翻译来源
                    </a>{" "}
                    ·{" "}
                    <a
                      href={staticUrl("gpu-glossary/ATTRIBUTION.txt")}
                      target="_blank"
                      rel="noreferrer"
                    >
                      CC BY 4.0 / MIT 适用范围与修改说明
                    </a>
                    <button onClick={() => openTopic("contributors")}>
                      作者、设计者与审阅者完整署名
                    </button>
                  </div>
                </>
              )
            ) : (
              <>
                <section>
                  <h3>建议先掌握</h3>
                  <p className="gpu-muted">
                    这些是教学建议；原文链接表示关联，不自动代表先后依赖。
                  </p>
                  <div className="gpu-related">
                    {(
                      prerequisites[topic] ?? [
                        "cuda-programming-model",
                        "streaming-multiprocessor",
                      ]
                    )
                      .filter((id) => id !== topic)
                      .map((id) => (
                        <button key={id} onClick={() => openTopic(id)}>
                          <b>{byId[id].title}</b>
                          <small>{byId[id].english}</small>
                        </button>
                      ))}
                  </div>
                </section>
                <section>
                  <h3>原文中的直接关联</h3>
                  <div className="gpu-related">
                    {related.map((d) => (
                      <button key={d.id} onClick={() => openTopic(d.id)}>
                        <b>{d.title}</b>
                        <small>{d.english}</small>
                      </button>
                    ))}
                  </div>
                  {!related.length && <p>本篇没有指向其他词条的直接链接。</p>}
                </section>
                <button
                  className="gpu-text-button"
                  onClick={() => chooseMode("graph")}
                >
                  在完整知识图谱中探索
                </button>
              </>
            )}
          </div>
          <div className="gpu-lesson-footer">
            {mode !== "infra" ? (
              <button
                className={
                  progress.completed.includes(topic) ? "completed" : ""
                }
                onClick={() => toggleList("completed")}
              >
                {progress.completed.includes(topic)
                  ? "✓ 已掌握 · 点击撤销"
                  : "✓ 我已理解这个概念"}
              </button>
            ) : (
              <a href={ext.source} target="_blank" rel="noreferrer">
                核实扩展知识来源
              </a>
            )}
            <small>本地保存进度 · 无需账号</small>
          </div>
        </aside>
      </div>
      {tooltipDoc && (
        <style>{`.gpu-visualization [data-topic]{opacity:.35}.gpu-visualization ${[tooltipDoc.id, ...tooltipDoc.related].map((id) => `[data-topic="${id}"]`).join(", .gpu-visualization ")}{opacity:1}`}</style>
      )}
      {tooltip && (
        <div
          className="gpu-tooltip"
          role="tooltip"
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          {tooltipDoc ? (
            <>
              <strong>{tooltipDoc.english}</strong>
              <b>{tooltipDoc.title}</b>
              <p>{tooltipDoc.intuition}</p>
              {tooltip.hint && <small>此元素：{tooltip.hint}</small>}
              <small>机制：{tooltipDoc.mechanism}</small>
              <em>当前：{stage.title} · 点击固定到知识面板</em>
            </>
          ) : (
            <p>{tooltip.hint}</p>
          )}
        </div>
      )}
      {notice && (
        <button className="gpu-notice" onClick={() => setNotice("")}>
          {notice}
        </button>
      )}
    </div>
  );
}
