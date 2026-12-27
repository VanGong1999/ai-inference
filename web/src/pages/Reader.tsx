import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { catalog } from "../lib/catalog";
import { readerPath, staticUrl } from "../lib/paths";
import { canonicalDocsPath } from "../lib/docs-paths";
import {
  findReadingContext,
  isReadingFrameReady,
  normalizeReadingPreferences,
} from "../lib/reading";
import { Icon } from "../components/library/Icons";
import { useLibraryTheme } from "../components/library/LibraryTheme";

type Heading = { id: string; text: string; level: number };
function loadPreferences() {
  try {
    return normalizeReadingPreferences(
      JSON.parse(localStorage.getItem("library-reading-preferences") ?? "null"),
    );
  } catch {
    return normalizeReadingPreferences(null);
  }
}
export function Reader() {
  const navigate = useNavigate(),
    [params] = useSearchParams(),
    { theme, toggle } = useLibraryTheme();
  const src = params.get("src") ?? "",
    title = params.get("title") ?? "正文阅读",
    kind = params.get("kind") ?? "html";
  const [preferences, setPreferences] = useState(loadPreferences),
    [mobileOpen, setMobileOpen] = useState(false),
    [narrow, setNarrow] = useState(
      () => window.matchMedia("(max-width: 960px)").matches,
    ),
    [query, setQuery] = useState(""),
    [sidebarTab, setSidebarTab] = useState("chapters"),
    [headings, setHeadings] = useState<Heading[]>([]),
    [progress, setProgress] = useState(0),
    [loaded, setLoaded] = useState(false);
  const frame = useRef<HTMLIFrameElement>(null),
    cleanup = useRef<() => void>(() => {}),
    initialize = useRef<() => void>(() => {}),
    initialized = useRef<{ document: Document; source: string } | null>(null);
  const context = useMemo(() => findReadingContext(src, catalog.books), [src]);
  const external = /^https?:\/\//i.test(src),
    isText =
      kind === "md" || !!context || src.split("?")[0].endsWith("md.html");
  useEffect(() => {
    if (
      !loaded ||
      !context ||
      context.index < 0 ||
      initialized.current?.source !== src
    )
      return;
    try {
      localStorage.setItem(
        "library-last-" + context.book.id,
        context.book.chapters[context.index].id,
      );
    } catch {
      /* Storage is optional. */
    }
  }, [loaded, context, src]);
  useEffect(() => {
    if (sidebarTab === "chapters" && !query)
      document
        .querySelector(".reader-chapter-list [aria-current=page]")
        ?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }, [context, sidebarTab, mobileOpen, preferences.sidebar, query]);
  const labIndex = catalog.labs.findIndex(
    (l) => canonicalDocsPath(l.href) === canonicalDocsPath(src),
  );
  const previous = context
    ? (context.book.chapters[context.index - 1] ?? null)
    : labIndex > 0
      ? catalog.labs[labIndex - 1]
      : null;
  const next = context
    ? (context.book.chapters[context.index + 1] ?? null)
    : labIndex >= 0
      ? (catalog.labs[labIndex + 1] ?? null)
      : null;
  const chapters =
    context?.book.chapters.filter((c) =>
      `${c.no} ${c.title} ${c.summary}`
        .toLocaleLowerCase()
        .includes(query.trim().toLocaleLowerCase()),
    ) ?? [];
  const applyAppearance = useCallback(() => {
    try {
      const doc = frame.current?.contentDocument;
      if (!doc) return;
      doc.documentElement.dataset.readerTheme = theme;
      if (isText) {
        doc.documentElement.dataset.readerEmbedded = "true";
        doc.documentElement.style.setProperty(
          "--reader-font-size",
          `${preferences.fontSize}px`,
        );
        doc.documentElement.style.setProperty(
          "--reader-max-width",
          preferences.width === "wide" ? "1200px" : "820px",
        );
        if (!doc.querySelector("link[data-library-reading]")) {
          const link = doc.createElement("link");
          link.rel = "stylesheet";
          link.href = staticUrl("reading.css");
          link.dataset.libraryReading = "true";
          doc.head.appendChild(link);
        }
      }
    } catch {
      /* Only same-origin content receives reading preferences. */
    }
  }, [theme, isText, preferences.fontSize, preferences.width]);
  useEffect(() => {
    try {
      localStorage.setItem(
        "library-reading-preferences",
        JSON.stringify(preferences),
      );
    } catch {
      /* Preferences remain available in memory. */
    }
    applyAppearance();
  }, [preferences, applyAppearance]);
  useEffect(() => {
    setLoaded(false);
    setProgress(0);
    setMobileOpen(false);
    setHeadings([]);
    setQuery("");
    const expected = new URL(staticUrl(src), window.location.href).href;
    const check = () => {
      try {
        const element = frame.current,
          doc = element?.contentDocument;
        if (
          doc &&
          isReadingFrameReady(
            doc.readyState,
            !!doc.body,
            element!.contentWindow!.location.href,
            expected,
          )
        ) {
          initialize.current();
          return true;
        }
      } catch {
        /* External redirects never receive DOM access. */
      }
      return false;
    };
    const timer = window.setInterval(() => {
      if (check()) window.clearInterval(timer);
    }, 80);
    check();
    return () => window.clearInterval(timer);
  }, [src]);
  useEffect(() => {
    document.title = `${title} · 推理工程研习室`;
  }, [title]);
  useEffect(() => () => cleanup.current(), []);
  useEffect(() => {
    const media = window.matchMedia("(max-width: 960px)");
    const update = () => setNarrow(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  useEffect(() => {
    if (!mobileOpen) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMobileOpen(false);
        document
          .querySelector<HTMLButtonElement>(".reader-directory-toggle")
          ?.focus();
      }
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [mobileOpen]);
  const onFrameLoad = () => {
    const current = frame.current?.contentDocument;
    if (!current?.body) return;
    if (
      initialized.current?.document === current &&
      initialized.current.source === src
    ) {
      setLoaded(true);
      return;
    }
    initialized.current = { document: current, source: src };
    cleanup.current();
    applyAppearance();
    setLoaded(true);
    try {
      const win = frame.current?.contentWindow,
        doc = frame.current?.contentDocument;
      if (!win || !doc) return;
      let tick = 0;
      const updateProgress = () => {
        const el = doc.scrollingElement;
        if (!el) return;
        setProgress(
          Math.max(
            0,
            Math.min(
              100,
              Math.round(
                (el.scrollTop /
                  Math.max(1, el.scrollHeight - el.clientHeight)) *
                  100,
              ),
            ),
          ),
        );
      };
      const collect = () => {
        let root: Element | Document = doc;
        if (context?.index !== undefined && context.index >= 0) {
          const hash = new URL(
            context.book.chapters[context.index].href,
            "https://local/",
          ).hash.slice(1);
          const target = hash ? doc.getElementById(hash) : null;
          if (target?.matches("section,.chapter")) root = target;
        }
        const entries = Array.from(root.querySelectorAll("h1,h2,h3"))
          .filter((h) => h.textContent?.trim())
          .slice(0, 160)
          .map((h, i) => {
            if (!h.id) h.id = `library-section-${i}`;
            return {
              id: h.id,
              text: h.textContent!.trim(),
              level: Number(h.tagName.slice(1)),
            };
          });
        setHeadings(entries);
        updateProgress();
      };
      const observer = new MutationObserver(() => {
        cancelAnimationFrame(tick);
        tick = requestAnimationFrame(collect);
      });
      if (isText && doc.body) {
        collect();
        observer.observe(doc.body, { subtree: true, childList: true });
      }
      const intercept = (event: MouseEvent) => {
        if (
          event.ctrlKey ||
          event.metaKey ||
          event.shiftKey ||
          event.altKey ||
          event.button !== 0
        )
          return;
        const anchor = (event.target as Element)?.closest?.(
          "a[href]",
        ) as HTMLAnchorElement | null;
        if (
          !anchor ||
          anchor.target === "_blank" ||
          anchor.hasAttribute("download")
        )
          return;
        const url = new URL(anchor.href, win.location.href);
        if (url.origin !== window.location.origin) return;
        const base = import.meta.env.BASE_URL.replace(/\/$/, "");
        const path =
          (base && url.pathname.startsWith(base + "/")
            ? url.pathname.slice(base.length + 1)
            : url.pathname.replace(/^\//, "")) +
          url.search +
          url.hash;
        const target = findReadingContext(path, catalog.books);
        if (!target) return;
        event.preventDefault();
        const chapter = target.book.chapters[target.index];
        navigate(
          readerPath({
            src: path,
            kind: url.pathname.endsWith("md.html") ? "md" : "html",
            title: chapter?.title ?? target.book.title,
          }),
        );
      };
      // Reuse the original Markdown previous/next links, but route through
      // the outer reader so its title and chapter selection stay synchronized.
      const keyboardNavigation = (event: KeyboardEvent) => {
        const tag = (event.target as Element)?.tagName;
        if (tag && /^(INPUT|TEXTAREA|SELECT)$/i.test(tag)) return;
        const selector =
          event.key === "ArrowRight"
            ? "#chapter-nav-top a.next"
            : event.key === "ArrowLeft"
              ? "#chapter-nav-top a:not(.next)"
              : null;
        if (!selector) return;
        const link = doc.querySelector<HTMLAnchorElement>(selector);
        if (!link) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        link.click();
      };
      doc.addEventListener("keydown", keyboardNavigation, true);
      win.addEventListener("scroll", updateProgress, { passive: true });
      doc.addEventListener("click", intercept);
      const hash = win.location.hash.slice(1);
      if (hash)
        requestAnimationFrame(() =>
          doc
            .getElementById(decodeURIComponent(hash))
            ?.scrollIntoView({ block: "start" }),
        );
      cleanup.current = () => {
        observer.disconnect();
        cancelAnimationFrame(tick);
        win.removeEventListener("scroll", updateProgress);
        doc.removeEventListener("click", intercept);
        doc.removeEventListener("keydown", keyboardNavigation, true);
      };
    } catch {
      /* Cross-origin frames are opened directly instead. */
    }
  };
  initialize.current = onFrameLoad;
  const openChapter = (
    href: string,
    chapterTitle: string,
    chapterKind: string,
  ) => {
    setMobileOpen(false);
    navigate(readerPath({ src: href, title: chapterTitle, kind: chapterKind }));
  };
  const toggleSidebar = () => {
    if (narrow) setMobileOpen((v) => !v);
    else setPreferences((p) => ({ ...p, sidebar: !p.sidebar }));
  };
  if (!src)
    return (
      <div className="reader-empty">
        <Icon name="book" size={44} />
        <h1>选择学习资料</h1>
        <p>选择课程或实验开始学习。</p>
        <Link to="/books" className="button button-primary">
          浏览全部资料
        </Link>
      </div>
    );
  return (
    <div
      className={`reading-workspace ${preferences.sidebar && context ? "has-sidebar" : ""} ${mobileOpen ? "mobile-sidebar-open" : ""}`}
    >
      <div className="reading-progress-track">
        <span style={{ width: `${progress}%` }} />
      </div>
      <header className="reading-toolbar">
        <Link
          to={context ? `/books/${context.book.id}` : "/lab"}
          className="reader-back"
          aria-label="返回内容目录"
        >
          <Icon name="back" size={19} />
          <span>返回目录</span>
        </Link>
        <span className="reader-toolbar-divider" />
        {context && (
          <button
            className="icon-button reader-directory-toggle"
            aria-label="切换章节目录"
            aria-expanded={narrow ? mobileOpen : preferences.sidebar}
            onClick={toggleSidebar}
          >
            <Icon name="menu" size={20} />
          </button>
        )}
        <div className="reading-title">
          <small>{context?.book.short ?? "VISUAL EXPLORATION"}</small>
          <h1>{title}</h1>
        </div>
        <div className="reading-appearance">
          {isText && (
            <>
              <div className="reader-font-control">
                <button
                  onClick={() =>
                    setPreferences((p) => ({
                      ...p,
                      fontSize: Math.max(16, p.fontSize - 1),
                    }))
                  }
                  disabled={preferences.fontSize <= 16}
                  aria-label="减小正文字号"
                >
                  A−
                </button>
                <output aria-label="当前正文字号">
                  {preferences.fontSize}
                </output>
                <button
                  onClick={() =>
                    setPreferences((p) => ({
                      ...p,
                      fontSize: Math.min(24, p.fontSize + 1),
                    }))
                  }
                  disabled={preferences.fontSize >= 24}
                  aria-label="增大正文字号"
                >
                  A＋
                </button>
              </div>
              <button
                className="reader-width-control"
                aria-label={
                  preferences.width === "wide"
                    ? "切换为舒适阅读宽度"
                    : "切换为宽屏阅读"
                }
                onClick={() =>
                  setPreferences((p) => ({
                    ...p,
                    width: p.width === "wide" ? "comfortable" : "wide",
                  }))
                }
              >
                <Icon name="width" size={18} />
                <span>{preferences.width === "wide" ? "宽屏" : "舒适"}</span>
              </button>
            </>
          )}
          <button
            className="icon-button"
            onClick={toggle}
            aria-label={theme === "light" ? "切换深色阅读" : "切换浅色阅读"}
          >
            <Icon name={theme === "light" ? "moon" : "sun"} size={19} />
          </button>
          <a
            className="icon-button"
            href={staticUrl(src)}
            target="_blank"
            rel="noreferrer"
            aria-label="独立窗口打开正文"
          >
            <Icon name="external" size={18} />
          </a>
        </div>
      </header>
      <div className="reading-layout">
        {mobileOpen && (
          <button
            className="reader-overlay"
            aria-label="关闭章节目录"
            onClick={() => setMobileOpen(false)}
          />
        )}{" "}
        {context && (
          <aside className="reading-sidebar">
            <div className="reading-sidebar-heading">
              <h2>{context.book.title}</h2>
              <span>
                {context.book.chapters.length} 个章节 · {context.book.author}
              </span>
            </div>
            <div className="reader-sidebar-tabs">
              <button
                aria-pressed={sidebarTab === "chapters"}
                onClick={() => setSidebarTab("chapters")}
              >
                章节目录
              </button>
              <button
                aria-pressed={sidebarTab === "sections"}
                onClick={() => setSidebarTab("sections")}
              >
                本页目录
              </button>
            </div>
            {sidebarTab === "chapters" ? (
              <>
                <label className="reader-chapter-search">
                  <Icon name="search" size={16} />
                  <input
                    aria-label="筛选阅读目录"
                    placeholder="查找章节"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <nav className="reader-chapter-list" aria-label="阅读章节">
                  <button
                    className={context.index < 0 ? "current" : ""}
                    onClick={() =>
                      openChapter(
                        context.book.rootHref,
                        context.book.title,
                        context.book.format,
                      )
                    }
                  >
                    <span className="reader-chapter-no">
                      <Icon name="book" size={14} />
                    </span>
                    <span>内容总览</span>
                  </button>
                  {chapters.map((c) => (
                    <button
                      key={c.id}
                      aria-current={
                        context.book.chapters[context.index]?.id === c.id
                          ? "page"
                          : undefined
                      }
                      className={
                        context.book.chapters[context.index]?.id === c.id
                          ? "current"
                          : ""
                      }
                      onClick={() => openChapter(c.href, c.title, c.kind)}
                    >
                      <span className="reader-chapter-no">{c.no}</span>
                      <span>{c.title}</span>
                    </button>
                  ))}
                </nav>
              </>
            ) : (
              <nav className="reader-section-list" aria-label="当前页面目录">
                {headings.map((h) => (
                  <button
                    key={h.id}
                    className={`level-${h.level}`}
                    onClick={() => {
                      frame.current?.contentDocument
                        ?.getElementById(h.id)
                        ?.scrollIntoView({
                          behavior: "smooth",
                          block: "start",
                        });
                      setMobileOpen(false);
                    }}
                  >
                    {h.text}
                  </button>
                ))}
                {!headings.length && <p>正文加载后显示标题目录。</p>}
              </nav>
            )}
            <Link className="reader-all-books" to="/books">
              <Icon name="grid" size={16} />
              返回全部资料
            </Link>
          </aside>
        )}
        <main className="reading-canvas">
          {external ? (
            <div className="reader-empty">
              <Icon name="external" size={36} />
              <h2>在原站阅读这份资料。</h2>
              <a
                href={src}
                target="_blank"
                rel="noreferrer"
                className="button button-primary"
              >
                打开原文
              </a>
            </div>
          ) : (
            <>
              <div
                className={`reader-loading ${loaded ? "loaded" : ""}`}
                aria-hidden={loaded}
              >
                <span />
                正在准备阅读内容…
              </div>
              <iframe
                ref={frame}
                title={title}
                src={staticUrl(src)}
                onLoad={onFrameLoad}
                className="reading-frame"
              />
            </>
          )}
        </main>
      </div>
      <footer className="reading-bottom-bar">
        <div className="reading-position">
          <Icon name={isText ? "book" : "lab"} size={15} />
          <span>
            {context && context.index >= 0
              ? `第 ${context.index + 1} / ${context.book.chapters.length} 章`
              : isText
                ? "阅读总览"
                : "交互式可视化"}
          </span>
          <small>{progress}% 已浏览</small>
        </div>
        <div className="reading-chapter-actions">
          <button
            disabled={!previous}
            onClick={() =>
              previous &&
              openChapter(previous.href, previous.title, previous.kind)
            }
          >
            <Icon name="back" size={15} />
            <span>上一{isText ? "章" : "篇"}</span>
          </button>
          <span className="reader-next-title">
            {next?.title ?? (isText ? "已到最后一章" : "已到最后一篇")}
          </span>
          <button
            disabled={!next}
            onClick={() =>
              next && openChapter(next.href, next.title, next.kind)
            }
          >
            <span>下一{isText ? "章" : "篇"}</span>
            <Icon name="chevron" size={15} />
          </button>
        </div>
      </footer>
    </div>
  );
}
