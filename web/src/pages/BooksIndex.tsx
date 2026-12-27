import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { catalog, totalChapters } from "../lib/catalog";
import { readerPath } from "../lib/paths";
import { topic, topics, featured } from "../lib/editions";
import { BookCard } from "../components/library/BookCard";
import { Terrain } from "../components/library/Terrain";
import { Icon } from "../components/library/Icons";
import { useShelf } from "../lib/shelf";

const suggestions = [
  ...catalog.books.flatMap((b) =>
    b.chapters.map((c) => ({
      id: b.id + "/" + c.id,
      title: c.title,
      subtitle: b.title + " · " + c.no,
      text: [c.title, c.summary].join(" "),
      icon: "book",
      to:
        c.kind === "route"
          ? c.href
          : readerPath({ src: c.href, kind: c.kind, title: c.title }),
    })),
  ),
  ...catalog.labs.map((lab) => ({
    id: lab.id,
    title: lab.title,
    subtitle: "可视化实验 · " + lab.track,
    text: [lab.title, lab.summary, ...lab.tags].join(" "),
    icon: "lab",
    to: readerPath({ src: lab.href, kind: lab.kind, title: lab.title }),
  })),
];
function normalize(text: string) {
  return text.toLowerCase().replace(/[\s.·_-]/g, "");
}
function priority(id: string) {
  const i = featured.indexOf(id);
  return i < 0 ? featured.length : i;
}
const sorting = ["推荐排序", "最近收录", "章节最多", "名称排序"];
export function BooksIndex({ savedOnly = false }: { savedOnly?: boolean }) {
  const { saved } = useShelf();
  const [params, setParams] = useSearchParams();
  const query = params.get("q") ?? "";
  const tab = params.get("topic") ?? "全部";
  const sort = params.get("sort") ?? sorting[0];
  const list = params.get("view") === "list";
  const input = useRef<HTMLInputElement>(null);
  const [limit, setLimit] = useState(8);
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
    setLimit(8);
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.key === "/" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        document.activeElement !== input.current
      ) {
        e.preventDefault();
        input.current?.focus();
        input.current?.select();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const needle = normalize(query);
  const books = catalog.books.filter((b) => {
    if (savedOnly && !saved.includes(b.id)) return false;
    if (
      !needle &&
      tab !== "全部" &&
      tab !== topic(b) &&
      !(tab === "李宏毅课程" && b.id.startsWith("hung-yi-lee-")) &&
      !(tab === "交互图解" && b.format === "interactive")
    )
      return false;
    return normalize(
      [b.title, b.short, b.author, b.summary, b.focus, b.id, topic(b)].join(
        " ",
      ),
    ).includes(needle);
  });
  if (sort === sorting[0])
    books.sort((a, b) => priority(a.id) - priority(b.id));
  if (sort === sorting[2])
    books.sort((a, b) => b.chapters.length - a.chapters.length);
  if (sort === sorting[3])
    books.sort((a, b) => a.title.localeCompare(b.title, "zh-CN"));
  const matches =
    needle && !savedOnly
      ? suggestions
          .filter((x) => normalize(x.text).includes(needle))
          .sort(
            (a, b) =>
              Number(normalize(b.title).includes(needle)) -
              Number(normalize(a.title).includes(needle)),
          )
      : [];
  const field = (
    <div className="finder">
      <Icon name="search" size={21} />
      <input
        ref={input}
        aria-label={savedOnly ? "搜索收藏" : "搜索资料、章节或实验"}
        value={query}
        placeholder={
          savedOnly ? "搜索已收藏的资料" : "搜索资料、章节或实验，如 KV Cache"
        }
        onChange={(e) => set("q", e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            set("q", "");
            input.current?.blur();
          }
          if (e.key === "Enter" && !e.nativeEvent.isComposing && needle)
            document.querySelector<HTMLElement>(".volume a, .hits a")?.focus();
        }}
      />
      {query ? (
        <button
          aria-label="清空搜索"
          onClick={() => {
            set("q", "");
            input.current?.focus();
          }}
        >
          <Icon name="close" />
        </button>
      ) : (
        <kbd>/</kbd>
      )}
    </div>
  );
  return (
    <div className="shelf">
      {savedOnly ? (
        <div className="favorites-title">
          <h1>我的收藏</h1>
          {field}
        </div>
      ) : (
        <section className="library-banner">
          <Terrain />
          <div className="intro">
            <h1>推理工程研习室</h1>
            <p>从 GPU 架构到大模型服务，系统学习 AI 推理工程。</p>
            {field}
            <div className="inventory">
              <span>
                <Icon name="book" />
                <b>{catalog.books.length}</b>套资料
              </span>
              <span>
                <Icon name="layers" />
                <b>{totalChapters()}</b>个章节与词条
              </span>
              <Link to="/lab">
                <Icon name="lab" />
                <b>{catalog.labs.length}</b>个可视化实验
              </Link>
            </div>
          </div>
        </section>
      )}
      <section className="shelf-body" aria-label="学习资料">
        <div className="shelf-tools">
          {needle ? (
            <h2 role="status">
              搜索结果{" "}
              <small>
                {books.length} 套资料
                {!savedOnly && " · " + matches.length + " 个章节与实验"}
              </small>
            </h2>
          ) : (
            <>
              <label className="mobile-topics">
                {tab === "全部" ? "全部主题" : tab}
                <Icon name="down" size={16} />
                <select
                  aria-label="选择主题"
                  value={tab}
                  onChange={(e) => set("topic", e.target.value)}
                >
                  {topics.map((t) => (
                    <option key={t} value={t}>
                      {t === "全部" ? "全部主题" : t}
                    </option>
                  ))}
                </select>
              </label>
              <div className="topics" role="group" aria-label="按主题筛选">
                {topics.map((t) => (
                  <button
                    key={t}
                    aria-pressed={t === tab}
                    onClick={() => set("topic", t === "全部" ? "" : t)}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </>
          )}
          <div className="display-options">
            <label className="order">
              <Icon name="sort" size={17} />
              {sort}
              <Icon name="down" size={14} />
              <select
                value={sort}
                onChange={(e) => set("sort", e.target.value)}
                aria-label="资料排序"
              >
                {sorting.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
            <div className="modes">
              <button
                aria-label="网格视图"
                aria-pressed={!list}
                onClick={() => set("view", "")}
              >
                <Icon name="grid" size={17} />
              </button>
              <button
                aria-label="列表视图"
                aria-pressed={list}
                onClick={() => set("view", "list")}
              >
                <Icon name="list" size={18} />
              </button>
            </div>
          </div>
        </div>
        {books.length > 0 && (
          <div className={list ? "volumes list-mode" : "volumes"}>
            {books.map((b) => (
              <BookCard key={b.id} book={b} />
            ))}
          </div>
        )}
        {matches.length > 0 && (
          <div className="hits">
            <h2>章节与实验</h2>
            {matches.slice(0, limit).map((hit) => (
              <Link key={hit.id} to={hit.to}>
                <Icon name={hit.icon} />
                <span>
                  {hit.title}
                  <small>{hit.subtitle}</small>
                </span>
                <Icon name="arrow" size={16} />
              </Link>
            ))}
            {matches.length > limit && (
              <button
                className="button button-secondary"
                onClick={() => setLimit(limit + 16)}
              >
                显示更多结果
              </button>
            )}
          </div>
        )}
        {!books.length && !matches.length && (
          <div className="library-empty" role="status">
            <Icon name={savedOnly ? "bookmark" : "search"} size={28} />
            {savedOnly && !saved.length ? (
              <>
                <h2>还没有收藏</h2>
                <p>点击资料右上角的书签，即可保存在当前浏览器中。</p>
                <Link className="button button-primary" to="/books">
                  浏览资料库
                </Link>
              </>
            ) : (
              <>
                <h2>没有找到匹配资料</h2>
                <button
                  className="button button-secondary"
                  onClick={() => setParams({}, { replace: true })}
                >
                  清空搜索和筛选
                </button>
              </>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
