import type { Shelf } from "../lib/shelf";
import { useLayoutEffect, useRef, useState } from "react";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigationType,
} from "react-router-dom";
import { catalog } from "../lib/catalog";
import { Icon } from "./library/Icons";
import { useLibraryTheme } from "./library/LibraryTheme";

const nav = [
  ["/books", "资料库"],
  ["/lab", "可视化实验"],
  ["/gpu", "GPU 图解"],
  ["/map", "知识图谱"],
];
const saveKey = "library-bookmarks";
function readSaved(): string[] {
  try {
    const ids: unknown = JSON.parse(localStorage.getItem(saveKey) ?? "[]");
    return Array.isArray(ids)
      ? catalog.books.filter((b) => ids.includes(b.id)).map((b) => b.id)
      : [];
  } catch {
    return [];
  }
}

export function Shell() {
  const { pathname } = useLocation(),
    navigation = useNavigationType();
  const previousPath = useRef(pathname);
  const { theme, toggle } = useLibraryTheme();
  const [saved, setSaved] = useState(readSaved);
  function toggleSave(id: string) {
    const next = saved.includes(id)
      ? saved.filter((x) => x !== id)
      : [...saved, id];
    setSaved(next);
    try {
      localStorage.setItem(saveKey, JSON.stringify(next));
    } catch {
      /* Session only. */
    }
  }
  useLayoutEffect(() => {
    if (previousPath.current !== pathname && navigation !== "POP")
      window.scrollTo({ top: 0, behavior: "instant" });
    previousPath.current = pathname;
    document.title = "推理工程研习室 · AI Inference";
  }, [pathname, navigation]);
  if (pathname === "/read") return <Outlet />;
  return (
    <div className="library-app">
      <header className="library-header">
        <div className="header-inner">
          <Link to="/" className="library-brand">
            <img
              src={import.meta.env.BASE_URL + "favicon.svg"}
              width="34"
              height="34"
              alt=""
            />
            AI Inference
          </Link>
          <nav aria-label="主导航">
            {nav.map(([url, label]) => (
              <NavLink
                key={url}
                to={url}
                className={({ isActive }) =>
                  isActive || (url === "/books" && pathname === "/")
                    ? "active"
                    : ""
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
          <div className="header-actions">
            <NavLink to="/favorites" className="saved-link">
              <Icon name="bookmark" size={18} />
              我的收藏{saved.length > 0 && <span>{saved.length}</span>}
            </NavLink>
            <button
              className="icon-button"
              onClick={toggle}
              aria-label={theme === "light" ? "切换深色模式" : "切换浅色模式"}
            >
              <Icon name={theme === "light" ? "moon" : "sun"} />
            </button>
            <a
              href={catalog.meta.github}
              target="_blank"
              rel="noreferrer"
              className="icon-button"
              aria-label="GitHub 仓库"
            >
              <Icon name="github" size={21} />
            </a>
          </div>
        </div>
      </header>
      <main className="library-main">
        <Outlet context={{ saved, toggleSave } satisfies Shelf} />
      </main>
      <footer className="library-footer">
        <span>AI Inference · 推理工程研习室</span>
        <a href={catalog.meta.github} target="_blank" rel="noreferrer">
          GitHub <Icon name="external" size={15} />
        </a>
      </footer>
    </div>
  );
}
