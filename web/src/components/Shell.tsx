import { NavLink, Outlet, useLocation } from "react-router-dom";
import { catalog } from "../lib/catalog";
import { Icon } from "./library/Icons";
import { useLibraryTheme } from "./library/LibraryTheme";
const nav = [
  { to: "/", label: "首页", end: true },
  { to: "/books", label: "全部书籍" },
  { to: "/lab", label: "可视化实验" },
  { to: "/gpu", label: "GPU 图解" },
];
export function Shell() {
  const { pathname } = useLocation(),
    { theme, toggle } = useLibraryTheme();
  if (pathname === "/read" || pathname.endsWith("/read")) return <Outlet />;
  return (
    <div className="library-app">
      <header className="library-header">
        <div className="header-inner">
          <NavLink to="/" className="library-brand">
            <span className="brand-symbol">
              <Icon name="layers" size={23} />
            </span>
            <span>
              <b>推理工程研习室</b>
              <small>THE INFERENCE LIBRARY</small>
            </span>
          </NavLink>
          <nav aria-label="主导航">
            {nav.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) => (isActive ? "active" : "")}
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="header-actions">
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
              <Icon name="github" />
            </a>
          </div>
        </div>
      </header>
      <main className="library-main">
        <Outlet />
      </main>
      <footer className="library-footer">
        <div className="footer-brand">
          <Icon name="layers" size={18} />
          <span>推理工程研习室</span>
          <small>理解原理，连接实践。</small>
        </div>
        <span>
          {catalog.books.length} 本学习资料 · {catalog.labs.length} 个配套可视化
        </span>
        <a href={catalog.meta.github} target="_blank" rel="noreferrer">
          查看来源与项目
        </a>
      </footer>
    </div>
  );
}
