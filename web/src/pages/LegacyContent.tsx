import { useEffect } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { canonicalDocsPath } from "../lib/docs-paths";
import { staticUrl } from "../lib/paths";

/** GitHub Pages serves the SPA 404 fallback for old loose content URLs. */
export function LegacyContent() {
  const location = useLocation();
  const previous =
    location.pathname.replace(/^\//, "") + location.search + location.hash;
  const canonical = canonicalDocsPath(previous);
  const moved = canonical !== previous;
  useEffect(() => {
    if (moved) window.location.replace(staticUrl(canonical));
  }, [canonical, moved]);
  if (!moved) return <Navigate to="/" replace />;
  return <a href={staticUrl(canonical)}>正在打开整理后的书籍内容…</a>;
}
