import { canonicalDocsPath } from "./docs-paths.ts";
export type ReadingPreferences = {
  fontSize: number;
  width: "wide" | "comfortable";
  sidebar: boolean;
};
export function normalizeReadingPreferences(
  value: unknown,
): ReadingPreferences {
  const obj =
    value && typeof value === "object"
      ? (value as Record<string, unknown>)
      : {};
  const font =
    typeof obj.fontSize === "number" && Number.isFinite(obj.fontSize)
      ? obj.fontSize
      : 18;
  return {
    fontSize: Math.max(16, Math.min(24, Math.round(font))),
    width: obj.width === "comfortable" ? "comfortable" : "wide",
    sidebar: typeof obj.sidebar === "boolean" ? obj.sidebar : true,
  };
}
type ReadingBook = {
  id: string;
  rootHref: string;
  chapters: { id: string; href: string }[];
};
function identity(source: string) {
  const url = new URL(canonicalDocsPath(source), "https://reader.local/");
  if (url.pathname.endsWith("/md.html") && url.searchParams.has("src")) {
    const inner = new URL(
      canonicalDocsPath(url.searchParams.get("src")!),
      "https://reader.local/",
    );
    return {
      path: decodeURIComponent(inner.pathname),
      hash: url.hash || inner.hash,
    };
  }
  return {
    path: decodeURIComponent(url.pathname.replace(/^\/ai-inference\//, "/")),
    hash: url.hash,
  };
}
export function findReadingContext<T extends ReadingBook>(
  source: string,
  books: T[],
) {
  if (!source || /^https?:\/\//i.test(source)) return null;
  const target = identity(source);
  for (const book of books) {
    const root = identity(book.rootHref);
    if (
      root.path !== target.path &&
      !book.chapters.some((ch) => identity(ch.href).path === target.path)
    )
      continue;
    const index = book.chapters.findIndex((ch) => {
      const key = identity(ch.href);
      return key.path === target.path && key.hash === target.hash;
    });
    return {
      book,
      index,
      previous: index > 0 ? book.chapters[index - 1] : null,
      next: book.chapters[index + 1] ?? null,
    };
  }
  return null;
}

export function isReadingFrameReady(
  state: string,
  hasBody: boolean,
  actualUrl: string,
  expectedUrl: string,
) {
  return (
    (state === "interactive" || state === "complete") &&
    hasBody &&
    actualUrl === expectedUrl
  );
}

export function lastChapter<T extends { id: string }>(book: {
  id: string;
  chapters: T[];
}) {
  try {
    const id = localStorage.getItem("library-last-" + book.id);
    return book.chapters.find((chapter) => chapter.id === id);
  } catch {
    return undefined;
  }
}
