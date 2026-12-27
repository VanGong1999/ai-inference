import { LibraryThemeProvider } from "./components/library/LibraryTheme";
import { lazy, Suspense } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Shell } from "./components/Shell";
import { BookToc } from "./pages/BookToc";
import { BooksIndex } from "./pages/BooksIndex";
import { KnowledgeMap } from "./pages/KnowledgeMap";
import { Lab } from "./pages/Lab";
import { Reader } from "./pages/Reader";
import { LegacyContent } from "./pages/LegacyContent";

const GpuGlossary = lazy(() => import("./pages/GpuGlossary"));

export default function App() {
  return (
    <LibraryThemeProvider>
      <BrowserRouter
        basename={import.meta.env.BASE_URL.replace(/\/$/, "") || undefined}
      >
        <Routes>
          <Route
            path="gpu"
            element={
              <Suspense
                fallback={
                  <div style={{ padding: 40 }}>正在载入 GPU 可视化工作台…</div>
                }
              >
                <GpuGlossary />
              </Suspense>
            }
          />
          <Route element={<Shell />}>
            <Route index element={<BooksIndex />} />
            <Route path="favorites" element={<BooksIndex savedOnly />} />
            <Route path="map" element={<KnowledgeMap />} />
            <Route path="books" element={<BooksIndex />} />
            <Route path="books/:bookId" element={<BookToc />} />
            <Route path="lab" element={<Lab />} />
            <Route path="read" element={<Reader />} />
            <Route path="library" element={<Navigate to="/books" replace />} />
            <Route path="*" element={<LegacyContent />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </LibraryThemeProvider>
  );
}
