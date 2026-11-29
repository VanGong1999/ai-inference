import { createContext, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";
const ThemeContext = createContext({ theme: "light", toggle: () => {} });
export function LibraryThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("library-theme") === "dark"
        ? "dark"
        : "light";
    } catch {
      return "light";
    }
  });
  useEffect(() => {
    document.documentElement.dataset.libraryTheme = theme;
    try {
      localStorage.setItem("library-theme", theme);
    } catch {
      /* The theme still works for the current visit. */
    }
  }, [theme]);
  return (
    <ThemeContext.Provider
      value={{
        theme,
        toggle: () => setTheme((t) => (t === "light" ? "dark" : "light")),
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
}
export const useLibraryTheme = () => useContext(ThemeContext);
